"""M2a: direct hidden-history recording, pinned and independent exact tests."""
import ast
import os
from pathlib import Path
import weakref

import numpy as np
import pytest
import torch

from scripts.tests.test_corrected_eprop import DEVICES, DTYPES, MODES
from scripts.tests.test_noisy_neuron_dynamics import layer
from scripts.tests.test_rsnn_checkpoint import case
from scripts.tests.test_rsnn_streaming_s1 import clone, exact
from scripts.tests.test_rsnn_streaming_s2 import (
    CONFIGS, THETA, OBS, direct_fixture, fields, record, scalar_hidden, trace_hidden)
from scripts.tests.test_rsnn_memory_m1 import exercise
from scripts.tests.test_rsnn_rng_contract import global_state
from utils import neuron_models as nm, snn, train_snn as training
from utils.rsnn_rng import rng_scope


def pinned():
    """Qualified runner exports immutable M1 source; CI uses actual eager route."""
    paths = [os.environ.get(k) for k in ("RSNN_M2A_BASELINE_NEURON","RSNN_M2A_BASELINE_SNN")]
    if not any(paths):
        return nm.recurrent_layer.compute_activity, snn.run_snn
    assert all(paths), "both M2a exports required"
    def function(path,module,name,cls=None):
        root=ast.parse(Path(path).read_text(encoding="utf-8"))
        if cls:
            root=next(n for n in root.body if isinstance(n,ast.ClassDef) and n.name==cls)
        node=next(n for n in root.body if isinstance(n,ast.FunctionDef) and n.name==name)
        namespace=dict(vars(module))
        exec(compile(ast.Module(body=[node],type_ignores=[]),path,"exec"),namespace)
        return namespace[name]
    return (function(paths[0],nm,"compute_activity","recurrent_layer"),
            function(paths[1],snn,"run_snn"))


def counts(monkeypatch):
    written=[]
    original=nm._record_direct_hidden_step
    def observe(history,t,value):
        original(history,t,value)
        written.append(t)
    monkeypatch.setattr(nm,"_record_direct_hidden_step",observe)
    return written


def expected_writes(T,forwards=1):
    return [t for _ in range(forwards) for t in range(T) for _ in range(2)]


def check_layout(t):
    assert t.layout==torch.strided and t.is_contiguous() and t.storage_offset()==0
    B,T,H=t.shape
    assert t.stride()==(T*H,H,1)
    assert t.untyped_storage().nbytes()==t.numel()*t.element_size()


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("config",CONFIGS)
def test_independent_direct_history(device,dtype,config,monkeypatch):
    model,x,w,lower=direct_fixture(device,dtype,config)
    expected,counters=scalar_hidden(x.cpu().numpy().astype(float),
                                   w.cpu().numpy().astype(float),THETA,config,3)
    written=counts(monkeypatch)
    draws=[]
    def inject(*,mean,std,**kw):
        assert mean.ndim==std.ndim==0 and mean.device.type==std.device.type=="cpu"
        result=mean.new_tensor(THETA[len(draws)])
        draws.append(float(result))
        return result
    monkeypatch.setattr(torch,"normal",inject)
    with torch.no_grad(),nm._direct_hidden_history_scope(model,x,enabled=True):
        trace,out=trace_hidden(nm.recurrent_layer.compute_activity,model,x,5,lower,w,False)
    assert nm._DIRECT_HIDDEN_HISTORY.get() is None
    assert written==expected_writes(5) and tuple(draws)==THETA and len(trace)==5
    for t,step in enumerate(trace):
        for k in OBS:
            np.testing.assert_array_equal(step["tensors"][k][0].cpu().numpy(),expected[k][:,t])
        if lower is not None:
            np.testing.assert_array_equal(step["gate"][0].cpu().numpy(),expected["gate"][:,t])
        else:
            assert step["gate"] is None
        if config[3]:
            np.testing.assert_array_equal(step["counter"][0].cpu().numpy(),counters[t])
        assert step["threshold"][0].item()==THETA[t] and step["flags"].item()
    for a,k in zip(out,("spikes","membrane_drive")):
        check_layout(a)
        np.testing.assert_array_equal(a.cpu().numpy(),expected[k])
    assert model.threshold_rec.dtype==dtype and model.threshold_rec.device==x.device


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("config",CONFIGS)
@pytest.mark.parametrize("noise,enabled",[(None,True),(0.,True),(10.,False),(10.,True)])
def test_exact_direct_recordings(device,dtype,config,noise,enabled,monkeypatch):
    eager,_=pinned()
    written=counts(monkeypatch)
    def arm(fn,direct):
        model,x,w,lower=direct_fixture(device,dtype,config,noise)
        g=torch.Generator(device="cpu").manual_seed(721)
        start=g.get_state().clone()
        globals_before=global_state(device)
        normal=torch.normal
        draws=[]
        def observe(*a,**kw):
            assert kw.get("generator") is g
            result=normal(*a,**kw)
            draws.append(record(result))
            return result
        results=[]
        with monkeypatch.context() as m,torch.no_grad(),rng_scope(noise=g,noise_enabled=enabled):
            m.setattr(torch,"normal",observe)
            for src in (x,x[:1]):
                with nm._direct_hidden_history_scope(model,src,enabled=direct):
                    trace,out=trace_hidden(fn,model,src,5,lower,w,False)
                assert nm._DIRECT_HIDDEN_HISTORY.get() is None
                for a in out:
                    check_layout(a)
                results.append((trace,[record(t) for t in out],fields(model)))
                if config[3]:
                    assert not model.ref_per_tensor[len(src):].any()
        assert len(draws)==(10 if noise and enabled else 0)
        if not draws:
            exact(start,g.get_state())
        exact(globals_before,global_state(device))
        return results,draws,g.get_state()
    a=arm(eager,False)
    assert not written
    b=arm(nm.recurrent_layer.compute_activity,True)
    assert written==expected_writes(5,2)
    exact(a,b)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("shape",[(1,1,1),(1,5,2),(2,1,2),(2,5,1)])
def test_singleton_layout_and_recording_ownership(device,dtype,shape,monkeypatch):
    B,T,H=shape
    eager,_=pinned()
    def fixture():
        with rng_scope(initialization=torch.Generator(device=device).manual_seed(7)):
            model=layer("rec",device,dtype,0.,alpha=0.,beta=.5,eprop=True,
                        nb_neurons=H,soft_reset=True,ref_per=None)
        x=torch.arange(B*T*H,device=device,dtype=dtype).reshape(shape)/4.-.5
        x[0,0,0]=-0.
        w=x.new_full((H,H),.25)
        return model,x,w
    model,x,w=fixture()
    with torch.no_grad():
        a=eager(model,x,T,lower_bound=None,rec_weights=w,return_syn=False)
    expected=[record(v) for v in a]
    original_step=nm._step_manual_recurrent
    original_write=nm._record_direct_hidden_step
    steps,obs,targets=[],[],{}
    def step(*args,**kw):
        if steps:
            assert args[3] is steps[-1][0]()
            assert args[4] is steps[-1][1]()
        result=original_step(*args,**kw)
        steps.append((weakref.ref(result[0]),weakref.ref(result[1])))
        obs.append((weakref.ref(result[3]),weakref.ref(result[1])))
        return result
    def write(history,t,value):
        k=0 if len(targets)==0 else (0 if history is targets[0]() else 1)
        if k not in targets:
            targets[k]=weakref.ref(history)
        assert history is targets[k]() and value is obs[t][k]()
        assert history.untyped_storage().data_ptr()!=value.untyped_storage().data_ptr()
        # No list of earlier emitted/membrane tensors may survive in this route.
        # Check two steps back without a tracing hook retaining frame locals.
        if t>=2:
            assert all(ref() is None for ref in obs[t-2])
        original_write(history,t,value)
    model,x,w=fixture()
    with monkeypatch.context() as m,torch.no_grad(),nm._direct_hidden_history_scope(model,x,enabled=True):
        m.setattr(nm,"_step_manual_recurrent",step)
        m.setattr(nm,"_record_direct_hidden_step",write)
        b=nm.recurrent_layer.compute_activity(model,x,T,rec_weights=w)
    assert len(steps)==T and set(targets)=={0,1}
    assert b[0] is targets[1]() and b[1] is targets[0]()
    assert all(ref() is None for group in obs for ref in group)
    for v in b:
        check_layout(v)
    exact(expected,[record(v) for v in b])


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("fault",["raw","synaptic","threshold","late_draw","empty","oversized","short_grid"])
def test_direct_failure_visibility(device,fault,monkeypatch):
    eager,_=pinned()
    written=counts(monkeypatch)
    def arm(fn,direct):
        model,x,w,lower=direct_fixture(device,torch.float32,CONFIGS[1])
        g=torch.Generator(device="cpu").manual_seed(41)
        with torch.no_grad(),rng_scope(noise=g):
            fn(model,x,5,lower_bound=lower,rec_weights=w)
        attrs=("refractory_rec","clamp_rec","threshold_rec")
        prior=[getattr(model,k) for k in attrs]
        prior_values=clone(prior)
        calls=[]
        normal,stack=torch.normal,torch.stack
        def noise(*a,**kw):
            calls.append(1)
            if fault=="late_draw" and len(calls)==3:
                raise RuntimeError("injected late threshold sampling failure")
            result=normal(*a,**kw)
            return result.new_tensor(float("nan")) if fault=="threshold" and len(calls)==3 else result
        def bypass_only_raw_flags(values,*a,**kw):
            if len(values)==3 and all(t.ndim==0 and t.dtype==torch.bool for t in values):
                values=[torch.ones_like(t) for t in values]
            return stack(values,*a,**kw)
        if fault in ("raw","synaptic"):
            x[0,2,0]=-float("inf")
        if fault=="oversized":
            x=x.repeat(2,1,1)
        if fault=="empty":
            x=x[:,:0]
        if fault=="short_grid":
            x=x[:,:4].contiguous()
        T=5 if fault=="short_grid" else x.shape[1]
        with monkeypatch.context() as m,torch.no_grad(),rng_scope(noise=g):
            m.setattr(torch,"normal",noise)
            if fault=="synaptic":
                m.setattr(torch,"stack",bypass_only_raw_flags)
            with pytest.raises((FloatingPointError,RuntimeError,IndexError)) as caught:
                with nm._direct_hidden_history_scope(model,x,enabled=direct):
                    fn(model,x,T,lower_bound=lower,rec_weights=w)
            assert nm._DIRECT_HIDDEN_HISTORY.get() is None
        for k,v in zip(attrs,prior):
            assert getattr(model,k) is v
        exact(prior_values,[getattr(model,k) for k in attrs])
        expected_draws={"raw":5,"synaptic":5,"threshold":5,"late_draw":3,
                        "empty":0,"oversized":1,"short_grid":4}[fault]
        assert len(calls)==expected_draws
        return type(caught.value).__name__,str(caught.value),fields(model),g.get_state(),len(calls)
    a=arm(eager,False)
    assert not written
    b=arm(nm.recurrent_layer.compute_activity,True)
    expected={"raw":5,"synaptic":5,"threshold":5,"late_draw":2,
              "empty":0,"oversized":0,"short_grid":0}[fault]
    assert written==expected_writes(expected)
    exact(a,b)


@pytest.mark.parametrize("device",DEVICES)
def test_unexpected_observation_rejects_without_coercion(device,monkeypatch):
    model,x,w,lower=direct_fixture(device,torch.float32,CONFIGS[1])
    g=torch.Generator(device="cpu").manual_seed(41)
    with torch.no_grad(),rng_scope(noise=g):
        model.compute_activity(x,5,lower_bound=lower,rec_weights=w)
    attrs=("refractory_rec","clamp_rec","threshold_rec")
    before=[getattr(model,k) for k in attrs]
    original=nm._step_manual_recurrent
    calls=[]
    def corrupt(*a,**kw):
        result=list(original(*a,**kw))
        calls.append(1)
        result[3]=result[3][:,:1]  # would otherwise broadcast silently in copy_
        return tuple(result)
    monkeypatch.setattr(nm,"_step_manual_recurrent",corrupt)
    with torch.no_grad(),rng_scope(noise=g):
        with pytest.raises(RuntimeError,match="Unexpected direct hidden history observation"):
            with nm._direct_hidden_history_scope(model,x,enabled=True):
                model.compute_activity(x,5,lower_bound=lower,rec_weights=w)
    assert len(calls)==1 and nm._DIRECT_HIDDEN_HISTORY.get() is None
    assert all(getattr(model,k) is v for k,v in zip(attrs,before))


@pytest.mark.parametrize("device",DEVICES)
def test_noncontiguous_projection_keeps_eager(device,monkeypatch):
    eager,_=pinned()
    written=counts(monkeypatch)
    def arm(fn,direct):
        model,x,w,lower=direct_fixture(device,torch.float32,CONFIGS[1],0.)
        x=x.transpose(0,1).contiguous().transpose(0,1)
        assert not x.is_contiguous()
        with torch.no_grad(),nm._direct_hidden_history_scope(model,x,enabled=direct):
            out=fn(model,x,5,lower_bound=lower,rec_weights=w)
        return [record(v) for v in out],fields(model)
    exact(arm(eager,False),arm(nm.recurrent_layer.compute_activity,True))
    assert not written


def eager_network(x,layers,p,**kw):
    """Use pinned M1 functions or disable private scope for CI eager comparator."""
    if os.environ.get("RSNN_M2A_BASELINE_NEURON"):
        compute,run=pinned()
        # Tests patch method with a temporary context instead of replacing dispatch.
        from unittest.mock import patch
        with patch.object(nm.recurrent_layer,"compute_activity",compute):
            return run(x,layers,p,**kw)
    from unittest.mock import patch
    from contextlib import contextmanager
    @contextmanager
    def disabled(layer,input_projection,*,enabled):
        with nm._direct_hidden_history_scope(layer,input_projection,enabled=False):
            yield
    with patch.object(snn,"_direct_hidden_history_scope",disabled):
        return snn.run_snn(x,layers,p,**kw)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("bits",[None,1,8])
def test_exact_native_network_handoffs(device,dtype,mode,bits,monkeypatch):
    written=counts(monkeypatch)
    def arm(direct):
        p,layers,x=case(mode,dtype,bits,device)
        p.update(return_extended_recs=False,allow_autapses=mode=="frenkel")
        layers[0].allow_autapses=p["allow_autapses"]
        g=torch.Generator(device="cpu").manual_seed(123)
        q,tiled,projections=[],[],[]
        quantize,expand,finite=snn.quantize_weight,snn.expand_input_copies,snn.finite_tensors
        def observe_q(*a,**kw):
            result=quantize(*a,**kw);q.append(result);return result
        def observe_expand(*a,**kw):
            result=expand(*a,**kw);tiled.append(result);return result
        def observe_finite(named,stage):
            finite(named,stage)
            for name,v in named:
                if name in ("input projection","readout projection"):
                    projections.append((name,record(v)))
        fn=snn.run_snn if direct else eager_network
        result=[]
        with monkeypatch.context() as m,torch.no_grad(),rng_scope(noise=g):
            m.setattr(snn,"quantize_weight",observe_q)
            m.setattr(snn,"expand_input_copies",observe_expand)
            m.setattr(snn,"finite_tensors",observe_finite)
            for src in (x,x[:2]):
                q.clear();tiled.clear()
                sink,tile=[],[]
                out,recs=fn(src,layers,p,_eprop_weight_sink=sink,_eprop_input_sink=tile)
                assert nm._DIRECT_HIDDEN_HISTORY.get() is None
                assert len(q)==3 and len(tiled)==len(sink)==len(tile)==1
                assert all(a is b for a,b in zip(q,sink[0])) and tile[0] is tiled[0]
                assert all((a is b)==(bits is None) for a,b in zip(q,
                           (layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights)))
                for v in recs[:2]:
                    check_layout(v)
                result.append(([record(v) for v in [out,*recs]],fields(layers[0]),
                               [record(v) for v in q],record(tile[0])))
        assert [k for k,_ in projections]==["input projection","readout projection"]*2
        return result,projections,g.get_state()
    a=arm(False)
    assert not written
    b=arm(True)
    assert written==expected_writes(8,2)
    exact(a,b)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("route",["public","weight_only","input_only","debug","diagnostics",
                                  "extended","grad_enabled","bptt","linear","synapse"])
def test_excluded_network_routes(device,route,monkeypatch):
    written=counts(monkeypatch)
    def arm(direct):
        p,layers,x=case("bptt_exponential" if route=="bptt" else "bellec",torch.float32,8,device)
        p.update(return_extended_recs=route=="extended",debug=route=="debug")
        if route=="linear":
            p["linear_decay"]=layers[0].linear_decay=True
        if route=="synapse":
            p["synapse"]=layers[0].use_synapse=True
            layers[0].alpha=.5
        grad=route in ("grad_enabled","bptt")
        x.requires_grad_(grad)
        kwargs={}
        if route not in ("public","input_only","grad_enabled","bptt"):
            kwargs["_eprop_weight_sink"]=[]
        if route not in ("public","weight_only","grad_enabled","bptt"):
            kwargs["_eprop_input_sink"]=[]
        if route=="diagnostics":
            kwargs["forward_diagnostics"]={}
        g=torch.Generator(device="cpu").manual_seed(17)
        fn=snn.run_snn if direct else eager_network
        with torch.set_grad_enabled(grad),rng_scope(noise=g):
            out,recs=fn(x,layers,p,**kwargs)
            deriv=torch.autograd.grad(recs[0].sum(),(x,layers[0].ff_weights)) if grad else ()
        assert nm._DIRECT_HIDDEN_HISTORY.get() is None
        assert len(recs)==(5 if route=="extended" else 3)
        return [record(v) for v in [out,*recs]],fields(layers[0]),clone(deriv),clone(kwargs),g.get_state()
    exact(arm(False),arm(True))
    assert not written


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("fault",["hidden","readout"])
def test_failure_never_publishes_handoffs(device,fault,monkeypatch):
    written=counts(monkeypatch)
    def arm(direct):
        p,layers,x=case("frenkel",torch.float32,1,device)
        p["return_extended_recs"]=False
        g=torch.Generator(device="cpu").manual_seed(123)
        with torch.no_grad(),rng_scope(noise=g):
            snn.run_snn(x,layers,p)
        attrs=("refractory_rec","clamp_rec","threshold_rec")
        before=[getattr(layers[0],k) for k in attrs]
        normal,finite=torch.normal,snn.finite_tensors
        draws=[]
        def corrupt(*a,**kw):
            result=normal(*a,**kw);draws.append(1)
            return result.new_tensor(float("nan")) if fault=="hidden" and len(draws)==3 else result
        def reject(named,stage):
            finite(named,stage)
            if fault=="readout" and any(k=="readout projection" for k,_ in named):
                raise FloatingPointError("injected readout projection rejection")
        sink,tile=[],[]
        fn=snn.run_snn if direct else eager_network
        with monkeypatch.context() as m,torch.no_grad(),rng_scope(noise=g):
            m.setattr(torch,"normal",corrupt)
            m.setattr(snn,"finite_tensors",reject)
            with pytest.raises(FloatingPointError) as caught:
                fn(x,layers,p,_eprop_weight_sink=sink,_eprop_input_sink=tile)
        assert not sink and not tile and len(draws)==8
        assert nm._DIRECT_HIDDEN_HISTORY.get() is None
        assert all((getattr(layers[0],k) is v)==(fault=="hidden") for k,v in zip(attrs,before))
        return str(caught.value),fields(layers[0]),g.get_state()
    a=arm(False)
    assert not written
    b=arm(True)
    assert written==expected_writes(8)
    exact(a,b)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("config",[0,1])
def test_exact_m1_native_replay(device,dtype,mode,config,monkeypatch):
    written=counts(monkeypatch)
    # The M1 fixture checks next-forward and epoch-evaluation weakrefs,
    # full/partial batch traces, optimizer, RNG, losses and metrics. Keep its
    # candidate lifetime expectation in both arms: only recording differs.
    # M1 passes keyword 'inputs'; match original signature in the adapter.
    def eager_training_forward(inputs,layers,params,**kw):
        return eager_network(inputs,layers,params,**kw)
    with monkeypatch.context() as m:
        m.setattr(training,"run_snn",eager_training_forward)
        a=exercise(device,dtype,mode,"ordinary",config,False,monkeypatch)
    assert not written
    b=exercise(device,dtype,mode,"ordinary",config,False,monkeypatch)
    assert written==expected_writes(8,4)
    assert a==b


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
def test_record_copy_signed_zero(device,dtype):
    values=[torch.tensor([[-0.,0.,-1.],[0.,-0.,1.]],device=device,dtype=dtype),
            torch.tensor([[0.,-0.,1.],[-0.,0.,-1.]],device=device,dtype=dtype)]
    out=values[0].new_empty((2,2,3))
    with torch.no_grad():
        for t,value in enumerate(values):
            nm._record_direct_hidden_step(out,t,value)
    expected=torch.stack(values,dim=1)
    check_layout(out)
    exact(record(expected),record(out))
    assert torch.signbit(out[0,0,0]) and not torch.signbit(out[0,0,1])
