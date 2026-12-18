"""S2: independent scalar dynamics and exact pinned full-history replay.

Ordinary CI exercises independent fixtures and route checks. Pinned exact
comparisons require the two S2 source exports supplied by the local runner.
"""
import ast
from contextlib import nullcontext
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from scripts.tests.test_corrected_eprop import DEVICES, DTYPES, MODES
from scripts.tests.test_noisy_neuron_dynamics import layer
from scripts.tests.test_rsnn_checkpoint import case
from scripts.tests.test_rsnn_streaming_s1 import clone, exact
from utils import neuron_models as nm, snn, train_snn as training, validate_snn as validation
from utils.rsnn_rng import rng_scope

# soft, lower bound, autapses, refractory duration
CONFIGS = [(False, None, False, None), (True, -.5, False, 2),
           (False, -.5, True, 2), (True, None, True, None)]
THETA = (1.5, 0., -.25, 1.5, .75)
OBS = ("unclamped_membrane_drive", "membrane_drive", "threshold_relative_membrane",
       "synaptic_drive", "spikes", "refractory_mask", "next_post_reset_membrane")


def record(t):
    if t is None:
        return None
    return (t.detach().clone(), tuple(t.stride()), t.storage_offset())


def direct_fixture(device, dtype, config, noise=10., **extra):
    soft, lower, autapses, ref = config
    settings = dict(alpha=0., beta=.5, soft_reset=soft, eprop=True,
                    allow_autapses=autapses, ref_per=ref)
    settings.update(extra)
    with rng_scope(initialization=torch.Generator(device=device).manual_seed(7)):
        model = layer("rec", device, dtype, noise, **settings)
    x = torch.tensor([[[1.5, -.5], [2., -2.], [.25, .75], [-1., 1.5], [.5, 1.]],
                      [[-.75, 2.], [.5, .25], [-.5, 1.], [1.5, -1.], [0., .5]]],
                     device=device, dtype=dtype)
    w = x.new_tensor([[.5, .25], [-.125, -.5]])
    if ref:
        model.ref_per_tensor.fill_(7)  # includes inactive capacity row
    return model, x, w, lower


def scalar_hidden(x, w, theta, config, capacity):
    """Independent scalar arithmetic, including raw drive and every counter."""
    soft, lower, autapses, ref = config
    B, T, H = x.shape
    traces = {k: np.zeros_like(x) for k in OBS}
    traces["gate"] = np.ones_like(x, dtype=bool)
    counters = np.zeros((T, capacity, H), dtype=np.int32)
    for b in range(B):
        m, z, count = [0.] * H, [0.] * H, [0] * H
        for t in range(T):
            drive = [x[b,t,j] + sum(w[j,i]*z[i] for i in range(H)
                                    if autapses or i != j) for j in range(H)]
            raw = [.5*m[j] + drive[j] for j in range(H)]
            gate = [lower is None or a >= lower for a in raw]
            v = [a if g else lower for a,g in zip(raw,gate)]
            relative = [a-theta[t] for a in v]
            mask = [n>0 for n in count]
            z = [float(a>0 and not blocked) for a,blocked in zip(relative,mask)]
            count = [int(ref or 0) if spike else max(0,n-1)
                     for n,spike in zip(count,z)]
            m = [a-spike*theta[t] if soft else a*(1-spike)
                 for a,spike in zip(v,z)]
            for k, values in zip(OBS, (raw,v,relative,drive,z,mask,m)):
                traces[k][b,t] = values
            traces["gate"][b,t] = gate
            counters[t,b] = count
    return traces, counters


def load_pinned():
    path_n, path_s = (os.environ.get(k) for k in
                      ("RSNN_S2_BASELINE_NEURON", "RSNN_S2_BASELINE_SNN"))
    if not path_n or not path_s:
        pytest.skip("S2 runner supplies immutable integrated-S1 forward sources")
    def function(path, module, name, cls=None):
        root = ast.parse(Path(path).read_text(encoding="utf-8"))
        if cls:
            root = next(n for n in root.body if isinstance(n, ast.ClassDef) and n.name == cls)
        node = next(n for n in root.body if isinstance(n, ast.FunctionDef) and n.name == name)
        namespace = dict(vars(module))
        exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
        return namespace[name]
    return (function(path_n, nm, "compute_activity", "recurrent_layer"),
            function(path_s, snn, "run_snn"))


def trace_hidden(fn, model, x, steps, lower, w, extended):
    """Observe actual wrapper locals immediately before the carried membrane assignment."""
    source_path = fn.__code__.co_filename
    lines = Path(source_path).read_text(encoding="utf-8").splitlines()
    start = fn.__code__.co_firstlineno
    end = next(i+1 for i in range(start-1, len(lines))
               if lines[i].strip() == "post_reset_membrane = next_post_reset_membrane")
    seen = []
    code = fn.__code__
    def tracer(frame, event, arg):
        if frame.f_code is code:
            if event == "line" and frame.f_lineno == end:
                values = frame.f_locals
                seen.append(dict(
                    tensors={k:record(values[k]) for k in OBS},
                    previous=record(values["post_reset_membrane"]),
                    gate=record(values["clamp_rec"][-1]) if values["clamp_rec"] is not None else None,
                    threshold=record(values["threshold_rec"][-1]) if values["threshold_rec"] is not None else None,
                    counter=record(getattr(model,"ref_per_tensor",None)),
                    flags=clone(values["integrity_flags"][-1])))
            return tracer
        return None
    prior = sys.gettrace()
    try:
        sys.settrace(tracer)
        out = fn(model,x,steps,lower_bound=lower,rec_weights=w,return_syn=extended)
    finally:
        sys.settrace(prior)
    return seen, out


def fields(model):
    return [record(getattr(model,k,None)) for k in
            ("ref_per_tensor","refractory_rec","clamp_rec","threshold_rec")]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("config", CONFIGS)
def test_independent_hidden_steps(device,dtype,config,monkeypatch):
    model,x,w,lower = direct_fixture(device,dtype,config)
    expected,counters = scalar_hidden(x.cpu().numpy().astype(float),
                                      w.cpu().numpy().astype(float), THETA, config, 3)
    calls = []
    steps = []
    original = nm._step_manual_recurrent
    def observe(*a,**kw):
        steps.append(1)
        return original(*a,**kw)
    monkeypatch.setattr(nm,"_step_manual_recurrent",observe)
    def inject(*,mean,std,**kw):
        assert mean.ndim == std.ndim == 0 and mean.device.type == std.device.type == "cpu"
        result = mean.new_tensor(THETA[len(calls)])
        calls.append(float(result))
        return result
    monkeypatch.setattr(torch,"normal",inject)
    with torch.no_grad():
        trace,out = trace_hidden(nm.recurrent_layer.compute_activity,model,x,5,lower,w,True)
    assert len(trace) == len(calls) == len(steps) == 5
    for t, step in enumerate(trace):
        for k in OBS:
            np.testing.assert_array_equal(step["tensors"][k][0].cpu().numpy(), expected[k][:,t])
        if lower is not None:
            np.testing.assert_array_equal(step["gate"][0].cpu().numpy(), expected["gate"][:,t])
        else:
            assert step["gate"] is None
        assert step["threshold"][0].item() == THETA[t]
        if config[3]:
            np.testing.assert_array_equal(step["counter"][0].cpu().numpy(), counters[t])
        assert step["flags"].item()
    for a,k in zip(out,("spikes","membrane_drive","synaptic_drive")):
        np.testing.assert_array_equal(a.cpu().numpy(),expected[k])
    assert model.threshold_rec.dtype == dtype and model.threshold_rec.device == x.device


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("noise,enabled", [(None,True),(0.,True),(10.,False),(10.,True)])
def test_exact_hidden(device,dtype,config,noise,enabled,monkeypatch):
    eager,_ = load_pinned()
    candidate = nm.recurrent_layer.compute_activity
    original = nm._step_manual_recurrent
    count = 0
    def step(*a,**kw):
        nonlocal count
        count += 1
        return original(*a,**kw)
    monkeypatch.setattr(nm,"_step_manual_recurrent",step)
    def arm(fn):
        model,x,w,lower = direct_fixture(device,dtype,config,noise)
        g = torch.Generator(device="cpu").manual_seed(721)
        start = g.get_state().clone()
        cpu = torch.get_rng_state().clone()
        cuda = torch.cuda.get_rng_state(device).clone() if device != "cpu" else None
        draws = []
        normal = torch.normal
        def observe(*a,**kw):
            assert kw.get("generator") is g
            result = normal(*a,**kw)
            draws.append(record(result))
            return result
        results = []
        with monkeypatch.context() as m, torch.no_grad(), rng_scope(noise=g,noise_enabled=enabled):
            m.setattr(torch,"normal",observe)
            # Full recording, then partial active batch with no synaptic history.
            for src,extended in ((x,True),(x[:1],False)):
                trace,out = trace_hidden(fn,model,src,5,lower,w,extended)
                results.append((trace,[record(t) for t in out],fields(model)))
                if config[3]:
                    assert not model.ref_per_tensor[len(src):].any()
        assert len(draws) == (10 if noise and enabled else 0)
        if not draws:
            exact(start,g.get_state())
        exact(cpu,torch.get_rng_state())
        if cuda is not None:
            exact(cuda,torch.cuda.get_rng_state(device))
        return results,draws,g.get_state()
    a = arm(eager)
    assert count == 0
    b = arm(candidate)
    assert count == 10
    exact(a,b)


@pytest.mark.parametrize("route", ["bptt","manual_grad_enabled","linear","synapse"])
def test_excluded_route(route,monkeypatch):
    eager = load_pinned()[0] if os.environ.get("RSNN_S2_BASELINE_NEURON") else None
    def forbidden(*a,**kw):
        pytest.fail("Excluded route entered private manual step")
    monkeypatch.setattr(nm,"_step_manual_recurrent",forbidden)
    def arm(fn):
        model,x,w,lower = direct_fixture("cpu",torch.float64,CONFIGS[1],0.,
            eprop=route!="bptt",alpha=.5 if route=="synapse" else 0.,linear_decay=route=="linear")
        grad = route in ("bptt","manual_grad_enabled")
        x.requires_grad_(grad)
        w.requires_grad_(grad)
        with torch.set_grad_enabled(grad):
            out = fn(model,x,5,lower_bound=lower,rec_weights=w,return_syn=True)
            derivatives = torch.autograd.grad(out[1].sum(),(x,w)) if grad else ()
        return [record(t) for t in out],fields(model),clone(derivatives)
    got = arm(nm.recurrent_layer.compute_activity)
    if eager is not None:
        exact(got,arm(eager))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("extended", [False,True])
@pytest.mark.parametrize("fault", ["raw","synaptic","threshold","late_draw","empty","oversized"])
def test_failure_visibility(device,extended,fault,monkeypatch):
    eager = load_pinned()[0] if os.environ.get("RSNN_S2_BASELINE_NEURON") else None
    def arm(fn):
        model,x,w,lower = direct_fixture(device,torch.float32,CONFIGS[1])
        g = torch.Generator(device="cpu").manual_seed(41)
        with torch.no_grad(),rng_scope(noise=g):
            fn(model,x,5,lower_bound=lower,rec_weights=w,return_syn=extended)
        attrs = ("refractory_rec","clamp_rec","threshold_rec")
        prior = [getattr(model,k) for k in attrs]
        prior_values = clone(prior)
        calls = []
        normal,stack = torch.normal,torch.stack
        def noise(*a,**kw):
            calls.append(1)
            if fault == "late_draw" and len(calls)==3:
                raise RuntimeError("injected late threshold sampling failure")
            result = normal(*a,**kw)
            return result.new_tensor(float("nan")) if fault=="threshold" and len(calls)==3 else result
        def bypass_only_raw_flags(values,*a,**kw):
            if len(values)==3 and all(t.ndim==0 and t.dtype==torch.bool for t in values):
                values = [torch.ones_like(t) for t in values]
            return stack(values,*a,**kw)
        if fault in ("raw","synaptic"):
            x[0,2,0] = -float("inf")
        if fault=="oversized":
            x = x.repeat(2,1,1)
        if fault=="empty":
            x = x[:,:0]
        with monkeypatch.context() as m,torch.no_grad(),rng_scope(noise=g):
            m.setattr(torch,"normal",noise)
            if fault=="synaptic":
                m.setattr(torch,"stack",bypass_only_raw_flags)
            with pytest.raises((FloatingPointError,RuntimeError,IndexError)) as caught:
                fn(model,x,x.shape[1],lower_bound=lower,rec_weights=w,return_syn=extended)
        for k,v in zip(attrs,prior):
            assert getattr(model,k) is v
        exact(prior_values,[getattr(model,k) for k in attrs])
        if fault in ("raw","threshold"):
            assert "Non-finite pre-clamp" in str(caught.value) and len(calls)==5
        elif fault=="synaptic":
            assert "synaptic history" in str(caught.value) and len(calls)==5
        elif fault=="late_draw":
            assert len(calls)==3
        elif fault=="empty":
            assert len(calls)==0
        else:
            assert len(calls)==1
        return (type(caught.value).__name__,str(caught.value),fields(model),g.get_state(),len(calls))
    got = arm(nm.recurrent_layer.compute_activity)
    if eager is not None:
        exact(got,arm(eager))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_independent_readout_bias(device,dtype):
    p,layers,x = case("bellec",dtype,None,device)
    p.update(beta_mem=.25,readout_bias=.125)
    with torch.no_grad():
        layers[1].ff_weights.copy_(x.new_tensor([[.5,-.25,0.,.125],[-.5,.25,.5,0.],[0.,.5,-.25,.25]]))
        with rng_scope(noise=torch.Generator(device="cpu").manual_seed(51)):
            out,recs = snn.run_snn(x,layers,p)
    z = recs[1].cpu().numpy().astype(float)
    w = layers[1].ff_weights.detach().cpu().numpy().astype(float)
    B,T,H = z.shape
    C = w.shape[0]
    expected = np.zeros((B,T,C))
    for b in range(B):
        for t in range(T):
            for c in range(C):
                expected[b,t,c] = sum(.25**(t-s) *
                    (sum(z[b,s,j]*w[c,j] for j in range(H)) + .125) for s in range(t+1))
    # Dyadic fixture is exact at these small T/weights in both precisions.
    np.testing.assert_array_equal(recs[2].cpu().numpy(),expected)
    ex = np.exp(expected-expected.max(axis=-1,keepdims=True))
    np.testing.assert_allclose(out.cpu().numpy(),ex/ex.sum(axis=-1,keepdims=True),rtol=2e-6,atol=2e-7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode,bits", [("bellec",None),("frenkel",1)])
def test_exact_network_handoffs(device,dtype,mode,bits,monkeypatch):
    eager_hidden,eager_run = load_pinned()
    candidate_hidden,candidate_run = nm.recurrent_layer.compute_activity,snn.run_snn
    original_hidden,original_readout = nm._step_manual_recurrent,snn._step_eprop_readout
    counts = [0,0]
    def hidden(*a,**kw):
        counts[0]+=1
        return original_hidden(*a,**kw)
    def readout(*a,**kw):
        counts[1]+=1
        return original_readout(*a,**kw)
    monkeypatch.setattr(nm,"_step_manual_recurrent",hidden)
    monkeypatch.setattr(snn,"_step_eprop_readout",readout)
    def arm(fn,compute):
        p,layers,x = case(mode,dtype,bits,device)
        p["allow_autapses"] = layers[0].allow_autapses = (mode=="frenkel")
        g = torch.Generator(device="cpu").manual_seed(123)
        # Capture quantizer and expansion results to check identity of handoff.
        # Baseline function has its own globals namespace, so instrument there.
        q,expanded = [],[]
        original_q,original_expand = snn.quantize_weight,snn.expand_input_copies
        def quantize(*a,**kw):
            result = original_q(*a,**kw)
            q.append(result)
            return result
        def expand(*a,**kw):
            result = original_expand(*a,**kw)
            expanded.append(result)
            return result
        sink,tile,diag = [],[],{}
        with monkeypatch.context() as m,torch.no_grad(),rng_scope(noise=g):
            m.setattr(nm.recurrent_layer,"compute_activity",compute)
            m.setitem(fn.__globals__,"quantize_weight",quantize)
            m.setitem(fn.__globals__,"expand_input_copies",expand)
            out,recs = fn(x[:2],layers,p,forward_diagnostics=diag,
                           _eprop_weight_sink=sink,_eprop_input_sink=tile)
        assert len(q)==3 and len(expanded)==len(tile)==len(sink)==1
        assert all(a is b for a,b in zip(q,sink[0])) and tile[0] is expanded[0]
        assert all((a is b)==(bits is None) for a,b in zip(q,
                   (layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights)))
        return ([record(t) for t in [out,*recs]],[fields(layer) for layer in layers],
                [record(t) for t in q],record(tile[0]),clone(diag),g.get_state())
    a=arm(eager_run,eager_hidden)
    assert counts==[0,0]
    b=arm(candidate_run,candidate_hidden)
    assert counts==[8,8]
    exact(a,b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
def test_exact_native_and_trace_replay(device,mode,monkeypatch):
    from torch.utils.data import DataLoader, TensorDataset
    from scripts.tests.test_rsnn_rng_contract import training_arm
    eager_hidden,eager_run = load_pinned()
    candidate_hidden,candidate_run = nm.recurrent_layer.compute_activity,snn.run_snn
    original_hidden,original_readout = nm._step_manual_recurrent,snn._step_eprop_readout
    original_step = torch.optim.Adamax.step
    def loader(*a,**kw):
        kw.update(num_workers=0,pin_memory=False)
        return DataLoader(*a,**kw)
    def arm(fn,compute,candidate):
        count=[0,0]
        batches,states=[],[]
        def hidden(*a,**kw):
            count[0]+=1
            return original_hidden(*a,**kw)
        def readout(*a,**kw):
            count[1]+=1
            return original_readout(*a,**kw)
        def forward(*a,**kw):
            out,recs=fn(*a,**kw)
            batches.append((len(kw["inputs"]),[record(t) for t in [out,*recs]],fields(kw["layers"][0])))
            return out,recs
        def step(opt,*a,**kw):
            result=original_step(opt,*a,**kw)
            states.append(clone(opt.state_dict()))
            return result
        with monkeypatch.context() as m:
            m.setattr(nm.recurrent_layer,"compute_activity",compute)
            m.setattr(nm,"_step_manual_recurrent",hidden)
            m.setattr(snn,"_step_eprop_readout",readout)
            m.setattr(training,"run_snn",forward)
            m.setattr(validation,"run_snn",forward)
            m.setattr(training,"DataLoader",loader)
            m.setattr(validation,"DataLoader",loader)
            m.setattr(torch.optim.Adamax,"step",step)
            result=training_arm(mode,device,20.,"expected_accuracy",False,monkeypatch)
            p,layers,x=case(mode,torch.float32,1,device)
            p.update(evaluation_metric="expected_accuracy",random_tie_breaking=True,
                     evaluation_noise="configured",rng_master_seed=987,rng_evaluation_purpose="trace_test")
            ds=TensorDataset(torch.cat((x,x[:2])).cpu(),torch.arange(5)%3)
            capture,metadata=validation.capture_classification(ds,layers,p)
        assert len(states)==6 and metadata["batch_sizes"]==[3,2]
        assert count==([8*len(batches)]*2 if candidate else [0,0])
        metadata.pop("realization_id")  # UUID intentionally not a scientific value.
        arrays={k:[(str(a.dtype),a.shape,a.tobytes()) for a in values] for k,values in capture.items()}
        return result,states,batches,arrays,metadata
    exact(arm(eager_run,eager_hidden,False),arm(candidate_run,candidate_hidden,True))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("extended", [False,True])
def test_failed_forward_never_publishes_handoffs(device,extended,monkeypatch):
    """Inject after the accepted input projection check, before hidden acceptance."""
    pinned = load_pinned() if os.environ.get("RSNN_S2_BASELINE_NEURON") else None
    candidate_hidden,candidate_run = nm.recurrent_layer.compute_activity,snn.run_snn
    original = nm._step_manual_recurrent
    def arm(compute,fn,candidate):
        p,layers,x=case("frenkel",torch.float32,1,device)
        p["return_extended_recs"]=extended
        g=torch.Generator(device="cpu").manual_seed(123)
        sink,tile,diag=[],[],{}
        count=[]
        def observe(*a,**kw):
            count.append(1)
            return original(*a,**kw)
        def corrupt(model,input_activity,*a,**kw):
            drive=input_activity.clone()
            drive[0,2,0]=-float("inf")
            return compute(model,drive,*a,**kw)
        with monkeypatch.context() as m,torch.no_grad(),rng_scope(noise=g):
            m.setattr(nm.recurrent_layer,"compute_activity",corrupt)
            m.setattr(nm,"_step_manual_recurrent",observe)
            with pytest.raises(FloatingPointError,match="Non-finite pre-clamp") as caught:
                fn(x,layers,p,forward_diagnostics=diag,
                   _eprop_weight_sink=sink,_eprop_input_sink=tile)
        assert not sink and not tile and not diag
        assert len(count)==(8 if candidate else 0)
        return str(caught.value),fields(layers[0]),g.get_state()
    got=arm(candidate_hidden,candidate_run,True)
    if pinned is not None:
        exact(got,arm(pinned[0],pinned[1],False))
