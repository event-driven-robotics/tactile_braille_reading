"""M1b: exact native replay and forward-local weak reference boundaries."""
import ast
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
from unittest.mock import patch
import weakref

import pytest
import torch

from scripts.research.rsnn_memory_m1b_static import BASE_BLOB, blob, transform
from scripts.tests.test_corrected_eprop import DEVICES, DTYPES, MODES
from scripts.tests.test_rsnn_checkpoint import case
from scripts.tests.test_rsnn_memory_m1 import exercise, freeze, layer_state
from scripts.tests.test_rsnn_rng_contract import global_state
from utils import neuron_models as nm, snn, train_snn as training
from utils.rsnn_rng import rng_scope


def pinned_forward():
    path=os.environ.get("RSNN_M1B_BASELINE_SNN")
    if path:
        source=Path(path).read_text(encoding="utf-8")
    else:
        # Ordinary CI can reconstruct and hash the exact previous source
        # without git history or a separate export.
        from scripts.research.rsnn_memory_m3b_static import restore
        source=transform(restore("utils/snn.py",Path(snn.__file__).read_text(encoding="utf-8")),True)
    assert blob(source)==BASE_BLOB
    node=next(n for n in ast.parse(source).body
              if isinstance(n,ast.FunctionDef) and n.name=="run_snn")
    namespace=dict(vars(snn))  # include currently installed test instrumentation
    exec(compile(ast.Module(body=[node],type_ignores=[]),path or "<verified M2a>", "exec"),namespace)
    return namespace["run_snn"]


class ForwardObserver:
    """Observe actual consumer calls, never retain a tensor or storage.

    No frame locals, tracing, GC or CUDA cache clearing. Optional memory samples
    are taken only at phase boundaries, never at every timestep.
    """
    def __init__(self,T,release,manual=True,sample=None,capture=True,fault=None):
        self.T=T
        self.release=release
        self.manual=manual
        self.sample=sample
        self.capture=capture
        self.fault=fault
        self.events=[]
        self.samples=[]
        self.values=[]
        self.input_ref=None
        self.readout_ref=None
        self.steps=[]
        self.assembled=None
        self.quantized=[]
        self.expanded=None
        self.hidden_writes=0

    def mark(self,label):
        self.events.append(label)
        if self.sample is not None:
            self.samples.append(dict(phase=label,**self.sample()))
        if self.fault==label:
            raise FloatingPointError("injected "+label+" rejection")

    def snapshot(self,label,v):
        if self.capture:
            self.values.append((label,freeze(v)))

    def check_released(self,ref):
        assert ref is not None and (ref() is None)==self.release

    @contextmanager
    def install(self):
        finite,einsum,stack=snn.finite_tensors,torch.einsum,torch.stack
        step,softmax,activity=snn._step_eprop_readout,snn.probability_softmax,snn.check_activity
        hidden=nm.recurrent_layer.compute_activity
        quantize,expand=snn.quantize_weight,snn.expand_input_copies
        write=nm._record_direct_hidden_step

        def observe_quantize(*a,**kw):
            result=quantize(*a,**kw)
            self.quantized.append(weakref.ref(result))
            return result

        def observe_expand(*a,**kw):
            result=expand(*a,**kw)
            self.expanded=weakref.ref(result)
            return result

        def observe_write(*a,**kw):
            write(*a,**kw)
            self.hidden_writes+=1

        def observe_finite(named,stage):
            finite(named,stage)
            for name,v in named:
                if name=="input projection":
                    self.input_ref=weakref.ref(v)
                    self.snapshot(name,v)
                    self.mark("input_projection_checked")
                elif name=="readout projection":
                    self.readout_ref=weakref.ref(v)
                    self.snapshot(name,v)
                    self.mark("readout_projection_checked")

        def observe_hidden(model,*a,**kw):
            self.mark("hidden_entry")
            result=hidden(model,*a,**kw)
            self.mark("hidden_exit")
            return result

        def observe_einsum(equation,*a,**kw):
            # Input projection uses separate operands; readout uses one tuple.
            if equation=="abc,cd->abd" and len(a)==1 and isinstance(a[0],tuple):
                assert nm._DIRECT_HIDDEN_HISTORY.get() is None
                self.check_released(self.input_ref)
                self.mark("readout_projection_entry")
                result=einsum(equation,*a,**kw)
                self.mark("readout_projection_complete")
                return result
            return einsum(equation,*a,**kw)

        def observe_step(state,projection_t,beta,bias):
            assert self.readout_ref() is not None
            if self.steps:
                assert state is self.steps[-1]()
            result=step(state,projection_t,beta,bias)
            self.steps.append(weakref.ref(result))
            if len(self.steps)==3 and self.fault=="readout_step":
                self.mark("readout_step")
            if len(self.steps)==self.T:
                self.mark("recurrence_complete")
            return result

        def observe_stack(values,*a,**kw):
            if (self.manual and len(self.steps)==self.T and len(values)==self.T
                    and all(v is ref() for v,ref in zip(values,self.steps))):
                assert self.assembled is None
                self.check_released(self.readout_ref)
                self.mark("history_stack_entry")
                result=stack(values,*a,**kw)
                self.assembled=weakref.ref(result)
                self.mark("history_stack_complete")
                return result
            return stack(values,*a,**kw)

        def observe_softmax(v):
            assert self.assembled is not None and v is self.assembled()
            assert all((ref() is None)==self.release for ref in self.steps)
            self.check_released(self.readout_ref)
            self.mark("softmax_entry")
            result=softmax(v)
            self.mark("softmax_complete")
            return result

        def observe_activity(out,recs,x,params,layers):
            self.check_released(self.input_ref)
            if self.manual:
                assert recs[2] is self.assembled()
                self.check_released(self.readout_ref)
                assert all((ref() is None)==self.release for ref in self.steps)
            self.mark("activity_entry")
            activity(out,recs,x,params,layers)
            self.mark("activity_accepted")

        with ExitStack() as context:
            for obj,name,fn in (
                (snn,"finite_tensors",observe_finite),(torch,"einsum",observe_einsum),
                (torch,"stack",observe_stack),(snn,"_step_eprop_readout",observe_step),
                (snn,"probability_softmax",observe_softmax),(snn,"check_activity",observe_activity),
                (nm.recurrent_layer,"compute_activity",observe_hidden),
                (snn,"quantize_weight",observe_quantize),(snn,"expand_input_copies",observe_expand),
                (nm,"_record_direct_hidden_step",observe_write)):
                context.enter_context(patch.object(obj,name,fn))
            yield self

    def accepted(self,out,recs,kwargs):
        assert self.events[-1]=="activity_accepted"
        assert nm._DIRECT_HIDDEN_HISTORY.get() is None
        if self.manual:
            assert len(self.steps)==self.T and recs[2] is self.assembled()
        sink=kwargs.get("_eprop_weight_sink")
        tile=kwargs.get("_eprop_input_sink")
        if sink is not None:
            assert len(sink)==1 and len(self.quantized)==3
            # At the return boundary, all handed-off tensors remain actual objects.
            assert all(ref() is v for ref,v in zip(self.quantized,sink[0]))
        if tile is not None:
            assert len(tile)==1 and self.expanded() is tile[0]
        if self.release:
            assert self.input_ref() is None and self.readout_ref() is None
            assert all(ref() is None for ref in self.steps)
        return self.events,self.values,self.hidden_writes


def run_observed(inputs,layers,params,baseline,observer,**kwargs):
    with observer.install():
        fn=pinned_forward() if baseline else snn.run_snn
        out,recs=fn(inputs,layers,params,**kwargs)
    observer.accepted(out,recs,kwargs)
    return out,recs


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("bits",[None,1,8])
def test_exact_forward_lifetimes(device,dtype,mode,bits):
    def arm(baseline):
        p,layers,x=case(mode,dtype,bits,device)
        p.update(return_extended_recs=False,allow_autapses=mode=="frenkel")
        layers[0].allow_autapses=p["allow_autapses"]
        g=torch.Generator(device="cpu").manual_seed(123)
        before=freeze(global_state(device))
        results=[]
        with torch.no_grad(),rng_scope(noise=g):
            for src in (x,x[:2]):
                kw=dict(_eprop_weight_sink=[],_eprop_input_sink=[])
                observer=ForwardObserver(8,not baseline)
                out,recs=run_observed(src,layers,p,baseline,observer,**kw)
                assert observer.hidden_writes==16
                results.append(freeze((out,recs,kw,layer_state(layers),observer.events,observer.values)))
        assert freeze(global_state(device))==before
        return results,freeze(g.get_state())
    assert arm(True)==arm(False)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("route",["public","weight_only","input_only","debug","diagnostics",
                                  "extended","grad_enabled","bptt"])
def test_excluded_forward_lifetimes(device,route):
    def arm(baseline):
        p,layers,x=case("bptt_exponential" if route=="bptt" else "bellec",torch.float32,8,device)
        p.update(return_extended_recs=route=="extended",debug=route=="debug")
        grad=route in ("grad_enabled","bptt")
        x.requires_grad_(grad)
        kw={}
        if route not in ("public","input_only","grad_enabled","bptt"):
            kw["_eprop_weight_sink"]=[]
        if route not in ("public","weight_only","grad_enabled","bptt"):
            kw["_eprop_input_sink"]=[]
        if route=="diagnostics":
            kw["forward_diagnostics"]={}
        g=torch.Generator(device="cpu").manual_seed(17)
        observer=ForwardObserver(8,False,manual=p["eprop"])
        with torch.set_grad_enabled(grad),rng_scope(noise=g):
            out,recs=run_observed(x,layers,p,baseline,observer,**kw)
            deriv=torch.autograd.grad(recs[0].sum(),(x,layers[0].ff_weights)) if grad else ()
        assert observer.hidden_writes==0
        assert len(recs)==(5 if route=="extended" else 3)
        return freeze((out,recs,kw,deriv,layer_state(layers),g.get_state(),
                       observer.events,observer.values))
    assert arm(True)==arm(False)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("fault",["input_projection_checked","hidden","readout_projection_checked",
                                  "readout_step","history_stack_entry","softmax_entry","activity_accepted"])
def test_forward_rejection_order_and_publication(device,fault):
    def arm(baseline):
        p,layers,x=case("frenkel",torch.float32,8,device)
        p["return_extended_recs"]=False
        g=torch.Generator(device="cpu").manual_seed(123)
        with torch.no_grad(),rng_scope(noise=g):
            snn.run_snn(x,layers,p)
        attrs=("refractory_rec","clamp_rec","threshold_rec")
        previous=[getattr(layers[0],k) for k in attrs]
        normal=torch.normal
        draws=[]
        def sample(*a,**kw):
            result=normal(*a,**kw)
            draws.append(1)
            if fault=="hidden" and len(draws)==3:
                return result.new_tensor(float("nan"))
            return result
        observer=ForwardObserver(8,not baseline,fault=fault)
        kw=dict(_eprop_weight_sink=[],_eprop_input_sink=[])
        with torch.no_grad(),rng_scope(noise=g),patch.object(torch,"normal",sample):
            with pytest.raises(FloatingPointError) as caught:
                run_observed(x,layers,p,baseline,observer,**kw)
        assert not kw["_eprop_weight_sink"] and not kw["_eprop_input_sink"]
        assert nm._DIRECT_HIDDEN_HISTORY.get() is None
        prior=fault in ("input_projection_checked","hidden")
        assert all((getattr(layers[0],k) is v)==prior for k,v in zip(attrs,previous))
        assert len(draws)==(0 if fault=="input_projection_checked" else 8)
        return freeze((type(caught.value).__name__,str(caught.value),observer.events,
                       observer.values,observer.hidden_writes,layer_state(layers),g.get_state()))
    assert arm(True)==arm(False)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("config",[0,1])
def test_exact_pinned_m2a_native_replay(device,dtype,mode,config,monkeypatch):
    def arm(baseline):
        traces=[]
        def forward(inputs,layers,params,**kw):
            observer=ForwardObserver(params["data_steps"],not baseline)
            out,recs=run_observed(inputs,layers,params,baseline,observer,**kw)
            assert observer.hidden_writes==2*params["data_steps"]
            traces.append(freeze((observer.events,observer.values,observer.hidden_writes)))
            return out,recs
        with monkeypatch.context() as m:
            m.setattr(training,"run_snn",forward)
            result=exercise(device,dtype,mode,"ordinary",config,False,monkeypatch)
        assert len(traces)==4
        return result,traces
    assert arm(True)==arm(False)
