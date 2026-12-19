"""M5c.2 production dispatch, private ownership and independently pinned native replay."""
from contextlib import ExitStack, nullcontext
import os

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from scripts.research.rsnn_memory_m5c2_static import reference_namespace
from scripts.tests import test_rsnn_streaming_s1 as s1
from scripts.tests.test_corrected_eprop import DEVICES, DTYPES, MODES
from scripts.tests.test_rsnn_memory_m1 import exercise, freeze
from scripts.tests.test_rsnn_rng_contract import global_state
from utils import train_snn as training

FLAGS=s1.FLAGS
CONFIGS=s1.CONFIGS
EXTRA=[(True,True,False),(False,False,False),(True,True,True),(False,False,True)]
FAULTS=("threshold","missing_gate","autapses","late_step","gate")
EXCLUSIONS=("custom_params","target_list","autocast","inference","mixed_threshold",
            "subclass_gate","invalid_gate_dtype","unsupported_precision","function_mode","dispatch_mode")
INPUT_KEYS=("expanded_input_history","readout_probability_history","one_hot_targets",
    "hidden_pre_reset_membrane_history","hidden_spike_history","input_math_weights",
    "recurrent_math_weights","readout_math_weights","refractory_mask","clamp_gate","realized_threshold")

def reference():
    return reference_namespace(os.environ.get("RSNN_M5C2_BASELINE"))

def run(arm,device,dtype,mode,config,flags,monkeypatch,*,fault=None,excluded=None,nonfinite=False):
    args,targets,_=s1.fixture(device,dtype,mode,config,flags,config==(True,False,False))
    if fault=="threshold":
        args["nominal_threshold"]=0.
    if fault=="missing_gate":
        args["clamp_gate"]=None
    if fault=="autapses":
        args["params"]["allow_autapses"]="invalid"
    if excluded=="custom_params":
        args["params"]=type("CustomParams",(dict,),{})(args["params"])
    if excluded=="target_list":
        args["grad_targets"]=list(targets)
    if excluded=="mixed_threshold":
        args["realized_threshold"]=args["realized_threshold"].double()
    if excluded=="subclass_gate":
        class Gate(torch.Tensor):
            pass
        args["clamp_gate"]=args["clamp_gate"].as_subclass(Gate)
    if excluded=="invalid_gate_dtype":
        args["clamp_gate"]=args["clamp_gate"].to(dtype)
    if nonfinite:
        args["expanded_input_history"][1,0,:]=args["expanded_input_history"].new_tensor([float("inf"),-float("inf"),-0.])
        args["expanded_input_history"][2,1,0]=float("nan")
        args["clamp_gate"][1,0,0]=False
        args["clamp_gate"][2,1,1]=False
    inputs=lambda:freeze([args.get(k) for k in INPUT_KEYS])
    before,masters,rng=inputs(),freeze(targets),freeze(global_state(device))
    old_grad=[w.grad for w in targets]
    snapshots=[]
    gate_events=[]
    decisions=[]
    current=None
    previous=[]
    t_now=None
    ns=reference() if arm=="R" else vars(training)
    original=ns["_step_eprop"]
    fn=ns["grads_batch"]
    gate_out=torch.Tensor.__mul__
    gate_in=torch.Tensor.mul_
    guard=training._can_reuse_eprop_clamp_result
    def qualify(*a,**kw):
        value=guard(*a,**kw)
        decisions.append(value)
        return value
    def gate_call(op,inplace,dst,other,*a,**kw):
        is_gate=(current is not None and isinstance(other,torch.Tensor)
                 and other.dtype==torch.bool and other.ndim==3
                 and any(dst is v for v in current.state_derivative_traces))
        if not is_gate:
            return op(dst,other,*a,**kw)
        assert all(dst is not v for v,_ in previous)
        assert all(dst.untyped_storage().data_ptr()!=v.untyped_storage().data_ptr()
                   for v,_ in previous)
        gate_events.append((t_now,inplace))
        if fault=="gate" and t_now==3:
            raise RuntimeError("injected gate failure")
        version=None if torch.is_inference(dst) else dst._version
        result=op(dst,other,*a,**kw)
        assert (result is dst)==inplace
        if inplace and version is not None:
            assert dst._version==version+1
        if not inplace:
            assert dst.untyped_storage().data_ptr()!=result.untyped_storage().data_ptr()
        return result
    def out(dst,other,*a,**kw):
        return gate_call(gate_out,False,dst,other,*a,**kw)
    def inner(dst,other,*a,**kw):
        return gate_call(gate_in,True,dst,other,*a,**kw)
    def step(state,t,*a,**kw):
        nonlocal current,t_now
        current,t_now=state,t
        assert t==len(snapshots)
        if fault=="late_step" and t==3:
            raise RuntimeError("injected late step failure")
        previous[:]=[(v,freeze(v)) for v in state.state_derivative_traces+state.filtered_eligibility_traces if v is not None]
        try:
            result=original(state,t,*a,**kw)
            snapshots.append(freeze([*[getattr(state,k) for k in s1.FIELDS],
                                      [w.grad for w in targets]]))
            return result
        finally:
            assert all(freeze(v)==saved for v,saved in previous)
            previous.clear()
            current=None
    class FunctionMode(TorchFunctionMode):
        def __torch_function__(self,func,types,args=(),kwargs=None):
            return func(*args,**(kwargs or {}))
    class DispatchMode(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            return func(*args,**(kwargs or {}))
    ctx=(torch.autocast(device_type="cuda",dtype=torch.float16) if excluded=="autocast" else
         torch.inference_mode() if excluded=="inference" else
         FunctionMode() if excluded=="function_mode" else
         DispatchMode() if excluded=="dispatch_mode" else nullcontext())
    error=None
    with monkeypatch.context() as m,ctx:
        m.setattr(torch.Tensor,"__mul__",out)
        m.setattr(torch.Tensor,"mul_",inner)
        if arm=="G":
            m.setattr(training,"_can_reuse_eprop_clamp_result",qualify)
            m.setattr(training,"_step_eprop",step)
        else:
            ns["_step_eprop"]=step
        try:
            assert fn(**args) is None
        except (ValueError,TypeError,RuntimeError) as exc:
            error=(type(exc).__name__,str(exc))
    assert before==inputs() and masters==freeze(targets) and rng==freeze(global_state(device))
    science=freeze(dict(snapshots=snapshots,gradients=[w.grad for w in targets],
                        identity=[w.grad is g for w,g in zip(targets,old_grad)],error=error))
    return science,decisions,gate_events

def compare(device,dtype,mode,config,flags,monkeypatch,**kw):
    r,rd,re=run("R",device,dtype,mode,config,flags,monkeypatch,**kw)
    g,gd,ge=run("G",device,dtype,mode,config,flags,monkeypatch,**kw)
    assert r==g
    assert rd==[]
    assert [t for t,_ in re]==[t for t,_ in ge]
    assert all(not ip for _,ip in re)
    fault=kw.get("fault")
    excluded=kw.get("excluded")
    qualified=(device=="cuda:0" and config[1] and any(flags[:2]) and excluded is None
               and fault not in ("threshold","missing_gate","autapses"))
    called=(config[1] and any(flags[:2]) and fault not in ("threshold","missing_gate","autapses")
            and excluded!="invalid_gate_dtype")
    assert gd==([qualified] if called else [])
    assert all(ip==qualified for _,ip in ge)
    if not fault and excluded is None:
        assert g["error"] is None
        assert len(g["snapshots"])==(4 if any(flags) else 0)
        assert len(ge)==(4*sum(flags[:2]) if config[1] else 0)
        assert [v is not None for v in g["gradients"]]==list(flags)
    if fault in ("threshold","missing_gate","autapses"):
        assert g["error"][0]=="ValueError" and not g["snapshots"] and not ge
    if fault in ("late_step","gate"):
        assert g["error"]==["RuntimeError", "injected "+("late step" if fault=="late_step" else "gate")+" failure"]
        assert len(g["snapshots"])==3
        assert len(ge)==3*sum(flags[:2])+int(fault=="gate")
    return g

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("config",CONFIGS)
@pytest.mark.parametrize("flags",FLAGS)
def test_exact_production_recurrence(device,dtype,mode,config,flags,monkeypatch):
    compare(device,dtype,mode,config,flags,monkeypatch)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("config",EXTRA)
def test_additional_reset_clamp_routes(device,dtype,mode,config,monkeypatch):
    compare(device,dtype,mode,config,(True,True,True),monkeypatch)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("fault",FAULTS)
def test_failure_visibility(device,dtype,mode,fault,monkeypatch):
    compare(device,dtype,mode,(False,True,False),(True,True,False),monkeypatch,fault=fault)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
def test_nonfinite_and_signed_zero(device,dtype,mode,monkeypatch):
    compare(device,dtype,mode,(False,True,False),(True,True,True),monkeypatch,nonfinite=True)

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("excluded",EXCLUSIONS)
def test_excluded_standalone_routes(mode,excluded,monkeypatch):
    dtype=torch.float16 if excluded=="unsupported_precision" else torch.float32
    compare("cuda:0",dtype,mode,(False,True,False),(True,True,True),monkeypatch,excluded=excluded)

def native(device,dtype,mode,route,config,monkeypatch,fault=None):
    records=[]
    guard=training._can_reuse_eprop_clamp_result
    decisions=[]
    def qualify(*a,**kw):
        value=guard(*a,**kw)
        decisions.append(value)
        return value
    for arm in ("R","G"):
        decisions.clear()
        fn=reference()["grads_batch"] if arm=="R" else training.grads_batch
        with monkeypatch.context() as m:
            m.setattr(training,"grads_batch",fn)
            m.setattr(training,"_can_reuse_eprop_clamp_result",qualify)
            row=exercise(device,dtype,mode,route,config,False,monkeypatch,fault=fault)
        records.append(row)
        if arm=="R" or config==0 or mode.startswith("bptt"):
            assert not decisions
        else:
            count=4 if fault is None else 1 if fault in ("activity","handoff") else 2
            assert decisions==[device=="cuda:0"]*count
    assert records[0]==records[1]

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("config",[0,1])
def test_native_exact_replay(device,dtype,mode,config,monkeypatch):
    native(device,dtype,mode,"ordinary",config,monkeypatch)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode,route",[("bellec","debug"),("frenkel","extended"),
                                      ("bptt_linear","ordinary"),("bptt_exponential","ordinary")])
def test_native_other_routes(device,mode,route,monkeypatch):
    native(device,torch.float32,mode,route,1,monkeypatch)

@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("fault",["activity","handoff","gradient","preupdate","postupdate"])
def test_native_faults(device,mode,fault,monkeypatch):
    native(device,torch.float32,mode,"ordinary",1,monkeypatch,fault)
