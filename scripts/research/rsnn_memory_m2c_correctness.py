"""Exact M2c three-arm native correctness; no training or optimizer."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from unittest.mock import patch
import weakref
import torch

from scripts.research import rsnn_memory_m2c_core as core
from scripts.research.rsnn_memory_m5b_correctness import (
    fixture, CONFIGS, FAULT_CONFIG, expected, TorchProxy)
from scripts.tests.test_rsnn_memory_m1 import freeze, layer_state
from scripts.tests.test_rsnn_rng_contract import global_state
from scripts.tests.test_rsnn_checkpoint import case
from utils import neuron_models as nm, snn, train_snn as training
from utils.rsnn_rng import rng_scope

DEVICES=("cpu","cuda:0")
DTYPES=(torch.float32,torch.float64)
ATTRS=core.ATTRS
FAULTS=(
    ((0,0,"nan",0),), ((3,1,"inf",1),), ((6,2,"-inf",0),),
    ((3,3,"nan",1),),
    ((0,3,"nan",0),(6,0,"inf",1)),
    ((0,1,"-inf",0),(6,3,"nan",1)),
    ((3,2,"nan",0),(3,3,"inf",1)),
    ((0,0,"nan",0),(0,1,"inf",1),(0,2,"-inf",0),(6,3,"nan",1)),
)
GROUPS=dict(native_clean=24,native_fault=32,boundary=4,late_draw=4,
            natural_fault=4,late_publication=4,eligibility=24,excluded_network=20,excluded_direct=9)

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                                     allow_nan=False).encode()).hexdigest()

def attr_state(model):
    return freeze([getattr(model,k,None) for k in ATTRS])

def native(reference,arm,device,dtype,config,faults=(),boundary=False,late=False,natural=False,late_publish=False):
    model,x,w,lower,init=fixture(device,dtype,config)
    T=config[-1]
    if boundary:
        assert T==1 and lower is not None
        v=x.new_tensor(lower)
        x[:,0,:]=torch.stack((torch.nextafter(v,v.new_tensor(-float("inf"))),
                              v,torch.nextafter(v,v.new_tensor(float("inf")))))
        w.zero_()
    g=torch.Generator(device="cpu").manual_seed(1317)
    before=freeze(global_state(device))
    start=freeze(g.get_state())
    actual_write=nm._record_direct_hidden_step
    normal=torch.normal
    draws=[]
    state={}
    completed=[]
    observations=[]

    def noise(*a,**kw):
        assert kw.get("generator") is g
        if state["fail_draw"] and state["draw_attempts"]==2:
            state["draw_attempts"]+=1
            raise RuntimeError("injected late threshold sampling failure")
        state["draw_attempts"]+=1
        result=normal(*a,**kw)
        draws.append(freeze(result))
        return result

    def step_wrapper(fn):
        def step(*a,**kw):
            t=len(state["steps"])
            state["in_step"]=True
            state["t"]=t
            state["draws_at_entry"]=state["draw_attempts"]
            model_arg=a[0]
            assert model_arg is model
            if t:
                assert a[3] is state["carry"][0]() and a[4] is state["carry"][1]()
            ref_enabled=config[3] is not None and config[3]>0
            want_ref=(model.ref_per_tensor[:state["batch"],:3]>0
                      if ref_enabled else torch.zeros_like(a[4],dtype=torch.bool))
            result=fn(*a,**kw)
            state["in_step"]=False
            assert len(result)==7
            assert torch.equal(result[6],want_ref)
            state["ref_masks"].append(want_ref.cpu().tolist())
            if lower is not None:
                gate=(result[4]>=float(lower)).detach()
                state["clamp_masks"].append(gate.cpu().tolist())
                if arm=="C":
                    assert state["bool_values"][-1]==freeze(gate)
                else:
                    assert torch.equal(a[6][-1],gate)
                if boundary:
                    assert gate.cpu().tolist()==[[False,True,True]]*state["batch"]
            state["refs"]=[weakref.ref(result[k]) for k in (4,5,0,2)]
            state["carry"]=[weakref.ref(result[k]) for k in (0,1)]
            state["ref_actual"]=weakref.ref(result[6])
            state["step_values"].append(freeze(result))
            state["counter_values"].append(freeze(getattr(model,"ref_per_tensor",None)))
            state["steps"].append(t)
            state["events"].append(["step",t])
            return result
        return step

    def finite(value):
        t,k=divmod(len(state["calls"]),4)
        assert t==len(state["steps"])-1 and value is state["refs"][k]()
        assert value.numel()==state["batch"]*3 and value.dtype==dtype
        state["calls"].append([t,k,value.numel(),list(value.stride())])
        state["events"].append(["finite",t,k])
        for ft,fk,kind,index in state["faults"]:
            if (t,k)==(ft,fk):
                value=value.clone()
                if index:
                    value[-1,-1]=float(kind)
                else:
                    value[0,0]=float(kind)
        result=torch.isfinite(value)
        state["component_flags"].append(bool(result.all()))
        return result

    def write(history,t,value):
        assert t==len(state["bool_writes"])
        core.layout(history,state["batch"],T,3,x.device)
        assert history.untyped_storage().data_ptr()!=value.untyped_storage().data_ptr()
        assert all(history is not old for old in state["previous"])
        if arm=="F":
            assert not state["in_step"] and value is state["ref_actual"]()
            assert state["events"][-1]==["finite",t,3]
        else:
            assert arm=="C" and state["in_step"] and t==state["t"]
            assert state["draw_attempts"]==state["draws_at_entry"]
        if t==0:
            state["buffer"]=weakref.ref(history)
        assert history is state["buffer"]()
        actual_write(history,t,value)
        state["bool_writes"].append(t)
        state["bool_values"].append(freeze(value))
        state["bool_sources"].append(weakref.ref(value))
        if t>=2:
            assert state["bool_sources"][t-2]() is None

    def fp_write(history,t,value):
        assert value.dtype==dtype
        actual_write(history,t,value)
        state["events"].append(["write",t])

    def observe(label,self,*args):
        assert self is model
        if label=="activation":
            wanted=(arm=="F" and config[3] is not None and config[3]>0) or (arm=="C" and lower is not None)
            assert args==(wanted,True)
            state["active"]=wanted
            return
        previous=state["previous"]
        attached=[getattr(model,k,None) is old for k,old in zip(ATTRS,previous)]
        if label in ("loop_entry","loop_complete","raw_entry","raw_accepted","checks_accepted"):
            assert all(attached) and attr_state(model)==state["previous_values"]
        if label in ("loop_entry","loop_complete"):
            for i,(name,record) in enumerate(zip(("F","C"),args)):
                enabled=(config[3] is not None and config[3]>0) if i==0 else lower is not None
                if not enabled:
                    assert record is None
                elif arm==name:
                    core.layout(record,state["batch"],T,3,x.device)
                    if label=="loop_complete":
                        assert record is state["buffer"]()
                else:
                    assert type(record) is list and len(record)==(0 if label=="loop_entry" else T)
                    if label=="loop_complete":
                        assert len({v.untyped_storage().data_ptr() for v in record})==T
            if label=="loop_complete" and state["active"]:
                assert state["bool_writes"]==list(range(T))
        elif label=="raw_entry":
            state["flags"]=[torch.stack(v).cpu().tolist() for v in args]
        elif label.endswith("_published"):
            n={"refractory_published":1,"clamp_published":2,"threshold_published":3}[label]
            assert all(attached[n:])
            for k in range(n):
                if getattr(model,ATTRS[k],None) is not None:
                    assert not attached[k]
            if n in (1,2):
                v=getattr(model,ATTRS[n-1])
                masks=state["ref_masks"] if n==1 else state["clamp_masks"]
                if v is not None:
                    core.layout(v,state["batch"],T,3,x.device)
                    assert torch.equal(v.cpu(),torch.tensor(masks,dtype=torch.bool).permute(1,0,2))
                    if arm==("F" if n==1 else "C"):
                        assert v is state["buffer"]()
        state["marks"].append(label)

    class Proxy(TorchProxy):
        def stack(self,values,*a,**kw):
            if state.get("fail_publish") and state["marks"][-1:]==["clamp_published"]:
                assert len(values)==T and all(v.ndim==0 and v.dtype==dtype and v.device.type=="cpu" for v in values)
                raise RuntimeError("injected threshold publication failure")
            return torch.stack(values,*a,**kw)

    with torch.no_grad(),rng_scope(noise=g),patch.object(torch,"normal",noise),patch.object(nm,"_record_direct_hidden_step",fp_write):
        fn=core.function(reference,arm,"check",allow_cpu=True,observe=observe,
                         write=write,step_wrapper=step_wrapper,torch_proxy=Proxy(finite))
        for index,src in enumerate((x,x[:1])):
            if natural and index:
                src=src.clone()
                src[0,3,0]=float("nan")
            f=faults if index else ()
            want_raw,want_syn,want_error=expected(T,f)
            state.clear()
            state.update(batch=len(src),faults=f,calls=[],events=[],steps=[],marks=[],
                         previous=[getattr(model,k,None) for k in ATTRS],
                         previous_values=attr_state(model),ref_masks=[],clamp_masks=[],
                         bool_writes=[],bool_values=[],bool_sources=[],draw_attempts=0,
                         step_values=[],counter_values=[],component_flags=[],
                         fail_draw=bool(late and index),fail_publish=bool(late_publish and index),in_step=False)
            try:
                with nm._direct_hidden_history_scope(model,src,enabled=True):
                    out=fn(model,src,T,lower,w,False)
                error=None
            except (FloatingPointError,RuntimeError) as exc:
                out=None
                error=[type(exc).__name__,str(exc)]
            assert nm._DIRECT_HIDDEN_HISTORY.get() is None
            if state["fail_draw"]:
                assert error==["RuntimeError","injected late threshold sampling failure"]
                assert state["steps"]==[0,1] and state["draw_attempts"]==3
                assert len(state["calls"])==8
                assert state["marks"]==["loop_entry"]
                assert state["bool_writes"]==list(range(3 if arm=="C" else 2)) if state["active"] else not state["bool_writes"]
            else:
                if natural and index:
                    flags=state["component_flags"]
                    want_raw=[all(flags[4*t:4*t+3]) for t in range(T)]
                    want_syn=flags[3::4]
                    assert not want_raw[3] and not want_syn[3]
                    want_error=core.RAW_ERROR
                if state["fail_publish"]:
                    assert want_error is None and error==["RuntimeError","injected threshold publication failure"]
                else:
                    assert error==(None if want_error is None else ["FloatingPointError",want_error])
                assert state["flags"]==[want_raw,want_syn]
                assert state["flags"]==[[all(state["component_flags"][4*t:4*t+3]) for t in range(T)],state["component_flags"][3::4]]
                assert state["steps"]==list(range(T)) and len(state["calls"])==4*T
                want=[]
                for t in range(T):
                    want += [["step",t],["finite",t,0],["finite",t,1],["finite",t,2],
                             ["write",t],["write",t],["finite",t,3]]
                assert state["events"]==want
                marks=["loop_entry","loop_complete","raw_entry"]
                if all(want_raw):
                    marks.append("raw_accepted")
                    if all(want_syn):
                        marks += ["checks_accepted","refractory_published","clamp_published","threshold_published"]
                if state["fail_publish"]:
                    assert marks[-1]=="threshold_published"
                    marks.pop()
                assert state["marks"]==marks
                assert state["bool_writes"]==(list(range(T)) if state["active"] else [])
            failure_attached=None
            if error:
                failure_attached=[getattr(model,k,None) is old for k,old in zip(ATTRS,state["previous"])]
                if state["fail_publish"]:
                    assert failure_attached==[False,False,True]
                    assert freeze(model.threshold_rec)==state["previous_values"][2]
                else:
                    assert failure_attached==[True,True,True]
                    assert attr_state(model)==state["previous_values"]
                # A rejected-frame traceback may retain private storage; publication is the contract.
            else:
                assert len(out)==2
                for v in out:
                    assert v.shape==(len(src),T,3) and v.is_contiguous() and v.storage_offset()==0
                    assert v.stride()==(T*3,3,1)
                if state["active"]:
                    assert all(ref() is None for ref in state["bool_sources"])
            completed.append(dict(output=freeze(out),error=error,records=layer_state([model]),
                                  calls=state["calls"],events=state["events"],marks=state["marks"],
                                  flags=state.get("flags"),ref_masks=state["ref_masks"],
                                  clamp_masks=state["clamp_masks"],noise=freeze(g.get_state()),
                                  step_values=state["step_values"],counter_values=state["counter_values"],
                                  component_flags=state["component_flags"],failure_attached=failure_attached))
            observations.append(dict(active=state["active"],bool_writes=state["bool_writes"]))
    assert freeze(global_state(device))==before
    assert len(draws)==(T+2 if late else 2*T if config[4] else 0)
    if not draws:
        assert freeze(g.get_state())==start
    return dict(science=dict(forwards=completed,draws=draws,noise=freeze(g.get_state()),init=init),
                observations=observations)

def eligibility(reference,arm,device,dtype,mode,bits):
    p,layers,x=case(mode,dtype,bits,device)
    p.update(return_extended_recs=False,allow_autapses=mode=="frenkel")
    layers[0].allow_autapses=p["allow_autapses"]
    # Cover frozen and trainable recurrent families.
    layers[0].rec_weights.requires_grad_(bits!=8)
    p["train_rec_rec"]=bits!=8
    master=(layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights)
    g=torch.Generator(device="cpu").manual_seed(112)
    globals_before=freeze(global_state(device))
    results=[]
    activations=[]
    traces=[]
    writes=[]
    actual_step=training._step_eprop
    def eprop_step(state,t,*a,**kw):
        assert t==len(traces)
        result=actual_step(state,t,*a,**kw)
        traces.append(freeze([vars(state),[w.grad for w in master]]))
        return result
    def write(history,t,value):
        assert t==len(writes)
        nm._record_direct_hidden_step(history,t,value)
        writes.append(t)
    def observe(label,self,*args):
        if label=="activation":
            activations.append(args)
            assert args==(arm!="R",True)
    fn=core.function(reference,arm,"check",allow_cpu=True,observe=observe,write=write)
    observations=[]
    with torch.no_grad(),rng_scope(noise=g),patch.object(nm.recurrent_layer,"compute_activity",fn),patch.object(training,"_step_eprop",eprop_step):
        for src in (x,x[:1]):
            traces.clear()
            writes.clear()
            for v in master:
                v.grad=None
            weights,inputs=[],[]
            prob,recs=snn.run_snn(src,layers,p,_eprop_weight_sink=weights,_eprop_input_sink=inputs)
            assert len(weights)==len(inputs)==1 and nm._DIRECT_HIDDEN_HISTORY.get() is None
            rec=layers[0]
            target=torch.nn.functional.one_hot(torch.arange(len(src),device=src.device)%3,3)
            before=freeze([*master,*weights[0],inputs[0],prob,recs,layer_state(layers)])
            training.grads_batch(expanded_input_history=inputs[0].permute(1,0,2),
                readout_probability_history=prob.permute(1,0,2),one_hot_targets=target,
                nominal_threshold=p["spike_threshold"],hidden_pre_reset_membrane_history=recs[0].permute(1,0,2),
                hidden_spike_history=recs[1].permute(1,0,2),input_math_weights=weights[0][0],
                recurrent_math_weights=weights[0][1],readout_math_weights=weights[0][2],params=p,
                grad_targets=master,refractory_mask=rec.refractory_rec.permute(1,0,2),
                clamp_gate=rec.clamp_rec.permute(1,0,2),realized_threshold=rec.threshold_rec)
            assert freeze([*master,*weights[0],inputs[0],prob,recs,layer_state(layers)])==before
            assert all((v.grad is not None)==v.requires_grad for v in master)
            assert all(bool(torch.isfinite(v.grad).all()) for v in master if v.grad is not None)
            assert len(traces)==8 and writes==(list(range(8)) if arm!="R" else [])
            results.append(dict(forward=before,gradients=freeze([v.grad for v in master]),noise=freeze(g.get_state()),
                                traces=list(traces)))
            observations.append(dict(active=arm!="R",bool_writes=list(writes)))
    assert len(activations)==2 and freeze(global_state(device))==globals_before
    return dict(science=results,observations=observations)

NETWORK_ROUTES = ("public","weight_only","input_only","debug","diagnostics",
                  "extended","grad_enabled","bptt","linear","synapse")
DIRECT_ROUTES = ("cpu_disabled","strided","subclass","wrong_scope","unsupported_dtype")


def excluded_network(reference,arm,device,route):
    p,layers,x = case("bptt_exponential" if route=="bptt" else "bellec",
                      torch.float32,8,device)
    p.update(return_extended_recs=route=="extended",debug=route=="debug")
    if route=="linear":
        p["linear_decay"]=layers[0].linear_decay=True
    if route=="synapse":
        p["synapse"]=layers[0].use_synapse=True
        layers[0].alpha=.5
    grad = route in ("grad_enabled","bptt")
    x.requires_grad_(grad)
    kwargs={}
    if route not in ("public","input_only","grad_enabled","bptt"):
        kwargs["_eprop_weight_sink"]=[]
    if route not in ("public","weight_only","grad_enabled","bptt"):
        kwargs["_eprop_input_sink"]=[]
    if route=="diagnostics":
        kwargs["forward_diagnostics"]={}
    g=torch.Generator(device="cpu").manual_seed(17)
    seen=[]
    def observe(label,model,*args):
        if label=="activation":
            seen.append(list(args))
            assert args == (False,False)
    fn=core.function(reference,arm,"check",allow_cpu=True,observe=observe)
    before=freeze(global_state(device))
    with patch.object(nm.recurrent_layer,"compute_activity",fn),torch.set_grad_enabled(grad),rng_scope(noise=g):
        out,recs=snn.run_snn(x,layers,p,**kwargs)
        deriv=torch.autograd.grad(recs[0].sum(),(x,layers[0].ff_weights)) if grad else ()
    assert seen == [[False,False]]
    assert nm._DIRECT_HIDDEN_HISTORY.get() is None
    assert freeze(global_state(device))==before
    return dict(activation=seen,values=freeze([out,recs,layer_state(layers),deriv,kwargs,g.get_state()]))


def excluded_direct(reference,arm,device,route):
    dtype=torch.float16 if route=="unsupported_dtype" else torch.float32
    # CPU-disabled specifically demonstrates no candidate activation although
    # the existing M2a direct route itself remains active.
    model,x,w,lower,_=fixture(device,dtype,(False,-.5,False,2,None,7))
    if route=="strided":
        x=x.transpose(1,2).contiguous().transpose(1,2)
        assert not x.is_contiguous()
    if route=="subclass":
        class Derived(nm.recurrent_layer):
            pass
        model.__class__=Derived
    scoped=x.clone() if route=="wrong_scope" else x
    seen=[]
    def observe(label,self,*args):
        if label=="activation":
            seen.append(list(args))
            assert not args[0]
    fn=core.function(reference,arm,"check",allow_cpu=route!="cpu_disabled",observe=observe)
    g=torch.Generator(device="cpu").manual_seed(17)
    before=freeze(global_state(device))
    with torch.no_grad(),rng_scope(noise=g),nm._direct_hidden_history_scope(model,scoped,enabled=True):
        out=fn(model,x,7,lower,w,False)
    assert seen==[[False,route in ("cpu_disabled","unsupported_dtype")]]
    assert nm._DIRECT_HIDDEN_HISTORY.get() is None
    assert freeze(global_state(device))==before
    return dict(activation=seen,values=freeze([out,layer_state([model]),g.get_state()]))



def run(reference,out):
    counts={}
    seen=set()
    with out.open("x",encoding="utf-8") as f:
        def add(group,key,fn):
            identity=group+":"+key
            assert identity not in seen
            rows={a:fn(a) for a in core.ARMS}
            observations={a:v["observations"] for a,v in rows.items() if isinstance(v,dict) and "science" in v}
            science={a:v["science"] if a in observations else v for a,v in rows.items()}
            assert science["R"]==science["F"]==science["C"],identity
            f.write(json.dumps(dict(id=identity,group=group,arms=list(core.ARMS),exact=True,
                reference=science["R"],arm_hashes={a:digest(v) for a,v in science.items()},
                observations=observations),allow_nan=False)+"\n")
            f.flush()
            counts[group]=counts.get(group,0)+1
            seen.add(identity)
        for device,dtype in itertools.product(DEVICES,DTYPES):
            prefix=f"{device}/{dtype}"
            for j,c in enumerate(CONFIGS):
                add("native_clean",f"{prefix}/{j}",lambda a:native(reference,a,device,dtype,c))
            for j,fs in enumerate(FAULTS):
                add("native_fault",f"{prefix}/{j}",lambda a:native(reference,a,device,dtype,FAULT_CONFIG,fs))
            add("boundary",prefix,lambda a:native(reference,a,device,dtype,(False,-.5,True,2,None,1),boundary=True))
            add("late_draw",prefix,lambda a:native(reference,a,device,dtype,FAULT_CONFIG,late=True))
            add("natural_fault",prefix,lambda a:native(reference,a,device,dtype,FAULT_CONFIG,natural=True))
            add("late_publication",prefix,lambda a:native(reference,a,device,dtype,FAULT_CONFIG,late_publish=True))
            for mode,bits in itertools.product(("bellec","frenkel"),(None,1,8)):
                add("eligibility",f"{prefix}/{mode}/{bits}",lambda a:eligibility(reference,a,device,dtype,mode,bits))
        for device,route in itertools.product(DEVICES,NETWORK_ROUTES):
            add("excluded_network",f"{device}/{route}",lambda a:excluded_network(reference,a,device,route))
        for device,route in itertools.product(DEVICES,DIRECT_ROUTES):
            if route=="cpu_disabled" and device!="cpu":
                continue
            add("excluded_direct",f"{device}/{route}",lambda a:excluded_direct(reference,a,device,route))
    assert counts==GROUPS
    print("PASS",len(seen),"unique three-arm exact cases",counts)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.reference,a.out)
