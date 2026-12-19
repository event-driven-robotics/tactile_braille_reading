"""Bounded exact research correctness; explicit case inventory and saved results."""
import argparse
import itertools as it
import json
from pathlib import Path
from unittest.mock import patch
import weakref
import numpy as np
import pytest
import torch
from scripts.research import rsnn_compact_spike_core as c
from scripts.tests.test_rsnn_memory_m1 import freeze,layer_state,exercise
from scripts.tests.test_rsnn_rng_contract import global_state
from scripts.tests.test_rsnn_streaming_s2 import CONFIGS,direct_fixture,scalar_hidden,THETA,OBS
from scripts.research.rsnn_memory_m5b_correctness import TorchProxy
from scripts.tests.test_noisy_neuron_dynamics import layer
from utils import neuron_models as nm, train_snn as training, snn
from scripts.tests.test_rsnn_checkpoint import case as checkpoint_case
from utils.rsnn_rng import rng_scope

DEV=("cpu","cuda:0")
DT=c.DTYPES
NOISE=((None,True),(0.,True),(10.,False),(10.,True))
BAD=("negative_zero","negative","fraction","inf","nan")
FAULTS=("raw","raw_threshold","raw_reset","syn","both","late","shape","dtype","layout","device","negative_zero","negative","fraction","inf","nan","invalid_raw","invalid_syn","invalid_both","scan","publish_ref","publish_clamp","publish_threshold","materialize")
POSITIONAL=("raw","raw_threshold","raw_reset","syn","shape","dtype","layout","device")
def positions(f):
    return (0,1,2) if f in POSITIONAL else (1,)
MODES=("bellec","frenkel")
NATIVE_FAULTS=("activity","handoff","gradient","preupdate","postupdate")
ROUTES=("debug","extended","bptt_linear","bptt_exponential")
def digest(row):
    import hashlib
    return hashlib.sha256(json.dumps(row,sort_keys=True,allow_nan=False).encode()).hexdigest()

def inventory():
    return ([("primitive",d,str(t)) for d,t in it.product(DEV,DT)]
        +[("scan",d,n,pos,code) for d,n,pos,code in it.product(DEV,(c.CAP-1,c.CAP,c.CAP+1),(0,1,2),(2,255))]
        +[("clean",str(t),k,j) for t,k,j in it.product(DT,range(4),range(4))]
        +[("singleton",str(t),b,n,h) for t,(b,n,h) in it.product(DT,((1,1,1),(1,5,2),(2,1,2),(2,5,1)))]
        +[("oracle",str(t),k) for t,k in it.product(DT,range(4))]
        +[("fault",str(t),f,pos) for t,f in it.product(DT,FAULTS) for pos in positions(f)]
        +[("native",str(t),m,k) for t,m,k in it.product(DT,MODES,(0,1))]
        +[("native_fault",m,f) for m,f in it.product(MODES,NATIVE_FAULTS)]
        +[("excluded",d,r) for d,r in it.product(DEV,ROUTES)]
        +[("cpu",m) for m in MODES]
        +[("excluded_network",r) for r in ("public","weight_only","input_only","diagnostics")]
        +[("excluded_direct",r) for r in ("public","wrong_scope","strided","subclass","grad","linear","synapse","autocast","inference","forward_ad","function_mode","dispatch_mode")])

def dtype(s):
    return next(t for t in DT if str(t)==s)

def primitive(device,dt):
    # Raw bit oracle includes sign, subnormal, max finite, infinities and NaN payloads.
    bits=([0,0x3f800000,0x80000000,0xbf800000,0x3f000000,1,0x7f7fffff,
           0x7f800000,0xff800000,0x7fc00001,0x7f800001] if dt==torch.float32 else
          [0,0x3ff0000000000000,0x8000000000000000,0xbff0000000000000,0x3fe0000000000000,
           1,0x7fefffffffffffff,0x7ff0000000000000,0xfff0000000000000,0x7ff8000000000001,0x7ff0000000000001])
    width=32 if dt==torch.float32 else 64
    signed=[x if x<2**(width-1) else x-2**width for x in bits]
    raw=torch.tensor(signed,dtype=torch.int32 if width==32 else torch.int64,device=device)
    x=raw.view(dt).view(1,-1)
    expected=[0,1]+[2]*(len(bits)-2)
    before=freeze(raw)
    got=c.codes(x)
    assert got.tolist()==[expected] and got.dtype==torch.uint8 and freeze(raw)==before
    clean=got[:,:2].contiguous().view(1,1,2)
    c.validate(clean)
    out=c.widen(clean,dt)
    assert out.view(-1).view(raw.dtype).tolist()==signed[:2]
    assert out.stride()==(2,2,1) and out.storage_offset()==0
    return dict(bits=[hex(x) for x in bits],codes=expected,output=freeze(out))

def scan_case(device,n,pos,code):
    x=torch.zeros((1,1,n),dtype=torch.uint8,device=device)
    x.view(-1)[(0,n//2,n-1)[pos]]=code
    if pos==1: x.view(-1)[-1]=2
    calls=[]
    with pytest.raises(FloatingPointError,match=c.ERROR):
        c.validate(x,lambda s,n:calls.append([s,n]))
    expected=[[i,min(c.CAP,n-i)] for i in range(0,n,c.CAP)]
    assert calls==expected
    x.zero_(); calls.clear()
    c.validate(x,lambda s,n:calls.append([s,n]))
    assert calls==expected
    return dict(coverage=calls,invalid=code)

def native(ref,arm,dt,config,noise=(10.,True),shape=None,fault=None,oracle=False,position=1):
    device="cuda:0"
    model,x,w,lower=direct_fixture(device,dt,config,noise[0])
    if shape:
        B,T,H=shape
        with rng_scope(initialization=torch.Generator(device=device).manual_seed(7)):
            model=layer("rec",device,dt,0.,alpha=0.,beta=.5,eprop=True,
                        nb_neurons=H,soft_reset=True,ref_per=None)
        x=torch.arange(B*T*H,device=device,dtype=dt).reshape(shape)/4.-.5
        w=x.new_full((H,H),.25); lower=None
    x[0,0,0]=-0.
    T=x.shape[1]; H=x.shape[2]; fault_t=(0,T//2,T-1)[position]
    g=torch.Generator(device="cpu").manual_seed(1317)
    before=freeze(global_state(device)); draws=[]; state={}; completed=[]
    orig_normal=torch.normal
    def normal(*a,**kw):
        if state.get("fault")=="late" and state["draws"]==2:
            state["draws"]+=1
            raise RuntimeError("late draw")
        state["draws"]+=1
        assert kw.get("generator") is g
        v=orig_normal(*a,**kw)
        if oracle:
            v=v.new_tensor(THETA[(state["draws"]-1)%T])
        draws.append(freeze(v))
        return v
    def step_wrap(fn):
        def step(*a,**kw):
            t=len(state["steps"])
            if t:
                assert a[3] is state["carry"][0]() and a[4] is state["carry"][1]()
            v=list(fn(*a,**kw))
            f=state["fault"]
            if f and t==(T-1 if f in BAD or f.startswith("invalid_") else fault_t):
                if f in BAD or f.startswith("invalid_"):
                    kind=f if f in BAD else "fraction"
                    val={"negative_zero":-0.,"negative":-1.,"fraction":.5,"inf":float("inf"),"nan":float("nan")}[kind]
                    v[1]=v[1].clone(); v[1][0,0]=val
                elif f=="shape": v[1]=v[1][:,:1]
                elif f=="dtype": v[1]=v[1].to(torch.float64 if dt==torch.float32 else torch.float32)
                elif f=="layout": v[1]=v[1].t().contiguous().t()
                elif f=="device": v[1]=v[1].cpu()
            state["carry"]=[weakref.ref(v[k]) for k in (0,1)]
            state["obs"]=[weakref.ref(v[k]) for k in (3,1)]
            state["old_obs"].append(state["obs"])
            state["finite_refs"]=[weakref.ref(v[k]) for k in (4,5,0,2)]
            if not (f and (f in BAD or f.startswith("invalid_") or f in ("shape","dtype","layout","device")) and t==(T-1 if f in BAD or f.startswith("invalid_") else fault_t)):
                assert c.codes(v[1]).max().item()<=1
            state["steps"].append(freeze(v))
            state["counters"].append(freeze(getattr(model,"ref_per_tensor",None)))
            state["events"].append(["step",t])
            if oracle:
                state["oracle_values"].append([v[k].detach().cpu().numpy().copy() for k in (4,3,5,2,1,6,0)])
            return tuple(v)
        return step
    def finite(v):
        t,k=divmod(len(state["finite"]),4)
        assert v is state["finite_refs"][k]() and v.numel()==state["B"]*H
        state["finite"].append([t,k,v.numel()]); state["events"].append(["finite",t,k])
        f=state["fault"]
        if t==(T-1 if f and f.startswith("invalid_") else fault_t) and ((k==0 and f in ("raw","both","invalid_raw","invalid_both"))
                        or (k==1 and f=="raw_threshold") or (k==2 and f=="raw_reset")
                        or (k==3 and f in ("syn","both","invalid_syn","invalid_both"))):
            v=v.clone(); v[-1,-1]=float("nan")
        flag=torch.isfinite(v)
        state["component_flags"].append(bool(flag.all()))
        return flag
    def fp(dst,t,v):
        k=0 if len(state["fp"])%(2 if arm=="R" else 1)==0 else 1
        assert v is state["obs"][k]()
        nm._record_direct_hidden_step(dst,t,v)
        state["fp"].append(t); state["events"].append(["write",t])
        if k in state["targets"]: assert dst is state["targets"][k]()
        assert dst.untyped_storage().data_ptr()!=v.untyped_storage().data_ptr()
        state["targets"][k]=weakref.ref(dst)
    def byte(dst,t,v,dt0):
        assert v is state["obs"][1]() and dt0==dt and t==len(state["byte"])
        assert dst.dtype==torch.uint8 and dst.is_contiguous() and dst.storage_offset()==0
        assert dst.untyped_storage().nbytes()==dst.numel()
        c.write(dst,t,v,dt0)
        if t: assert dst is state["compact"]()
        state["byte"].append(t); state["events"].append(["write",t]); state["compact"]=weakref.ref(dst)
        if t>=2: assert all(r() is None for r in state["old_obs"][t-2])
    def scan(v):
        if state["fault"]=="scan": v.view(-1)[-1]=255
        c.validate(v,lambda start,n:state["regions"].append([start,n]))
    def widen(v,d):
        assert v is state["compact"]()
        if state["fault"]=="materialize": raise RuntimeError("materialization fault")
        out=c.widen(v,d); state["materialized"]=weakref.ref(out)
        assert out.untyped_storage().data_ptr()!=v.untyped_storage().data_ptr()
        return out
    def observe(label,m,*args):
        assert m is model
        if label=="activation": assert args==(arm=="C",True)
        else:
            state["marks"].append(label)
            if label in ("loop_entry","loop_complete","raw_entry","raw_accepted","checks_accepted","scan_entry","scan_accepted"):
                assert all(getattr(m,k,None) is old for k,old in zip(c.ATTRS,state["prior"])) and freeze(state["prior"])==state["prior_values"]
            if label in ("refractory_published","clamp_published","threshold_published"):
                n=("refractory_published","clamp_published","threshold_published").index(label)+1
                assert all(getattr(m,k,None) is old for k,old in zip(c.ATTRS[n:],state["prior"][n:]))
                assert all(getattr(m,k,None) is not old for k,old in zip(c.ATTRS[:n],state["prior"][:n]) if old is not None)
            if label=="compact_released": assert state["compact"]() is None
    class Proxy(TorchProxy):
        def stack(self,values,*a,**kw):
            f=state["fault"]; mark=state["marks"][-1:]
            if (f=="publish_ref" and mark==(["scan_accepted"] if arm=="C" else ["checks_accepted"])
                or f=="publish_clamp" and mark==["refractory_published"]
                or f=="publish_threshold" and mark==["clamp_published"]):
                raise RuntimeError(f)
            return torch.stack(values,*a,**kw)
    with torch.no_grad(),rng_scope(noise=g,noise_enabled=noise[1]),patch.object(torch,"normal",normal):
        fn=c.function(ref,arm,observe=observe,step_wrapper=step_wrap,fp_write=fp,
                      byte_write=byte,scan=scan,materialize=widen,torch_proxy=Proxy(finite))
        for index,src in enumerate((x,x if fault=="layout" else x[:1])):
            f=fault if index else None
            state.clear(); state.update(fault=f,B=len(src),steps=[],counters=[],finite=[],events=[],
                fp=[],byte=[],targets={},old_obs=[],marks=[],regions=[],draws=0,oracle_values=[],component_flags=[],
                prior=[getattr(model,k,None) for k in c.ATTRS])
            prior_values=freeze(state["prior"]); state["prior_values"]=prior_values
            try:
                with nm._direct_hidden_history_scope(model,src,enabled=True):
                    result=fn(model,src,T,lower,w,False)
                error=None
            except (FloatingPointError,RuntimeError) as exc:
                result=None; error=[type(exc).__name__,str(exc)]
            assert nm._DIRECT_HIDDEN_HISTORY.get() is None
            want=None
            if f in ("raw","raw_threshold","raw_reset","both","invalid_raw","invalid_both"): want=["FloatingPointError",c.RAW]
            elif f in ("syn","invalid_syn"): want=["FloatingPointError",c.SYN]
            elif f=="late": want=["RuntimeError","late draw"]
            elif f and f.startswith("publish_"): want=["RuntimeError",f]
            elif arm=="C" and f in (*BAD,"scan"): want=["FloatingPointError",c.ERROR]
            elif arm=="C" and f=="materialize": want=["RuntimeError","materialization fault"]
            elif f in ("shape","dtype","layout","device"):
                want=["RuntimeError",c.META if arm=="C" else "Unexpected direct hidden history observation layout, shape or dtype"]
            # Invalid numeric injections may naturally corrupt later recurrence.
            # Only use final-step injections for Inf/NaN to avoid that ambiguity.
            assert error==want,(arm,f,error,want)
            if f not in ("late","shape","dtype","layout","device"):
                assert len(state["finite"])==4*T
                expected=[]
                for t in range(T): expected += [["step",t],["finite",t,0],["finite",t,1],["finite",t,2],["write",t],["write",t],["finite",t,3]]
                assert state["events"]==expected
                assert len(state["component_flags"])==4*T
            expected_attempts=0 if shape or not noise[0] or not noise[1] else (3 if f=="late" else fault_t+1 if f in ("shape","dtype","layout","device") else T)
            assert state["draws"]==expected_attempts,(f,state["draws"],expected_attempts)
            attached=[getattr(model,k,None) is old for k,old in zip(c.ATTRS,state["prior"])]
            if error and not (f and (f.startswith("publish_") or f=="materialize")):
                assert all(attached) and freeze(state["prior"])==prior_values
            if f=="publish_ref": assert all(attached)
            if f=="publish_clamp": assert attached==[False,True,True]
            if f=="publish_threshold": assert attached==[False,False,True]
            if f=="materialize" and arm=="C": assert attached==[False,False,False]
            if result is not None:
                for v in result:
                    assert v.shape==(len(src),T,H) and v.dtype==dt and v.is_contiguous()
                    assert v.stride()==(T*H,H,1) and v.storage_offset()==0
                    assert v.untyped_storage().nbytes()==v.numel()*v.element_size()
                assert result[1] is state["targets"][0]()
                assert result[0] is (state["materialized"]() if arm=="C" else state["targets"][1]())
                assert all(r() is None for group in state["old_obs"] for r in group)
                assert state["fp"]==([t for t in range(T) for _ in range(2)] if arm=="R" else list(range(T)))
                if arm=="C":
                    assert state["byte"]==list(range(T)) and state["compact"]() is None
                if oracle:
                    expected,counters=scalar_hidden(src.cpu().numpy().astype(float),w.cpu().numpy().astype(float),THETA,config,3)
                    for k,name in enumerate(OBS):
                        np.testing.assert_array_equal(np.stack([v[k] for v in state["oracle_values"]],axis=1),expected[name])
            completed.append(dict(output=freeze(result),error=error,records=layer_state([model]),
                steps=state["steps"],counters=state["counters"],finite=state["finite"],events=state["events"],component_flags=state["component_flags"],draw_attempts=state["draws"],
                noise=freeze(g.get_state()),attached=attached,marks=state["marks"],
                fp=state["fp"],byte=state["byte"],regions=state["regions"]))
    assert freeze(global_state(device))==before
    return dict(forwards=completed,draws=draws,noise=freeze(g.get_state()),decisions=fn.decisions)

def compare_native(a,b,fault=None):
    assert a["draws"]==b["draws"] and a["noise"]==b["noise"]
    assert a["decisions"]==[(False,True)]*2 and b["decisions"]==[(True,True)]*2
    for i,(r,s) in enumerate(zip(a["forwards"],b["forwards"])):
        special=i==1 and fault in (*BAD,"scan","materialize")
        for k in ("steps","counters","finite","noise","events","component_flags","draw_attempts"):
            assert r[k]==s[k],(k,fault)
        if not special:
            for k in ("output","records","attached"): assert r[k]==s[k],(k,fault)
            if fault not in ("shape","dtype","layout","device") or i==0: assert r["error"]==s["error"]
        if s["error"] is None: assert len(s["regions"])==1

def replay(ref,arm,device,dt,mode,route,config,fault=None):
    hidden_ref=None
    forward_ref=None
    links=[]
    projection_links=[]
    grad_links=[]
    in_forward=False
    orig_einsum=torch.einsum
    def observe(label,model,*args):
        nonlocal hidden_ref
        if label=="returning":
            hidden_ref=weakref.ref(args[0])
    fn=c.function(ref,arm,observe=observe)
    original_forward,original_grad=training.run_snn,training.grads_batch
    def einsum(equation,*a,**kw):
        if in_forward and equation=="abc,cd->abd" and len(a)==1 and isinstance(a[0],tuple):
            assert hidden_ref is not None and a[0][0] is hidden_ref()
            projection_links.append(True)
        return orig_einsum(equation,*a,**kw)
    def forward(*a,**kw):
        nonlocal forward_ref,in_forward
        in_forward=True
        try:
            out,recs=original_forward(*a,**kw)
        finally:
            in_forward=False
        assert hidden_ref is not None and recs[1] is hidden_ref()
        forward_ref=weakref.ref(recs[1])
        links.append(True)
        return out,recs
    def grad(**kw):
        src=forward_ref()
        assert src is not None
        v=kw["hidden_spike_history"]
        assert v.untyped_storage().data_ptr()==src.untyped_storage().data_ptr()
        assert v.shape==src.permute(1,0,2).shape and v.stride()==src.permute(1,0,2).stride()
        del src,v
        grad_links.append(True)
        return original_grad(**kw)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(nm.recurrent_layer,"compute_activity",fn)
        mp.setattr(training,"run_snn",forward)
        mp.setattr(training,"grads_batch",grad)
        mp.setattr(torch,"einsum",einsum)
        row=exercise(device,dt,mode,route,config,False,mp,fault,early_release=mode in MODES and route=="ordinary")
    assert len(links)==len(projection_links)==(2 if fault else 4)
    if mode in MODES:
        assert len(grad_links)==(1 if fault in ("activity","handoff") else 2 if fault else 4)
    else:
        assert not grad_links
    positive=device.startswith("cuda") and mode in MODES and route=="ordinary"
    assert any(v[0] for v in fn.decisions)==(arm=="C" and positive)
    if positive:
        assert sum(v[1] for v in fn.decisions)==(2 if fault else 4)
        assert all(v[0]==(arm=="C" and v[1]) for v in fn.decisions)
    else: assert not any(v[0] for v in fn.decisions)
    return dict(science=row,decisions=fn.decisions,forward_identity_links=links,projection_identity_links=projection_links,gradient_storage_links=grad_links)

def excluded_direct(ref,arm,route):
    from contextlib import ExitStack
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import TorchDispatchMode
    class TF(TorchFunctionMode):
        def __torch_function__(self,func,types,args=(),kwargs=None): return func(*args,**(kwargs or {}))
    class TD(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None): return func(*args,**(kwargs or {}))
    class Sub(torch.Tensor): pass
    model,x,w,lower=direct_fixture("cuda:0",torch.float32,CONFIGS[0],0.)
    if route=="strided": x=x.transpose(0,1).contiguous().transpose(0,1)
    if route=="subclass": x=x.as_subclass(Sub)
    if route=="linear": model.linear_decay=True
    if route=="synapse": model.use_synapse=True; model.alpha=.5
    g=torch.Generator(device="cpu").manual_seed(19)
    fn=c.function(ref,arm)
    with ExitStack() as st:
        st.enter_context(torch.set_grad_enabled(route=="grad"))
        st.enter_context(rng_scope(noise=g))
        if route=="inference": st.enter_context(torch.inference_mode())
        if route=="autocast": st.enter_context(torch.autocast("cuda"))
        if route=="forward_ad": st.enter_context(torch.autograd.forward_ad.dual_level())
        if route=="function_mode": st.enter_context(TF())
        if route=="dispatch_mode": st.enter_context(TD())
        st.enter_context(nm._direct_hidden_history_scope(model,x.clone() if route=="wrong_scope" else x,enabled=route!="public"))
        try:
            out=fn(model,x,5,lower,w,False); error=None
        except (RuntimeError,ValueError,TypeError) as exc:
            out=None; error=[type(exc).__name__,str(exc)]
    assert not any(v[0] for v in fn.decisions) and (len(fn.decisions)==1 or error is not None)
    def base(v):
        if isinstance(v,torch.Tensor) and type(v) is not torch.Tensor:
            return v.as_subclass(torch.Tensor)
        if isinstance(v,(tuple,list)): return [base(x) for x in v]
        return v
    return dict(science=freeze([base(out),error,[base(getattr(model,k,None)) for k in (*c.ATTRS,"ref_per_tensor")],g.get_state()]),decisions=fn.decisions)

def excluded_network(ref,arm,route):
    p,layers,x=checkpoint_case("bellec",torch.float32,8,"cuda:0")
    p.update(return_extended_recs=False,debug=False)
    g=torch.Generator(device="cpu").manual_seed(112)
    kw={}
    if route in ("weight_only","diagnostics"): kw["_eprop_weight_sink"]=[]
    if route in ("input_only","diagnostics"): kw["_eprop_input_sink"]=[]
    if route=="diagnostics": kw["forward_diagnostics"]={}
    fn=c.function(ref,arm)
    before=freeze(global_state("cuda:0"))
    with torch.no_grad(),rng_scope(noise=g),patch.object(nm.recurrent_layer,"compute_activity",fn):
        out,recs=snn.run_snn(x,layers,p,**kw)
    assert fn.decisions==[(False,False)] and nm._DIRECT_HIDDEN_HISTORY.get() is None
    assert freeze(global_state("cuda:0"))==before
    return dict(science=freeze([out,recs,layer_state(layers),kw,g.get_state()]),decisions=fn.decisions)

def case(ref,key):
    group,*v=key
    if group=="primitive": return primitive(v[0],dtype(v[1]))
    if group=="scan": return scan_case(*v)
    if group in ("clean","singleton","oracle","fault"):
        dt=dtype(v[0]); fault=v[1] if group=="fault" else None
        config=CONFIGS[v[1]] if group in ("clean","oracle") else CONFIGS[2]
        noise=NOISE[v[2]] if group=="clean" else (10.,True)
        shape=tuple(v[1:]) if group=="singleton" else None
        a,b=[native(ref,arm,dt,config,noise,shape,fault,group=="oracle",v[2] if group=="fault" else 1) for arm in c.ARMS]
        compare_native(a,b,fault)
        return dict(R=a,C=b)
    if group=="excluded_direct":
        a,b=[excluded_direct(ref,arm,*v) for arm in c.ARMS]
    elif group=="excluded_network":
        a,b=[excluded_network(ref,arm,*v) for arm in c.ARMS]
    else:
        if group=="native": d,t,m,r,k,f="cuda:0",dtype(v[0]),v[1],"ordinary",v[2],None
        elif group=="native_fault": d,t,m,r,k,f="cuda:0",torch.float32,v[0],"ordinary",1,v[1]
        elif group=="cpu": d,t,m,r,k,f="cpu",torch.float32,v[0],"ordinary",1,None
        else: d,t,m,r,k,f=v[0],torch.float32,(v[1] if v[1].startswith("bptt") else "bellec"),("ordinary" if v[1].startswith("bptt") else v[1]),1,None
        a,b=[replay(ref,arm,d,t,m,r,k,f) for arm in c.ARMS]
    assert a["science"]==b["science"]
    return dict(R=a,C=b)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True); a=p.parse_args()
    torch.manual_seed(7654321)
    keys=inventory()
    assert len({tuple(k) for k in keys})==len(keys)
    with a.out.open("x") as f:
        for key in keys:
            print("CASE",key,flush=True)
            result=case(a.reference,key)
            f.write(json.dumps(dict(key=key,result=result,sha256=digest(result)),allow_nan=False)+"\n")
            f.flush()
if __name__=="__main__": main()
