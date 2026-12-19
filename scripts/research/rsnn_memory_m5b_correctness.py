"""M5b exactness and scoped native recurrence replay; not a training run."""
import argparse
from contextlib import nullcontext
import itertools
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import weakref

import torch

from scripts.research import rsnn_memory_m5b_core as core
from scripts.tests.test_rsnn_memory_m1 import freeze, layer_state
from scripts.tests.test_rsnn_rng_contract import global_state
from scripts.tests.test_rsnn_checkpoint import case
from utils import neuron_models as nm, snn
from utils.rsnn_rng import rng_scope

DEVICES = ("cpu", "cuda:0")
DTYPES = (torch.float32, torch.float64)
ATTRS = ("refractory_rec","clamp_rec","threshold_rec")
KINDS = ("nan","inf","-inf")
T = 7


def expected(T, faults):
    invalid = {(t,k) for t,k,_,_ in faults}
    raw = [not any((t,k) in invalid for k in range(3)) for t in range(T)]
    syn = [(t,3) not in invalid for t in range(T)]
    error = core.RAW_ERROR if not all(raw) else core.SYN_ERROR if not all(syn) else None
    return raw,syn,error


def caught(call):
    try:
        return call(),None
    except FloatingPointError as exc:
        return None,(type(exc).__name__,str(exc))


def check_error(error, expected_error):
    assert error == (None if expected_error is None else ("FloatingPointError",expected_error))


def evidence_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()


def equal_arms(results):
    assert tuple(results) == core.ARMS
    assert results['R'] == results['S'] == results['A']
    return dict(reference=results['R'],arm_hashes={k:evidence_hash(v) for k,v in results.items()})


class TorchProxy:
    def __init__(self, finite):
        self.finite = finite

    def __getattr__(self,name):
        return getattr(torch,name)

    def isfinite(self,x):
        return self.finite(x)


def value_tensor(device,dtype,layout,empty=False):
    if empty:
        return torch.empty((0,3),device=device,dtype=dtype)
    vals = [0.,-0.,torch.finfo(dtype).max,-torch.finfo(dtype).max,1.,-.25]
    x = torch.tensor(vals,device=device,dtype=dtype)
    return x.reshape(2,3) if layout=="contiguous" else x.reshape(3,2).t()


def local_bank(device,dtype,layout,T,faults,empty=None):
    rows = [[value_tensor(device,dtype,layout,empty==(t,k))
             for k in range(4)] for t in range(T)]
    for t,k,kind,index in faults:
        # Set the first or last logical element without flattening a strided tensor.
        x = rows[t][k]
        if index:
            x[-1,-1] = float(kind)
        else:
            x[0,0] = float(kind)
    return rows


def local_case(device,dtype,layout,T,faults,empty=None):
    bank = local_bank(device,dtype,layout,T,faults,empty)
    before = freeze(bank)
    want_raw,want_syn,want_error = expected(T,faults)
    results = {}
    for arm in core.ARMS:
        calls = []
        marks = []
        values = {}
        def finite(x):
            i = len(calls)
            t,k = divmod(i,4)
            assert t < T and x is bank[t][k]
            assert x.dtype == dtype and x.device == bank[0][0].device
            calls.append([t,k,x.numel(),list(x.stride())])
            return torch.isfinite(x)

        def observe(label,*args):
            marks.append(label)
            if label == "filled":
                raw,syn = args
                if arm == "S":
                    assert isinstance(raw,torch.Tensor) and isinstance(syn,torch.Tensor)
                    assert raw.shape == syn.shape == (T,) and raw.dtype == syn.dtype == torch.bool
                    assert raw.is_contiguous() and syn.is_contiguous()
                    assert raw.untyped_storage().data_ptr() != syn.untyped_storage().data_ptr()
                else:
                    assert isinstance(raw,list) and isinstance(syn,list)
                    assert len(raw) == len(syn) == T
                    assert all(v.shape == torch.Size([]) and v.dtype==torch.bool for v in raw+syn)
                values["raw"] = core.flags_list(raw)
                values["synaptic"] = core.flags_list(syn)

        fn = core.local_function(arm,"test",TorchProxy(finite))
        _,err = caught(lambda: fn(bank,T,observe))
        check_error(err,want_error)
        assert values == {"raw":want_raw,"synaptic":want_syn}
        assert len(calls) == 4*T
        want_marks = ["filled"]
        if all(want_raw):
            want_marks.append("raw_accepted")
            if all(want_syn):
                want_marks.append("synaptic_accepted")
        assert marks == want_marks
        assert freeze(bank) == before
        results[arm] = dict(flags=values,exception=err,calls=calls,decisions=marks)
    return equal_arms(results)


# Six deliberate covering configurations, rather than a full Cartesian product.
CONFIGS = (
    (False,-.5,False,2,None,7),
    (True,None,True,None,0.,7),
    (False,None,True,2,10.,7),
    (True,-.5,False,2,10.,7),
    (False,-.5,True,None,0.,7),
    (True,-.5,True,2,10.,1),
)
# All attributes exist after the successful first forward of this fixture.
FAULT_CONFIG = (True,-.5,True,2,10.,7)


def fixture(device,dtype,config):
    soft,lower,autapses,ref,noise,T = config
    init = torch.Generator(device=device).manual_seed(3071)
    with rng_scope(initialization=init):
        model = nm.recurrent_layer(nb_inputs=3,nb_neurons=3,batch_size=3,
            fwd_weight_scale=.5,rec_weight_scale=.25,alpha=0.,beta=.5,
            weight_variance=noise,eprop=True,linear_decay=False,
            device=torch.device(device),dtype=dtype,ref_per=ref,gamma=3.,
            spike_threshold=.75,soft_reset=soft,allow_autapses=autapses)
    x = ((torch.arange(2*T*3,device=device).reshape(2,T,3)%9)-4).to(dtype)/4
    w = x.new_tensor([[.25,-.125,.5],[.25,.125,-.25],[-.5,.125,.25]])
    return model,x,w,lower,freeze(init.get_state())


def attr_state(model):
    return freeze([getattr(model,k,None) for k in ATTRS])


def native_arm(codes,arm,device,dtype,config,faults):
    model,x,w,lower,init_state = fixture(device,dtype,config)
    T = config[-1]
    g = torch.Generator(device="cpu").manual_seed(1317)
    before = freeze(global_state(device))
    start_noise = freeze(g.get_state())
    actual_step = nm._step_manual_recurrent
    actual_write = nm._record_direct_hidden_step
    normal = torch.normal
    draws = []
    transitions = []
    completed = []
    state = {}

    def observe_noise(*a,**kw):
        assert kw.get("generator") is g
        result = normal(*a,**kw)
        draws.append(freeze(result))
        return result

    def step(*a,**kw):
        i = len(state["steps"])
        result = actual_step(*a,**kw)
        assert len(result)==7
        # The exact inputs to the four finite calls must be the same objects
        # as the native manual step returned. Do not retain tensors.
        state["refs"] = [weakref.ref(result[k]) for k in (4,5,0,2)]
        state["steps"].append(i)
        state["events"].append(["step",i])
        return result

    def finite(value):
        i = len(state["calls"])
        t,k = divmod(i,4)
        assert t == len(state["steps"])-1 and value is state["refs"][k]()
        assert value.numel() == state["batch"]*3 and value.dtype==dtype
        state["calls"].append([t,k,value.numel(),list(value.stride())])
        state["events"].append(["finite",t,k])
        for ft,fk,kind,index in state["faults"]:
            if (t,k)==(ft,fk):
                # Fault injection at predicate boundary only. Carry, RNG,
                # history recording and counters use the unmodified value.
                value = value.clone()
                if index:
                    value[-1,-1] = float(kind)
                else:
                    value[0,0] = float(kind)
        return torch.isfinite(value)

    def write(history,t,value):
        actual_write(history,t,value)
        state["writes"].append(t)
        state["events"].append(["write",t])

    def observe(label,self,*args):
        assert self is model
        if label == "activation":
            active,direct = args
            assert direct and active == (arm!="R")
            return
        state["marks"].append(label)
        if label == "raw_entry":
            state["flags"] = [core.flags_list(v) for v in args]
        previous = state["previous"]
        attached = [getattr(model,k,None) is old for k,old in zip(ATTRS,previous)]
        if label in ("raw_entry","raw_accepted","checks_accepted"):
            assert all(attached)
            assert attr_state(model)==state["previous_values"]
        elif label.endswith("_published"):
            n = {"refractory_published":1,"clamp_published":2,"threshold_published":3}[label]
            # None-to-None is legitimate when the corresponding recording is disabled.
            for i,k in enumerate(ATTRS):
                if i>=n:
                    assert attached[i]
                elif getattr(model,k,None) is not None:
                    assert not attached[i]
            transitions.append([label,attached])
        else:
            raise AssertionError(label)

    with torch.no_grad(),rng_scope(noise=g),patch.object(torch,"normal",observe_noise):
        fn=core.native_function(codes[arm],allow_cpu=True,observe=observe,
            overrides=dict(torch=TorchProxy(finite),_step_manual_recurrent=step,
                           _record_direct_hidden_step=write))
        for index,src in enumerate((x,x[:1])):
            f = faults if index else ()
            want_raw,want_syn,want_error = expected(T,f)
            state.clear()
            state.update(batch=len(src),faults=f,calls=[],events=[],writes=[],steps=[],
                         marks=[],previous=[getattr(model,k,None) for k in ATTRS],
                         previous_values=attr_state(model))
            with nm._direct_hidden_history_scope(model,src,enabled=True):
                out,err = caught(lambda: fn(model,src,T,lower,w,False))
            assert nm._DIRECT_HIDDEN_HISTORY.get() is None
            check_error(err,want_error)
            assert state["flags"] == [want_raw,want_syn]
            assert len(state["calls"]) == 4*T
            assert state["steps"] == list(range(T))
            assert state["writes"] == [t for t in range(T) for _ in range(2)]
            events = []
            for t in range(T):
                events += [["step",t],["finite",t,0],["finite",t,1],["finite",t,2],
                           ["write",t],["write",t],["finite",t,3]]
            assert state["events"] == events
            marks = ["raw_entry"]
            if all(want_raw):
                marks.append("raw_accepted")
                if all(want_syn):
                    marks += ["checks_accepted","refractory_published","clamp_published","threshold_published"]
            assert state["marks"] == marks
            if err:
                assert all(getattr(model,k,None) is v for k,v in zip(ATTRS,state["previous"]))
                assert attr_state(model) == state["previous_values"]
            else:
                assert len(out) == 2
                for v in out:
                    assert v.shape == (len(src),T,3) and v.is_contiguous() and v.storage_offset()==0
                    assert v.stride() == (T*3,3,1)
                    assert v.untyped_storage().nbytes() == v.numel()*v.element_size()
            completed.append(dict(output=freeze(out),error=err,records=layer_state([model]),
                                  flags=state["flags"],calls=state["calls"],events=events,
                                  marks=marks,noise=freeze(g.get_state())))
    assert freeze(global_state(device))==before
    assert len(draws)==(2*T if config[4] else 0)
    if not draws:
        assert freeze(g.get_state())==start_noise
    return dict(forwards=completed,publication=transitions,draws=draws,
                noise=freeze(g.get_state()),init=init_state)


def native_case(codes,device,dtype,config,faults):
    rows = {arm:native_arm(codes,arm,device,dtype,config,faults) for arm in core.ARMS}
    return equal_arms(rows)


NETWORK_ROUTES = ("public","weight_only","input_only","debug","diagnostics",
                  "extended","grad_enabled","bptt","linear","synapse")
DIRECT_ROUTES = ("cpu_disabled","strided","subclass","wrong_scope","unsupported_dtype")


def excluded_network(codes,arm,device,route):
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
    fn=core.native_function(codes[arm],allow_cpu=True,observe=observe)
    before=freeze(global_state(device))
    with patch.object(nm.recurrent_layer,"compute_activity",fn),torch.set_grad_enabled(grad),rng_scope(noise=g):
        out,recs=snn.run_snn(x,layers,p,**kwargs)
        deriv=torch.autograd.grad(recs[0].sum(),(x,layers[0].ff_weights)) if grad else ()
    assert seen == [[False,False]]
    assert nm._DIRECT_HIDDEN_HISTORY.get() is None
    assert freeze(global_state(device))==before
    return freeze([out,recs,layer_state(layers),deriv,kwargs,g.get_state()])


def excluded_direct(codes,arm,device,route):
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
    fn=core.native_function(codes[arm],allow_cpu=route!="cpu_disabled",observe=observe)
    g=torch.Generator(device="cpu").manual_seed(17)
    before=freeze(global_state(device))
    with torch.no_grad(),rng_scope(noise=g),nm._direct_hidden_history_scope(model,scoped,enabled=True):
        out=fn(model,x,7,lower,w,False)
    assert seen==[[False,route in ("cpu_disabled","unsupported_dtype")]]
    assert nm._DIRECT_HIDDEN_HISTORY.get() is None
    assert freeze(global_state(device))==before
    return freeze([out,layer_state([model]),g.get_state()])


def run(reference,out):
    codes = {arm:core.native_code(reference,arm,True) for arm in core.ARMS}
    seen=set()
    counts={}
    def add(f,group,identity,call):
        key=group+":"+identity
        assert key not in seen
        evidence=call()
        f.write(json.dumps(dict(id=key,group=group,arms=list(core.ARMS),
                               exact=True,evidence=evidence),allow_nan=False)+"\n")
        f.flush()
        seen.add(key)
        counts[group]=counts.get(group,0)+1

    with out.open("w",encoding="utf-8") as f:
        for device,dtype in itertools.product(DEVICES,DTYPES):
            prefix=f"{device}/{dtype}"
            for layout in ("contiguous","strided"):
                for bits in range(16):
                    faults=[(0,k,"nan",k%2) for k in range(4) if bits & (1<<k)]
                    add(f,"truth",f"{prefix}/{layout}/{bits}",
                        lambda: local_case(device,dtype,layout,1,faults))
            singles=[()] + [((t,k,kind,(t+k)%2),)
                            for t,k,kind in itertools.product((0,3,6),range(4),KINDS)]
            for j,faults in enumerate(singles):
                add(f,"single",f"{prefix}/{j}",lambda: local_case(device,dtype,"contiguous",T,faults))
            # Earlier synaptic vs later raw failure, reverse and same-step,
            # all three raw components, repeated invalid steps and both ends.
            duals=(
                ((0,3,"nan",0),(6,0,"inf",1)),
                ((0,1,"-inf",0),(6,3,"nan",1)),
                ((3,2,"nan",0),(3,3,"inf",1)),
                ((0,0,"nan",0),(0,1,"inf",1),(0,2,"-inf",0),(6,3,"nan",1)),
                ((0,0,"nan",0),(3,0,"inf",1),(6,0,"-inf",0)),
                ((0,3,"nan",0),(6,3,"inf",1)),
                ((3,0,"inf",0),(3,0,"-inf",1)),
                ((6,1,"nan",0),(6,2,"inf",1)),
            )
            for j,faults in enumerate(duals):
                add(f,"multi",f"{prefix}/{j}",lambda: local_case(device,dtype,"strided",T,faults))
            for k in range(4):
                add(f,"empty",f"{prefix}/{k}",lambda: local_case(device,dtype,"contiguous",1,(),(0,k)))
            for j,config in enumerate(CONFIGS):
                add(f,"native_clean",f"{prefix}/{j}",lambda: native_case(codes,device,dtype,config,()))
            nfaults=(
                ((0,0,"nan",0),), ((3,1,"inf",1),),
                ((6,2,"-inf",0),), ((3,3,"nan",1),),
                *duals[:4],
            )
            for j,faults in enumerate(nfaults):
                add(f,"native_fault",f"{prefix}/{j}",lambda: native_case(codes,device,dtype,FAULT_CONFIG,faults))
        for device,route in itertools.product(DEVICES,NETWORK_ROUTES):
            def compare():
                rows=[excluded_network(codes,a,device,route) for a in core.ARMS]
                return equal_arms(dict(zip(core.ARMS,rows)))
            add(f,"excluded_network",f"{device}/{route}",compare)
        for device,route in itertools.product(DEVICES,DIRECT_ROUTES):
            if route=="cpu_disabled" and device!="cpu":
                continue
            def compare():
                rows=[excluded_direct(codes,a,device,route) for a in core.ARMS]
                return equal_arms(dict(zip(core.ARMS,rows)))
            add(f,"excluded_direct",f"{device}/{route}",compare)
    assert counts==dict(truth=128,single=148,multi=32,empty=16,native_clean=24,
                        native_fault=32,excluded_network=20,excluded_direct=9)
    print("PASS exact three-arm case groups",json.dumps(counts,sort_keys=True),len(seen))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.reference,a.out)
