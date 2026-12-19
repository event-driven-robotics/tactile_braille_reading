"""M5c exact-first local contractions, scientific replay and existing independent oracles."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import torch

from scripts.research import rsnn_memory_m5c_core as core
from scripts.tests import test_rsnn_streaming_s1 as s1
from scripts.tests.test_corrected_eprop import finite_sum_oracle
from scripts.tests.test_rsnn_memory_m1 import freeze, layer_state
from scripts.tests.test_rsnn_checkpoint import case
from scripts.tests.test_rsnn_rng_contract import global_state
from utils import neuron_models as nm, snn
from utils.rsnn_rng import rng_scope

DEVICES=("cpu","cuda:0")
DTYPES=(torch.float32,torch.float64)
SHAPES=((1,1,1,1),(2,3,5,4),(7,4,3,2),(128,12,24,6))
EQUATIONS=tuple(core.CONTRACTIONS)
FAULTS=("threshold","autapses","missing_gate","gamma_invalid","late_step","all_frozen","custom_params")
GROUPS=dict(contraction=192,replay=256,native=24,failure=60,nonfinite=8)
TENSOR_KEYS=("expanded_input_history","readout_probability_history","one_hot_targets",
    "hidden_pre_reset_membrane_history","hidden_spike_history","input_math_weights",
    "recurrent_math_weights","readout_math_weights","refractory_mask","clamp_gate","realized_threshold")

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def contraction(device,dtype,shape,layout,equation):
    B,H,I,C=shape
    dims=dict(b=B,r=H,i=I,j=H,o=C)
    lhs,rhs=equation.split("->")[0].split(",")
    def tensor(indices,salt):
        shape=tuple(dims[k] for k in indices)
        n=int(np.prod(shape))
        v=((torch.arange(n,device=device,dtype=torch.int64)*13+salt)%31-15).to(dtype).reshape(shape)/17
        v.reshape(-1)[0]=-0.
        if layout=="strided":
            backing=torch.empty((*shape,2),dtype=dtype,device=device)
            backing[...,0].copy_(v)
            backing[...,1].fill_(123.)
            v=backing[...,0]
        return v
    a,b=tensor(lhs,3),tensor(rhs,11)
    before=freeze([a,b])
    rng=freeze(global_state(device))
    with torch.no_grad():
        r=torch.einsum(equation,a,b)
        c=core.CONTRACTIONS[equation](a,b)
    # Preserve diagnostic operands and both hashes even on an exactness failure.
    scientific=lambda v:dict(dtype=str(v.dtype),device=str(v.device),shape=list(v.shape),
                             bytes=freeze(v.contiguous())["sha256"])
    row=dict(science={"R":scientific(r),"L":scientific(c)},
             observations=dict(operands=before,strides={"R":list(r.stride()),"L":list(c.stride())}))
    assert freeze([a,b])==before and freeze(global_state(device))==rng
    return row

def inputs(args):
    return freeze([args.get(k) for k in TENSOR_KEYS])

def run_call(reference,arm,args,targets,*,allow_cpu=True,late=False,oracle=None):
    before=inputs(args)
    masters=freeze(targets)
    device=str(args["expanded_input_history"].device)
    rng=freeze(global_state(device))
    old_grad=[w.grad for w in targets]
    old_grad_values=freeze(old_grad)
    observed=[]
    oracle_rows=[]
    oracle_pairs=[]
    old=[]
    versions=[]
    def before_step(state,t):
        assert t==len(observed)
        if late and t==3:
            raise RuntimeError("injected late eligibility step failure")
        # Correctness-only retained old references prove no mutation of old traces.
        old[:]=[(v,freeze(v)) for v in state.state_derivative_traces+state.filtered_eligibility_traces if v is not None]
    def observe(state,t):
        for v,saved in old:
            assert freeze(v)==saved
            assert all(v is not q for q in state.state_derivative_traces+state.filtered_eligibility_traces)
        active=fn.last["active"]
        version=[None if v is None else v._version for v in state.state_derivative_traces]
        assert all(v is None or v==(1 if active=="G" else 0) for v in version)
        versions.append(version)
        observed.append(freeze([vars(state),[w.grad for w in targets]]))
        if oracle is not None:
            oracle_rows.append(s1.snapshot(vars(state),targets))
        old.clear()
    fn=core.build(reference,arm,allow_cpu=allow_cpu,observe=observe,before_step=before_step)
    error=None
    try:
        assert fn(**args) is None
    except (ValueError,TypeError,KeyError,RuntimeError) as exc:
        error=[type(exc).__name__,str(exc)]
    assert inputs(args)==before and freeze(targets)==masters
    assert freeze(global_state(device))==rng
    grad_identity=[w.grad is g for w,g in zip(targets,old_grad)]
    if error is None:
        for w,g,same in zip(targets,old_grad,grad_identity):
            assert (w.grad is not None)==w.requires_grad
            if w.requires_grad and g is not None:
                assert same
    if oracle is not None:
        assert error is None and len(oracle_rows)==4
        E,F,R,psi,prefixes,final,config,mode=oracle
        dtype=args["expanded_input_history"].dtype
        tol=dict(rtol=3e-5,atol=3e-6) if dtype==torch.float32 else dict(rtol=1e-10,atol=1e-12)
        def close(v,w):
            actual=v.detach().cpu().numpy()
            np.testing.assert_allclose(actual,w,**tol)
            oracle_pairs.append(dict(shape=list(actual.shape),actual=actual.reshape(-1).tolist(),
                                     expected=np.asarray(w).reshape(-1).tolist()))
        factorized=config==(True,False,False)
        for t,(e,f,r,prev,old_psi,grads) in enumerate(oracle_rows):
            for j in range(2):
                close(e[j],E[j][t,:,0,:] if factorized else E[j][t])
                if mode=="bellec":
                    close(f[j],F[j][t])
                else:
                    assert f[j] is None
            close(r,R[t])
            if config[2]:
                close(old_psi,psi[t])
            else:
                assert old_psi is None
            s1.exact(prev,args["hidden_spike_history"][t])
            for j in range(3):
                close(grads[j],prefixes[j][t]+.125)
        for j in range(3):
            expected=final[j].copy()+.125
            if j==1 and not config[2]:
                np.fill_diagonal(expected,0.)
            close(targets[j].grad,expected)
    return dict(science=dict(error=error,steps=observed,gradients=freeze([w.grad for w in targets]),
                            initial_grads=old_grad_values,grad_identity=grad_identity,inputs=before,
                            masters=masters,rng=rng),
                observations=dict(**fn.last,trace_versions=versions,oracle_pass=oracle is not None,oracle_pairs=oracle_pairs))

def replay(reference,arm,device,dtype,mode,config,flags):
    args,targets,gate=s1.fixture(device,dtype,mode,config,flags,config==(True,False,False))
    oracle=None
    if all(flags):
        arrays=s1.arrays(args,gate)
        oracle=(*s1.explicit_trace_oracle(*arrays),finite_sum_oracle(*arrays),config,mode)
    row=run_call(reference,arm,args,targets,oracle=oracle)
    assert row["science"]["error"] is None
    assert row["observations"]["steps"]==(4 if any(flags) else 0)
    expected=arm if arm!="G" or config[1] else "R"
    assert row["observations"]["active"]==expected
    assert row["observations"]["scale_preparations"]==int(arm=="V" and any(flags[:2]))
    return row

def native(reference,arm,device,dtype,mode,bits):
    p,layers,x=case(mode,dtype,bits,device)
    p.update(return_extended_recs=False,allow_autapses=mode=="frenkel")
    layers[0].allow_autapses=p["allow_autapses"]
    layers[0].rec_weights.requires_grad_(bits!=8)
    p["train_rec_rec"]=bits!=8
    targets=(layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights)
    g=torch.Generator(device="cpu").manual_seed(112)
    rng=freeze(global_state(device))
    results=[]
    observations=[]
    with torch.no_grad(),rng_scope(noise=g):
        for src in (x,x[:1]):
            for w in targets:
                w.grad=None
            weights,expanded=[],[]
            prob,recs=snn.run_snn(src,layers,p,_eprop_weight_sink=weights,_eprop_input_sink=expanded)
            assert len(weights)==len(expanded)==1 and nm._DIRECT_HIDDEN_HISTORY.get() is None
            rec=layers[0]
            if bits is None:
                assert all(a is b for a,b in zip(weights[0],targets))
            args=dict(expanded_input_history=expanded[0].permute(1,0,2),
                readout_probability_history=prob.permute(1,0,2),
                one_hot_targets=torch.nn.functional.one_hot(torch.arange(len(src),device=src.device)%3,3),
                nominal_threshold=p["spike_threshold"],hidden_pre_reset_membrane_history=recs[0].permute(1,0,2),
                hidden_spike_history=recs[1].permute(1,0,2),input_math_weights=weights[0][0],
                recurrent_math_weights=weights[0][1],readout_math_weights=weights[0][2],params=p,
                grad_targets=None if bits is None else targets,refractory_mask=rec.refractory_rec.permute(1,0,2),
                clamp_gate=rec.clamp_rec.permute(1,0,2),realized_threshold=rec.threshold_rec)
            forward=freeze([prob,recs,layer_state(layers),weights,expanded])
            before_noise=freeze(g.get_state())
            row=run_call(reference,arm,args,targets)
            assert row["science"]["error"] is None and row["observations"]["steps"]==8
            assert row["observations"]["active"]==arm
            assert row["observations"]["scale_preparations"]==int(arm=="V")
            assert freeze([prob,recs,layer_state(layers),weights,expanded])==forward
            assert freeze(g.get_state())==before_noise
            assert all(bool(torch.isfinite(w.grad).all()) for w in targets if w.grad is not None)
            results.append(dict(forward=forward,eligibility=row["science"],noise=before_noise))
            observations.append(row["observations"])
    assert freeze(global_state(device))==rng
    return dict(science=results,observations=observations)

def failure(reference,arm,device,dtype,mode,kind):
    flags=(False,False,False) if kind=="all_frozen" else (True,True,False)
    args,targets,_=s1.fixture(device,dtype,mode,(False,True,False),flags)
    targets[0].grad=None
    p=args["params"]
    if kind=="threshold":
        args["nominal_threshold"]=0.
    if kind in ("autapses","all_frozen"):
        p["allow_autapses"]="invalid"
    if kind=="missing_gate":
        args["clamp_gate"]=None
    if kind=="gamma_invalid":
        p["gamma"]="invalid"
    if kind=="custom_params":
        args["params"]=type("CustomParams",(dict,),{})(p)
    row=run_call(reference,arm,args,targets,allow_cpu=kind!="cpu_disabled",late=kind=="late_step")
    e=row["science"]["error"]
    if kind in ("threshold","autapses","missing_gate") or (kind=="gamma_invalid" and mode=="frenkel"):
        assert e is not None and e[0]=="ValueError"
        assert not row["science"]["steps"]
    elif kind=="late_step":
        assert e==["RuntimeError","injected late eligibility step failure"] and len(row["science"]["steps"])==3
        assert torch.count_nonzero(targets[1].grad.diagonal())>0
    else:
        assert e is None
    if kind in ("threshold","missing_gate"):
        assert targets[0].grad is None and targets[2].grad is not None
    if kind=="all_frozen":
        assert all(w.grad is None for w in targets) and not row["science"]["steps"]
    if kind in ("custom_params","cpu_disabled") or (kind=="gamma_invalid" and arm=="V"):
        assert row["observations"]["active"]=="R"
    return row

def nonfinite(reference,arm,device,dtype,mode):
    args,targets,_=s1.fixture(device,dtype,mode,(False,True,False))
    x=args["expanded_input_history"]
    x[1,0,:]=x.new_tensor([float("inf"),-float("inf"),-0.])
    x[2,1,0]=float("nan")
    args["clamp_gate"][1,0,0]=False
    args["clamp_gate"][2,1,1]=False
    row=run_call(reference,arm,args,targets)
    assert row["science"]["error"] is None and row["observations"]["steps"]==4
    assert row["observations"]["active"]==arm
    counts=[int(torch.isfinite(w.grad).sum().item()) for w in targets]
    totals=[w.grad.numel() for w in targets]
    assert any(a<b for a,b in zip(counts,totals))
    row["science"]["finite_gradient_counts"]=counts
    row["science"]["gradient_element_counts"]=totals
    return row

def run(reference,out):
    counts={}
    seen=set()
    with out.open("x",encoding="utf-8") as f:
        def add(group,key,call,arms=core.ARMS):
            identity=group+":"+key
            assert identity not in seen
            try:
                if group=="contraction":
                    row=call("L")
                    science=row["science"]
                    obs=row["observations"]
                else:
                    rows={a:call(a) for a in arms}
                    science={a:v["science"] for a,v in rows.items()}
                    obs={a:v["observations"] for a,v in rows.items()}
                equal=all(science[a]==science["R"] for a in arms)
                record=dict(id=identity,group=group,arms=list(arms),exact=equal,
                         reference=science["R"],arm_hashes={a:digest(science[a]) for a in arms},observations=obs)
                if not equal:
                    record["mismatch"]=science
                f.write(json.dumps(record,allow_nan=False)+"\n")
                f.flush()
                assert equal,identity
            except BaseException:
                print("FAIL case",identity,flush=True)
                raise
            counts[group]=counts.get(group,0)+1
            seen.add(identity)
        # Entire isolated lowering gate completes before native replay.
        for device,dtype,sh,layout,eq in itertools.product(DEVICES,DTYPES,range(4),("contiguous","strided"),EQUATIONS):
            key=f"{device}/{str(dtype).split('.')[-1]}/{sh}/{layout}/{eq}"
            add("contraction",key,lambda a:contraction(device,dtype,SHAPES[sh],layout,eq),("R","L"))
        for device,dtype,mode in itertools.product(DEVICES,DTYPES,core.MODES):
            prefix=f"{device}/{str(dtype).split('.')[-1]}/{mode}"
            for j,mask in itertools.product(range(4),range(8)):
                flags=tuple(bool(mask&(1<<i)) for i in range(3))
                add("replay",f"{prefix}/{j}/{mask}",lambda a:replay(reference,a,device,dtype,mode,s1.CONFIGS[j],flags))
            for bits in (None,1,8):
                add("native",f"{prefix}/{bits}",lambda a:native(reference,a,device,dtype,mode,bits))
            for kind in FAULTS+(("cpu_disabled",) if device=="cpu" else ()):
                add("failure",f"{prefix}/{kind}",lambda a:failure(reference,a,device,dtype,mode,kind))
            add("nonfinite",prefix,lambda a:nonfinite(reference,a,device,dtype,mode))
    assert counts==GROUPS
    print("PASS exact M5c groups",counts,len(seen),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.reference,a.out)
