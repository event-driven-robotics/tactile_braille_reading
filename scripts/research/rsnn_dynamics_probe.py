#!/usr/bin/env python3
"""P2c diagnostic only: L0 membrane dynamics, independent tangents, A27."""
import argparse
import hashlib
import json
import math
import platform
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from rsnn_noise_probe import L0, ROOT, DT, git, sha, rng, sync, fixture, build, safe, reset_rng, update
from utils.neuron_models import feedforward_layer, recurrent_layer, quantize_weight


def array(t):
    return t.detach().cpu().numpy().copy()


def diff(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape:
        raise ValueError(f"shape mismatch {a.shape} != {b.shape}")
    d=np.abs(a.astype(float)-b.astype(float))
    denom=float(np.linalg.norm(a.astype(float).ravel()))
    return dict(exact=bool(np.array_equal(a,b)), max_abs=float(d.max()),
                relative_l2=float(np.linalg.norm(d.ravel()))/denom if denom else None,
                count_nonzero=int(np.count_nonzero(d)),
                count_gt_1e_12=int(np.count_nonzero(d>1e-12)),
                allclose=bool(np.allclose(a,b,rtol=1e-10,atol=1e-12)))


def oracle(x,w,c,saturating=False):
    """Scalar state transition and independent forward sensitivities to x and W."""
    B,T,H=x.shape
    P=x.size+(w.size if w is not None else 0)
    traces={k:np.zeros_like(x) for k in ("v","z","s","u","post","mask","counter")}
    gradient=np.zeros(P)
    for b in range(B):
        m=np.zeros(H); s=np.zeros(H); z=np.zeros(H); r=np.zeros(H,dtype=int)
        dm=np.zeros((H,P)); ds=dm.copy(); dz=dm.copy()
        for t in range(T):
            a=x[b,t].copy()
            da=np.zeros((H,P))
            for j in range(H):
                da[j,(b*T+t)*H+j]=1.
                if w is not None:
                    for k in range(H):
                        if k!=j:
                            a[j]+=w[j,k]*z[k]
                            da[j]+=w[j,k]*dz[k]
                            da[j,x.size+j*H+k]+=z[k]
            if c["alpha"]>0:
                s=c["alpha"]*s+a
                ds=c["alpha"]*ds+da
            else:
                s=a; ds=da
            if c["linear"]:
                if saturating:
                    leak=np.sign(m)*np.maximum(np.abs(m)-c["beta"],0.)
                    dl=(np.abs(m)>c["beta"]).astype(float)
                else:
                    leak=m-c["beta"]*np.sign(m)
                    dl=np.ones(H)
            else:
                leak=c["beta"]*m
                dl=np.full(H,c["beta"])
            u=leak+s
            du=dl[:,None]*dm+ds
            if c["lower"] is None:
                v=u.copy(); dv=du.copy()
            else:
                v=np.maximum(u,c["lower"])
                dv=(u>=c["lower"])[:,None]*du
            mask=r>0
            z=((v>c["theta"]) & ~mask).astype(float)
            dz=((~mask)/(1.+15.*np.abs(v-c["theta"]))**2)[:,None]*dv
            r=np.where(z>0,c["ref"] or 0,np.maximum(r-1,0))
            if c["soft"]:
                m=v-z*c["theta"]; dm=dv
            else:
                m=v*(1-z); dm=(1-z)[:,None]*dv
            for key,val in zip(("v","z","s","u","post","mask","counter"),(v,z,s,u,m,mask,r)):
                traces[key][b,t]=val
            # Fixed unequal coefficients; no finite differences of hard spikes.
            cv=(1+b+t+np.arange(H))/16.
            cz=(2+2*t+np.arange(H))/8.
            gradient+=(cv[:,None]*dv+cz[:,None]*dz).sum(axis=0)
    result={k:v.tolist() for k,v in traces.items()}
    result["drive_grad"]=gradient[:x.size].reshape(x.shape).tolist()
    if w is not None: result["rec_grad"]=gradient[x.size:].reshape(w.shape).tolist()
    return result


def tiny_specs():
    base=dict(alpha=0.,beta=.5,linear=False,lower=None,theta=1.,soft=False,ref=None)
    def case(name,seq,**kw):
        return name,np.asarray([seq,seq[::-1]],dtype=float),{**base,**kw}
    # Each row has two currents, including exact threshold and clamp boundaries.
    return [
        case("threshold",[[.5,-.5],[.75,.25],[.75,1.],[0.,0.]],ref=0),
        case("linear_dead_zone",[[.125,-.125],[0.,0.],[0.,0.],[0.,0.]],linear=True,beta=.25,theta=2.),
        case("linear_kinks",[[.25,-.25],[0.,0.],[.125,-.125],[0.,0.]],linear=True,beta=.25,theta=2.),
        case("refractory_1",[[1.25,1.],[.75,1.25],[.75,.75],[0.,.75]],beta=1.,ref=1),
        case("refractory_2",[[1.25,0.],[.75,1.25],[.75,.75],[0.,.75],[0.,0.]],beta=1.,ref=2),
        case("soft_refractory_3",[[1.5,1.25],[.75,.5],[.75,-.5],[0.,1.],[0.,0.]],beta=1.,ref=3,soft=True),
        case("synaptic_clamp", [[-1.,-.5],[0.,.75],[1.5,0.],[0.,0.]],alpha=.5,lower=-.5,ref=2),
        case("linear_synaptic_soft", [[1.25,-1.],[.125,.75],[0.,0.],[.5,1.25],[0.,0.]],alpha=.5,beta=.25,linear=True,lower=-.5,soft=True,ref=2),
    ]


def tiny(device):
    rows=[]
    for name,x,c in tiny_specs():
        for kind in ("ff","rec"):
            # Zero recurrence isolates leak/kink fixtures; other cases use asymmetric
            # off-diagonal weights and nonzero diagonal to check causality/exclusion.
            w=None if kind=="ff" else np.array([[3.,0. if name.startswith("linear_") and name!="linear_synaptic_soft" else .25],
                           [0. if name.startswith("linear_") and name!="linear_synaptic_soft" else -.125,3.]])
            legacy=oracle(x,w,c)
            candidate=oracle(x,w,c,True)
            for eprop in (False,True):
                kw=dict(nb_inputs=2,nb_neurons=2,batch_size=3,fwd_weight_scale=1.,
                        alpha=c["alpha"],beta=c["beta"],linear_decay=c["linear"],
                        lower_bound=c["lower"],device=device,dtype=DT,ref_per=c["ref"],
                        gamma=15.,spike_threshold=c["theta"],soft_reset=c["soft"],eprop=eprop)
                kw.pop("lower_bound")
                layer=(recurrent_layer(**kw,rec_weight_scale=.02) if w is not None else feedforward_layer(**kw))
                xx=torch.tensor(x,dtype=DT,device=device,requires_grad=not eprop)
                rw=torch.tensor(w,dtype=DT,device=device,requires_grad=not eprop) if w is not None else None
                opts=dict(lower_bound=c["lower"],return_syn=True)
                if rw is not None: opts["rec_weights"]=rw
                z,v,s=layer.compute_activity(xx,x.shape[1],**opts)
                mask=layer.refractory_rec
                observed=dict(v=array(v).tolist(),z=array(z).tolist(),s=array(s).tolist(),
                              mask=array(mask).tolist() if mask is not None else np.zeros_like(x).tolist())
                if c["ref"]:
                    observed["final_counter"]=array(layer.ref_per_tensor).tolist()
                if not eprop:
                    b,t,j=np.indices(x.shape)
                    cv=torch.tensor((1+b+t+j)/16.,device=device,dtype=DT)
                    cz=torch.tensor((2+2*t+j)/8.,device=device,dtype=DT)
                    (v*cv+z*cz).sum().backward()
                    observed["drive_grad"]=array(xx.grad).tolist()
                    if rw is not None: observed["rec_grad"]=array(rw.grad).tolist()
                with torch.no_grad():
                    z2,v2,s2=layer.compute_activity(xx,x.shape[1],**opts)
                comparable={k:observed[k] for k in ("v","z","s","mask")}
                if not eprop:
                    comparable["drive_grad"]=observed["drive_grad"]
                    if rw is not None: comparable["rec_grad"]=observed["rec_grad"]
                row=dict(name=name,kind=kind,eprop=eprop,config=c,drive=x.tolist(),
                         recurrent=None if w is None else w.tolist(),observed=observed,
                         legacy_oracle=legacy,saturating_oracle=candidate,
                         legacy_compare={k:diff(legacy[k],val) for k,val in comparable.items()},
                         candidate_compare={k:diff(candidate[k],val) for k,val in comparable.items()},
                         repeat_exact=all(torch.equal(a.detach(),b) for a,b in ((z,z2),(v,v2),(s,s2))))
                if c["ref"]:
                    expected=np.zeros((3,2)); expected[:2]=np.asarray(legacy["counter"])[:,-1]
                    row["final_counter_compare"]=diff(expected,observed["final_counter"])
                rows.append(row)
    return rows


def network(args,device,decay,fix):
    obj=build(args,device,"bptt",0.,fix)
    layers,w,p,x,y,opt=obj
    if decay=="exponential":
        for layer in layers:
            layer.linear_decay=False
            layer.beta=math.exp(-.001/.06)
        p["beta_mem"]=p["beta_mem_rec"]=layers[0].beta
    # Baseline uninstrumented one-update timing after warmup, on a fresh model.
    reset_rng(args.seed)
    update(obj,device,"bptt")
    timing,_,_,_=update(obj,device,"bptt")
    obj=build(args,device,"bptt",0.,fix)
    layers,w,p,x,y,opt=obj
    if decay=="exponential":
        for layer in layers:
            layer.linear_decay=False
            layer.beta=math.exp(-.001/.06)
        p["beta_mem"]=p["beta_mem_rec"]=layers[0].beta
    p["return_extended_recs"]=True
    capture={}
    original_clamp=torch.clamp_min
    def instrument(layer,name):
        original=layer.compute_activity
        def wrapped(input_activity,*a,**kw):
            captured=[]
            def clamp(value,*args,**kwargs):
                captured.append(value.detach())
                return original_clamp(value,*args,**kwargs)
            with patch.object(torch,"clamp_min",side_effect=clamp):
                result=original(input_activity,*a,**kw)
            capture[name]={"projection":array(input_activity),
                           "preclamp":array(torch.stack(captured,dim=1)),
                           "mask":array(layer.refractory_rec)}
            return result
        return wrapped
    reset_rng(args.seed)
    initial_effective=[array(quantize_weight(t,8)) for t in w]
    before=rng(device)
    with patch.object(layers[0],"compute_activity",side_effect=instrument(layers[0],"hidden")), \
         patch.object(layers[1],"compute_activity",side_effect=instrument(layers[1],"readout")):
        _,loss,out,recs=update(obj,device,"bptt")
    for name,v,z,s in (("hidden",recs[0],recs[1],recs[3]),("readout",recs[2],out,recs[4])):
        vals=capture[name]
        vals.update(v=array(v),z=array(z),s=array(s))
        vals["post"]=vals["v"]*(1-vals["z"])
    return dict(loss=float(loss.detach()),rng_before=before,rng_after=rng(device),
                timing_after_warmup=timing,capture=capture,initial_effective=initial_effective,
                gradients=[array(t.grad) for t in w],master=[array(t) for t in w],
                effective=[array(quantize_weight(t,8)) for t in w])


def first_event(mask):
    idx=np.argwhere(mask)
    if not len(idx): return None
    b,t,h=min(idx.tolist(),key=lambda i:(i[1],i[0],i[2]))
    return [b,t,h]


def compare_network(cpu,gpu):
    result={}
    for name in ("hidden","readout"):
        a,b=cpu["capture"][name],gpu["capture"][name]
        summary={}
        for k in a:
            d=diff(a[k],b[k])
            d["first_unequal"]=first_event(a[k]!=b[k])
            d["first_gt_1e_12"]=first_event(np.abs(a[k].astype(float)-b[k].astype(float))>1e-12)
            summary[k]=d
        events={"post_sign":first_event(np.sign(a["post"])!=np.sign(b["post"])),
                "clamp_gate":first_event((a["preclamp"]>=-1.)!=(b["preclamp"]>=-1.)),
                "threshold_gate":first_event((a["v"]>1.)!=(b["v"]>1.)),
                "first_meaningful_v":summary["v"]["first_gt_1e_12"]}
        neighborhoods={}
        for key,index in events.items():
            if index is None: continue
            i,t,j=index
            lo,hi=max(t-2,0),min(t+3,a["v"].shape[1])
            neighborhoods[key]=dict(index=index,timesteps=list(range(lo,hi)),
                cpu={k:v[i,lo:hi,j].tolist() for k,v in a.items()},
                cuda={k:v[i,lo:hi,j].tolist() for k,v in b.items()})
        result[name]=dict(summary=summary,events=events,neighborhoods=neighborhoods)
    result["loss_difference"]=gpu["loss"]-cpu["loss"]
    for k in ("gradients","master","effective","initial_effective"):
        result[k]=[diff(a,b) for a,b in zip(cpu[k],gpu[k])]
    return result


def serial(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,dict): return {k:serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [serial(v) for v in value]
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices",choices=("both","cpu"),default="both")
    p.add_argument("--workloads",nargs="+",choices=("w1","w2","w3"),default=["w1","w2","w3"])
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.threads<1: p.error("positive threads required")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           ":(exclude)scripts/research/rsnn_legacy_probe.py",
           ":(exclude)scripts/research/rsnn_noise_probe.py",
           ":(exclude)scripts/research/rsnn_noise_replay.py",
           ":(exclude)scripts/research/rsnn_dynamics_probe.py"):
        p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    if a.devices=="both" and not torch.cuda.is_available(): p.error("CUDA unavailable")
    devices=[torch.device("cpu")]+([torch.device("cuda:0")] if a.devices=="both" else [])
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(DT)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(schema_version=1,status="RUNNING",legacy=L0,head=git("rev-parse","HEAD"),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        imported_harness_sha256=hashlib.sha256((Path(__file__).parent/"rsnn_noise_probe.py").read_bytes()).hexdigest(),
        args={**vars(a),"output":str(a.output)},environment=dict(python=sys.version,torch=str(torch.__version__),
        numpy=np.__version__,platform=platform.platform(),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if a.devices=="both" else None,
        deterministic=torch.are_deterministic_algorithms_enabled(),tf32_matmul=torch.backends.cuda.matmul.allow_tf32),
        cases={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(serial(report)),allow_nan=False,separators=(",",":"))+"\n")
        tmp.replace(a.output)
    def case(name,fn):
        print(name,flush=True)
        try: report["cases"][name]=fn()
        except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
        save()
    for dev in devices: case("tiny_"+str(dev),lambda d=dev:tiny(d))
    sizes={"w1":(4,64),"w2":(16,256),"w3":(16,1024)}
    for workload in a.workloads:
        b,t=sizes[workload]
        cfg=SimpleNamespace(batch=b,steps=t,hidden=12,seed=a.seed)
        fix=fixture(cfg)
        for decay in ("linear","exponential"):
            def run():
                values={str(d):network(cfg,d,decay,fix) for d in devices}
                return dict(fixture=dict(input_sha256=sha(fix[0]),labels_sha256=sha(fix[1]),
                             initial_sha256=[sha(w) for w in fix[2]]),devices=values,
                             cross_device=compare_network(values["cpu"],values["cuda:0"]) if len(devices)==2 else None)
            case(workload+"_"+decay,run)
    report["status"]="ERROR" if report["errors"] else "COMPLETE"
    save()
    print(a.output,flush=True)
    return int(bool(report["errors"]))


if __name__=="__main__":
    raise SystemExit(main())
