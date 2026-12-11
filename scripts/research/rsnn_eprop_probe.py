#!/usr/bin/env python3
"""P2d independent local eligibility oracle and process-isolated graph diagnostics."""
import argparse
import gc
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rsnn_noise_probe import L0, DT, git, sha, rng, sync, fixture, build, safe, reset_rng, update, make_layer
from utils.snn import run_snn
from utils.train_snn import grads_batch

def arr(t):
    return t.detach().cpu().numpy().copy()

def differences(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    d=np.abs(a-b)
    return dict(exact=bool(np.array_equal(a,b)),max_abs=float(d.max()),
                allclose=bool(np.allclose(a,b,rtol=1e-10,atol=1e-12)))

def forward(x,w,theta,soft,lower,ref):
    # Independent scalar recurrence, time-major arrays. L0 nominal reset held fixed.
    T,B,I=x.shape
    H,C=w[0].shape[0],w[2].shape[0]
    u=np.zeros((T,B,H)); v=u.copy(); z=u.copy(); mask=np.zeros_like(u,dtype=bool)
    y=np.zeros((T,B,C)); prob=y.copy()
    for b in range(B):
        m=[0.]*H; prev=[0.]*H; count=[0]*H; read=[0.]*C
        for t in range(T):
            for j in range(H):
                u[t,b,j]=.5*m[j]+sum(w[0][j,i]*x[t,b,i] for i in range(I))+sum(
                    w[1][j,k]*prev[k] for k in range(H) if k!=j)
                v[t,b,j]=max(u[t,b,j],lower) if lower is not None else u[t,b,j]
                mask[t,b,j]=count[j]>0
                z[t,b,j]=float(v[t,b,j]>theta[t] and not mask[t,b,j])
                count[j]=ref if z[t,b,j] else max(count[j]-1,0)
                m[j]=v[t,b,j]-z[t,b,j] if soft else v[t,b,j]*(1-z[t,b,j])
            prev=z[t,b].tolist()
            for o in range(C):
                read[o]=.5*read[o]+sum(w[2][o,j]*prev[j] for j in range(H))
            y[t,b]=read
            exp=[math.exp(a-max(read)) for a in read]
            prob[t,b]=[a/sum(exp) for a in exp]
    return dict(u=u,v=v,z=z,mask=mask,y=y,prob=prob)

def eligibility(x,w,trace,labels,theta,soft,lower,mode,delayed,lr,clamp,relative):
    T,B,I=x.shape; H,C=w[0].shape[0],w[2].shape[0]
    G=[np.zeros_like(a) for a in w]
    eps_in=np.zeros((B,H,I)); eps_rec=np.zeros((B,H,H))
    bar_in=eps_in.copy(); bar_rec=eps_rec.copy(); bar_z=np.zeros((B,H))
    prev=np.zeros((B,H)); history=[]
    for t in range(T):
        psi=np.zeros((B,H)); gate=np.ones((B,H))
        for b in range(B):
            err=[trace["prob"][t,b,o]-float(labels[b]==o) for o in range(C)]
            for j in range(H):
                a=1. if soft else 1-prev[b,j]
                c=float(lower is None or trace["u"][t,b,j]>=lower) if clamp else 1.
                gate[b,j]=c
                th=theta[t] if relative else 1.
                support=max(0.,1.-abs((trace["v"][t,b,j]-th)/th))
                psi[b,j]=0. if trace["mask"][t,b,j] else support*(.3/th if mode=="bellec" else 15.)
                L=sum(err[o]*w[2][o,j] for o in range(C))
                for i in range(I):
                    eps_in[b,j,i]=c*(.5*a*eps_in[b,j,i]+x[t,b,i])
                    e=psi[b,j]*eps_in[b,j,i]
                    bar_in[b,j,i]=.5*bar_in[b,j,i]+e if mode=="bellec" else e
                    if t>=T-delayed:
                        G[0][j,i]+=lr[0]*L*bar_in[b,j,i]
                for k in range(H):
                    eps_rec[b,j,k]=c*(.5*a*eps_rec[b,j,k]+prev[b,k])
                    e=psi[b,j]*eps_rec[b,j,k]
                    bar_rec[b,j,k]=.5*bar_rec[b,j,k]+e if mode=="bellec" else e
                    if t>=T-delayed and k!=j:
                        G[1][j,k]+=lr[1]*L*bar_rec[b,j,k]
                bar_z[b,j]=.5*bar_z[b,j]+trace["z"][t,b,j]
                if t>=T-delayed:
                    for o in range(C):
                        G[2][o,j]+=lr[2]*err[o]*bar_z[b,j]
        history.append(dict(gate=gate.tolist(),psi=psi.tolist(),eps_in=eps_in.tolist(),
                            eps_rec=eps_rec.tolist(),filtered_in=bar_in.tolist(),
                            filtered_rec=bar_rec.tolist(),filtered_z=bar_z.tolist()))
        prev=trace["z"][t].copy()
    return dict(gradients=[a.tolist() for a in G],history=history)

def oracle_case(device,mode,soft,lower,noise,ref=0,delayed=5,frozen=False,boundary=False):
    x=np.array([[[1,0],[0,1]],[[0,1],[1,0]],[[1,1],[0,1]],
                [[0,0],[1,1]],[[0,1],[0,0]]],dtype=float)
    w=[np.array([[-1.,.75],[1.25,.5]]),
       np.array([[3.,.25],[-.125,3.]]),
       np.array([[.75,-.5],[-.25,.75],[.5,.25]])]
    if boundary: w[0][0,0]=-.5
    labels=np.array([0,2]); lr=(.75,1.25,.5)
    theta=[.875,1.125,.75,1.25,.875] if noise else [1.]*5
    independent=forward(x,w,theta,soft,lower,ref)
    layers=[make_layer(device,"rec",10. if noise else None,b=2,n=2,i=2,beta=.5,
                       soft=soft,eprop=True,ref=ref,theta=1.),
            make_layer(device,"ff",None,b=2,n=3,i=2,beta=.5,eprop=True,theta=1.)]
    weights=[layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]
    with torch.no_grad():
        for dst,src in zip(weights,w): dst.copy_(torch.tensor(src,device=device,dtype=DT))
    for j,dst in enumerate(weights): dst.requires_grad_(not(frozen and j==1))
    p=dict(eprop=True,eprop_mode=mode,nb_input_copies=1,data_steps=5,
           lower_bound=lower,quantize_weights=None,beta_mem=.5,beta_mem_rec=.5,
           dtype_torch=DT,device=device,nb_hidden=2,delayed_output=delayed,
           gamma=15.,soft_reset=soft,spike_threshold=1.,eprop_lr_layer=lr)
    xt=torch.tensor(x,device=device,dtype=DT)
    draws=[]
    orig=torch.normal
    def draw(*args,**kwargs):
        sampled=orig(*args,**kwargs)
        val=theta[len(draws)]
        draws.append(dict(original=float(sampled.item()),injected=val))
        return sampled.new_tensor(val)
    reset_rng(42)
    with torch.no_grad(),patch.object(torch,"normal",side_effect=draw):
        out,recs=run_snn(xt.transpose(0,1),layers,p)
    mask=layers[0].refractory_rec
    measured=dict(v=arr(recs[0].transpose(0,1)),z=arr(recs[1].transpose(0,1)),
                  y=arr(recs[2].transpose(0,1)),prob=arr(out.transpose(0,1)),
                  mask=arr(mask.transpose(0,1)) if mask is not None else np.zeros_like(independent["mask"]))
    check={k:differences(independent[k].astype(float),v.astype(float)) for k,v in measured.items()}
    trace={**measured,"u":independent["u"]}
    variants={name:eligibility(x,w,trace,labels,theta,soft,lower,mode,delayed,lr,c,n)
              for name,c,n in [("legacy",False,False),("clamp_only",True,False),
                               ("threshold_only",False,True),("combined",True,True)]}
    def call():
        with torch.no_grad():
            grads_batch(x=xt,yo=out.transpose(0,1),yt=torch.nn.functional.one_hot(
                        torch.tensor(labels,device=device),3),thr=1.,v=recs[0].transpose(0,1),
                        z=recs[1].transpose(0,1),w_in=weights[0],w_rec=weights[1],w_out=weights[2],
                        params=p,grad_targets=tuple(weights),
                        refractory_mask=mask.transpose(0,1) if mask is not None else None)
    call()
    observed=[arr(a.grad) for a in weights]
    call()
    accumulated=[arr(a.grad) for a in weights]
    return dict(config=dict(mode=mode,soft=soft,lower=lower,noise=noise,ref=ref,
                            delayed=delayed,frozen=frozen,boundary=boundary,lr=lr),
                theta=theta,draws=draws,draw_count_correct=len(draws)==(5 if noise else 0),
                input=x.tolist(),weights=[a.tolist() for a in w],labels=labels.tolist(),
                forward={k:v.tolist() for k,v in independent.items()},
                measured={k:v.tolist() for k,v in measured.items()},forward_compare=check,
                observed=[a.tolist() for a in observed],
                variants=variants,compare={name:[differences(g,a) for g,a in zip(v["gradients"],observed)]
                                           for name,v in variants.items()},
                accumulation_compare=[differences(2*a,b) for a,b in zip(observed,accumulated)],
                frozen_grad_assigned=bool(frozen and weights[1].grad is not None))

def oracles(device):
    rows=[]
    for mode in ("bellec","frenkel"):
        for soft in (False,True):
            for lower in (None,-.5):
                for noise in (False,True):
                    rows.append(oracle_case(device,mode,soft,lower,noise))
            rows.append(oracle_case(device,mode,soft,-.5,True,ref=2,delayed=2))
            rows.append(oracle_case(device,mode,soft,-.5,False,frozen=True,boundary=True))
    return rows

ARMS=("fresh_graph","fresh_clear","fresh_no_grad","reuse_graph","reuse_no_grad",
      "frozen_graph","frozen_no_grad")

def memory(device):
    result={}
    if device.type=="cuda":
        sync(device)
        result.update(allocated=torch.cuda.memory_allocated(device),
                      reserved=torch.cuda.memory_reserved(device),
                      peak_allocated=torch.cuda.max_memory_allocated(device),
                      peak_reserved=torch.cuda.max_memory_reserved(device))
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"): result["rss_bytes"]=int(line.split()[1])*1024
    return result

def state(obj,loss,out,recs):
    _,w,_,_,_,opt=obj
    return dict(loss=float(loss.detach()),output=sha(out),traces=[sha(t) for t in recs],
                trace_requires_grad=[t.requires_grad for t in recs],
                weights=[sha(t) for t in w],gradient_hashes=[sha(t.grad) for t in w],
                gradients=[arr(t.grad).tolist() for t in w],
                master=[arr(t).tolist() for t in w],
                gradient_requires_grad=[t.grad.requires_grad for t in w],
                gradient_fn=[type(t.grad.grad_fn).__name__ if t.grad.grad_fn is not None else None for t in w],
                finite=[bool(torch.isfinite(t.grad).all()) for t in w],
                optimizer=[{k:sha(v) if torch.is_tensor(v) else v for k,v in opt.state.get(t,{}).items()}
                           for t in w])

def memory_arm(args,device):
    fix=fixture(args)
    arm=args.arm; mode=args.mode
    fresh=arm.startswith("fresh"); frozen=arm.startswith("frozen"); no_grad=arm.endswith("no_grad")
    def new():
        obj=build(args,device,mode,0.,fix)
        if frozen:
            obj[1][1].requires_grad_(False)
            obj=(*obj[:-1],torch.optim.Adamax([w for w in obj[1] if w.requires_grad],
                                              lr=.07944159,betas=(.9,.995)))
        return obj
    obj=None; rows=[]
    reset_rng(args.seed)
    for i in range(args.updates):
        print(f"{device} {mode} {arm} {i+1}/{args.updates}",flush=True)
        if fresh or obj is None:
            obj=new()
            reset_rng(args.seed)
        gc.collect()
        if device.type=="cuda":
            torch.cuda.empty_cache(); sync(device); torch.cuda.reset_peak_memory_stats(device)
        before=memory(device)
        initial=rng(device)
        with torch.set_grad_enabled(not no_grad):
            timing,loss,out,recs=update(obj,device,mode)
        after_update=memory(device)
        snap=state(obj,loss,out,recs)
        final=rng(device)
        if arm=="fresh_clear":
            for w in obj[1]: w.grad=None
            del w
        del loss,out,recs
        if fresh: obj=None
        gc.collect()
        if device.type=="cuda": torch.cuda.empty_cache()
        rows.append(dict(index=i,before=before,after_update=after_update,
                         after_cleanup=memory(device),timing=timing,snapshot=snap,
                         rng_before=initial,rng_after=final))
    if obj is not None:
        for w in obj[1]: w.grad=None
        del w
        obj=None
    gc.collect()
    if device.type=="cuda": torch.cuda.empty_cache()
    return dict(mode=mode,arm=arm,fixture=dict(input=sha(fix[0]),labels=sha(fix[1]),
                weights=[sha(w) for w in fix[2]]),rows=rows,final_cleanup=memory(device))

def compare_arms(a,b):
    pairs=[]
    for x,y in zip(a["rows"],b["rows"]):
        s,t=x["snapshot"],y["snapshot"]
        keys=("loss","output","traces","weights","gradient_hashes","optimizer")
        pairs.append(dict(exact={k:s[k]==t[k] for k in keys},
                          gradients=[differences(g,h) for g,h in zip(s["gradients"],t["gradients"])],
                          master=[differences(g,h) for g,h in zip(s["master"],t["master"])],
                          rng_equal=x["rng_after"]==y["rng_after"]))
    return pairs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--phase",choices=("oracle","memory","all"),default="all")
    p.add_argument("--mode",choices=("all","bellec","frenkel"),default="all")
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--updates",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.batch,a.steps,a.hidden=4,64,12
    if a.updates<2 or a.threads<1: p.error("updates >=2 and threads >=1 required")
    if a.arm and a.mode=="all": p.error("child arm requires specific mode")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           *[":(exclude)scripts/research/"+s for s in (
               "rsnn_legacy_probe.py","rsnn_noise_probe.py","rsnn_noise_replay.py",
               "rsnn_dynamics_probe.py","rsnn_eprop_probe.py")]):
        p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    device=torch.device(a.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        p.error("Unavailable device; no fallback")
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(DT)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(schema_version=1,status="RUNNING",legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                imported_harness_sha256=hashlib.sha256((Path(__file__).parent/"rsnn_noise_probe.py").read_bytes()).hexdigest(),
                args={**vars(a),"output":str(a.output)},environment=dict(python=sys.version,
                    torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform(),
                    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                    deterministic=torch.are_deterministic_algorithms_enabled(),tf32_matmul=torch.backends.cuda.matmul.allow_tf32),
                cases={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,separators=(",",":"))+"\n")
        tmp.replace(a.output)
    def case(name,fn):
        print(name,flush=True)
        try: report["cases"][name]=fn()
        except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
        save()
    if a.arm:
        case("memory",lambda:memory_arm(a,device))
    else:
        if a.phase in ("oracle","all"): case("oracles",lambda:oracles(device))
        if a.phase in ("memory","all"):
            modes=("bellec","frenkel") if a.mode=="all" else (a.mode,)
            with tempfile.TemporaryDirectory(prefix="rsnn_p2d_",dir=a.output.parent) as tmp:
                for mode in modes:
                    for arm in ARMS:
                        def child():
                            path=Path(tmp)/f"{mode}_{arm}.json"
                            code=subprocess.run([sys.executable,str(Path(__file__).resolve()),
                                "--device",str(device),"--phase","memory","--mode",mode,"--arm",arm,
                                "--updates",str(a.updates),"--threads",str(a.threads),"--seed",str(a.seed),
                                "--output",str(path)],check=False).returncode
                            data=json.loads(path.read_text())
                            if code or data["status"]!="COMPLETE":
                                report["errors"].append(dict(case=mode+"_"+arm,child_status=data["status"],returncode=code))
                            return data
                        case(mode+"_"+arm,child)
                    for left,right in (("fresh_graph","fresh_clear"),("fresh_graph","fresh_no_grad"),
                                       ("reuse_graph","reuse_no_grad"),("frozen_graph","frozen_no_grad")):
                        def compare():
                            return compare_arms(report["cases"][mode+"_"+left]["cases"]["memory"],
                                                report["cases"][mode+"_"+right]["cases"]["memory"])
                        case(mode+"_compare_"+left+"_"+right,compare)
    report["status"]="ERROR" if report["errors"] else "COMPLETE"
    save()
    print(a.output,flush=True)
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
