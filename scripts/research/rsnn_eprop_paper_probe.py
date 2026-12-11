#!/usr/bin/env python3
"""P2d follow-up: paper finite sums, allocation shapes, recurrent clamp counterexample."""
import argparse
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rsnn_noise_probe import L0, DT, git, safe, make_layer, reset_rng
from utils.snn import run_snn
from utils.train_snn import grads_batch

def compare(a,b):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape:
        raise ValueError(f"{a.shape} != {b.shape}")
    return dict(exact=bool(np.array_equal(a,b)),max_abs=float(np.max(np.abs(a-b))),
                allclose=bool(np.allclose(a,b,rtol=1e-10,atol=1e-12)))

def array(t):
    return t.detach().cpu().numpy().copy()

def scalar_forward(x,w,kappa,soft,lower):
    T,B,I=x.shape; H=w[0].shape[0]; C=w[2].shape[0]
    u=np.zeros((T,B,H)); v=u.copy(); z=u.copy()
    y=np.zeros((T,B,C)); prob=y.copy()
    for b in range(B):
        m=[0.]*H; prev=[0.]*H; read=[0.]*C
        for t in range(T):
            for j in range(H):
                u[t,b,j]=.5*m[j]+sum(w[0][j,i]*x[t,b,i] for i in range(I))+sum(
                    w[1][j,k]*prev[k] for k in range(H) if k!=j)
                v[t,b,j]=max(u[t,b,j],lower) if lower is not None else u[t,b,j]
                z[t,b,j]=float(v[t,b,j]>1.)
                m[j]=v[t,b,j]-z[t,b,j] if soft else v[t,b,j]*(1-z[t,b,j])
            prev=z[t,b].tolist()
            for o in range(C):
                read[o]=kappa*read[o]+sum(w[2][o,j]*prev[j] for j in range(H))
            y[t,b]=read
            exp=[math.exp(a-max(read)) for a in read]
            prob[t,b]=[a/sum(exp) for a in exp]
    return dict(u=u,v=v,z=z,y=y,prob=prob)

def finite_sum(x,w,trace,kappa,soft,lower,mode,clamp):
    """Direct time sums/products, not recursive implementation."""
    v,z,u,prob=[trace[k] for k in ("v","z","u","prob")]
    T,B,H=v.shape; C=w[2].shape[0]
    prev=np.concatenate((np.zeros_like(z[:1]),z[:-1]),axis=0)
    err=prob-np.eye(C)[np.zeros(B,dtype=int)]
    L=err @ w[2]
    psi=.3*np.maximum(0.,1.-abs(v-1.))  # equal amplitudes for both modes
    c=(u>=lower).astype(float) if clamp and lower is not None else np.ones_like(v)
    a=np.ones_like(v) if soft else 1-prev
    g=[]; eps=[]
    for q in (x,prev):
        E=np.zeros((T,B,H,q.shape[-1]))
        for t in range(T):
            for s in range(t+1):
                gate=c[s].copy()
                for r in range(s+1,t+1):
                    gate=gate*(.5*c[r]*a[r])
                E[t]+=gate[:,:,None]*q[s,:,None,:]
        instantaneous=psi[:,:,:,None]*E
        weighted=np.zeros_like(E)
        for t in range(T):
            weighted[t]=sum(kappa**(t-s)*instantaneous[s] for s in range(t+1)) if mode=="bellec" else instantaneous[t]
        g.append((L[:,:,:,None]*weighted).sum(axis=(0,1)))
        eps.append(E)
    np.fill_diagonal(g[1],0.)
    g.append(sum(err[t].T @ sum(kappa**(t-s)*z[s] for s in range(t+1)) for t in range(T)))
    return dict(gradients=[a.tolist() for a in g],eps_in=eps[0].tolist(),eps_rec=eps[1].tolist())

def case(device,mode,soft,lower,kappa,seed):
    # Neuron 0 emits at t0. Its spike drives neuron 1 below lower at t1,
    # but not neuron 2. At t2 neuron 1 re-enters surrogate support at v=1.
    # All inputs binary; exact lower equality at neuron 1/t0.
    x=np.array([[[1.,0.]],[[0.,0.]],[[0.,1.]],[[0.,0.]]])
    w=[np.array([[1.25,0.],[-.5,1.25],[.5,.25]]),
       np.array([[3.,0.,0.],[-1.,3.,0.],[.5,0.,3.]]),
       np.array([[.75,-.5,.25],[-.25,.75,.5]])]
    oracle=scalar_forward(x,w,kappa,soft,lower)
    layers=[make_layer(device,"rec",None,b=1,n=3,i=2,beta=.5,soft=soft,eprop=True,theta=1.),
            make_layer(device,"ff",None,b=1,n=2,i=3,beta=kappa,eprop=True,theta=1.)]
    weights=[layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]
    for dst,src in zip(weights,w):
        dst.copy_(torch.tensor(src,dtype=DT,device=device))
    p=dict(eprop=True,eprop_mode=mode,nb_input_copies=1,data_steps=4,lower_bound=lower,
           quantize_weights=None,beta_mem=kappa,beta_mem_rec=.5,dtype_torch=DT,
           device=device,nb_hidden=3,delayed_output=None,gamma=.3,soft_reset=soft,spike_threshold=1.)
    xt=torch.tensor(x,dtype=DT,device=device)
    reset_rng(seed)
    out,recs=run_snn(xt.transpose(0,1),layers,p)
    measured=dict(v=array(recs[0].transpose(0,1)),z=array(recs[1].transpose(0,1)),
                  y=array(recs[2].transpose(0,1)),prob=array(out.transpose(0,1)))
    checks={k:compare(oracle[k],v) for k,v in measured.items()}
    if not all(d["allclose"] for d in checks.values()) or not checks["z"]["exact"]:
        raise RuntimeError(f"Independent forward mismatch: {checks}")
    trace={**measured,"u":oracle["u"]}
    old=finite_sum(x,w,trace,kappa,soft,lower,mode,False)
    corrected=finite_sum(x,w,trace,kappa,soft,lower,mode,True)
    allocations=[]
    orig=torch.zeros
    def track(*args,**kw):
        result=orig(*args,**kw)
        allocations.append(dict(shape=list(result.shape),dtype=str(result.dtype),
                                bytes=result.numel()*result.element_size()))
        return result
    with patch.object(torch,"zeros",side_effect=track):
        grads_batch(x=xt,yo=out.transpose(0,1),yt=torch.tensor([[1.,0.]],device=device,dtype=DT),
                    thr=1.,v=recs[0].transpose(0,1),z=recs[1].transpose(0,1),
                    w_in=weights[0],w_rec=weights[1],w_out=weights[2],params=p,
                    grad_targets=tuple(weights))
    observed=[array(a.grad).tolist() for a in weights]
    return dict(config=dict(mode=mode,soft=soft,lower=lower,kappa=kappa,gamma=.3),
                input=x.tolist(),weights=[a.tolist() for a in w],
                scalar_forward={k:v.tolist() for k,v in oracle.items()},
                measured={k:v.tolist() for k,v in measured.items()},forward_compare=checks,
                observed=observed,legacy_sum=old,clamp_sum=corrected,
                legacy_compare=[compare(a,b) for a,b in zip(old["gradients"],observed)],
                clamp_compare=[compare(a,b) for a,b in zip(corrected["gradients"],observed)],
                zeros_calls=allocations)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu"); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.threads<1: p.error("positive threads required")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           *[":(exclude)scripts/research/"+s for s in ("rsnn_legacy_probe.py","rsnn_noise_probe.py",
              "rsnn_noise_replay.py","rsnn_dynamics_probe.py","rsnn_eprop_probe.py","rsnn_eprop_paper_probe.py")]):
        p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    device=torch.device(a.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        p.error("Unavailable device; no fallback")
    torch.set_num_threads(a.threads); torch.set_default_dtype(DT)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                imported_harness_sha256=hashlib.sha256((Path(__file__).parent/"rsnn_noise_probe.py").read_bytes()).hexdigest(),
                args={**vars(a),"output":str(a.output)},python=sys.version,torch=str(torch.__version__),
                numpy=np.__version__,cases=[],errors=[],zero_kappa_control=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(a.output)
    with torch.no_grad():
        for soft in (True,False):
            for lower in (None,-.5):
                for kappa in (0.,.5):
                    pair=[]
                    for mode in ("bellec","frenkel"):
                        cfg=dict(mode=mode,soft=soft,lower=lower,kappa=kappa)
                        print(cfg,flush=True)
                        try:
                            r=case(device,mode,soft,lower,kappa,a.seed)
                            report["cases"].append(r); pair.append(r)
                        except Exception:
                            report["errors"].append(dict(config=cfg,traceback=traceback.format_exc()))
                        save()
                    if len(pair)==2:
                        report["zero_kappa_control"].append(dict(soft=soft,lower=lower,kappa=kappa,
                            gradients=[compare(x,y) for x,y in zip(pair[0]["observed"],pair[1]["observed"])]))
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
