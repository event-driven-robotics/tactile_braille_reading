#!/usr/bin/env python3
"""P2a: isolated synthetic legacy observations; no production changes or real data.
Run from research/rsnn-performance. Each invocation writes a fresh JSON report.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback

L0 = "608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from utils.neuron_models import feedforward_layer, recurrent_layer, quantize_weight
from utils.snn import run_snn, expand_input_copies
from utils.train_snn import copy_layers, grads_batch, hidden_spike_regularizers

def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def rng():
    result = {"cpu": digest(torch.get_rng_state())}
    if torch.cuda.is_available() and DEVICE.type == "cuda":
        result["cuda"] = digest(torch.cuda.get_rng_state(DEVICE))
    return result

def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)

def tensor(x):
    return torch.tensor(x, dtype=DTYPE, device=DEVICE)

def values(t):
    return t.detach().cpu().tolist()

def layer(*, recurrent=False, **kw):
    args = dict(nb_inputs=1, nb_neurons=1, batch_size=1, fwd_weight_scale=1.,
                alpha=0., beta=.5, weight_variance=None, eprop=False,
                linear_decay=False, device=DEVICE, dtype=DTYPE, ref_per=None,
                gamma=15., spike_threshold=1., soft_reset=False)
    args.update(kw)
    return recurrent_layer(**args, rec_weight_scale=.02) if recurrent else feedforward_layer(**args)

def oracle(drive, *, beta=.5, alpha=0., threshold=1., soft=False, ref=0,
           linear=False, lower=None, thresholds=None):
    """Scalar real-arithmetic oracle; no calls to production code."""
    m=s=0.; cooldown=0
    voltage=[]; spikes=[]; syn=[]; mask=[]
    for t, a in enumerate(drive):
        s = alpha*s+a if alpha else a
        leak = math.copysign(max(abs(m)-beta,0.),m) if linear else beta*m
        u=leak+s
        v=max(u,lower) if lower is not None else u
        th=threshold if thresholds is None else thresholds[t]
        blocked=cooldown>0
        z=int(v>th and not blocked)
        m=v-z*th if soft else v*(1-z)
        cooldown=ref if z else max(cooldown-1,0)
        voltage.append(v); spikes.append(z); syn.append(s); mask.append(blocked)
    return dict(voltage=voltage, spikes=spikes, syn=syn, refractory=mask)

def observe_forward(name, drive, **options):
    ref=options.pop("ref",0)
    lower=options.pop("lower",None)
    expected=oracle(drive, ref=ref, lower=lower, **options)
    kw=dict(beta=options.get("beta",.5), alpha=options.get("alpha",0.),
            spike_threshold=options.get("threshold",1.), soft_reset=options.get("soft",False),
            linear_decay=options.get("linear",False), ref_per=ref or None)
    model=layer(**kw)
    z,v,s=model.compute_activity(tensor(drive).reshape(1,-1,1),len(drive),lower,return_syn=True)
    observed=dict(voltage=values(v.flatten()),spikes=values(z.flatten()),syn=values(s.flatten()),
                  refractory=values(model.refractory_rec.flatten()) if ref else [False]*len(drive))
    checks={k:all(math.isclose(float(a),float(b),rel_tol=0,abs_tol=TOL) for a,b in zip(expected[k],observed[k]))
              and len(expected[k])==len(observed[k]) for k in expected}
    return dict(id=name, expected=expected, observed=observed, checks=checks,
                status="match" if all(checks.values()) else "discrepancy")

def rng_cases():
    # Constructors are outside RNG observations. Same exact input and initial RNG per arm.
    drive=tensor([.5,.75,.75,0.]).reshape(1,-1,1)
    records=[]
    for noise in (None,0.,10.):
        model=layer(weight_variance=noise)
        torch.manual_seed(42)
        before=rng()
        z,v=model.compute_activity(drive,4)
        after=rng()
        records.append(dict(noise_percent=noise,internal_std=model.weight_variance,
                            before=before,after=after,changed=before!=after,
                            spikes=values(z.flatten()),voltage=values(v.flatten())))
    rec=layer(recurrent=True,weight_variance=10.)
    out=layer(weight_variance=10.)
    torch.manual_seed(42)
    before=rng()
    cloned=copy_layers([rec,out])
    return dict(id="A01_A02_A06",noise_arms=records,copy_rng_before=before,
                copy_rng_after=rng(),original_std=[rec.weight_variance,out.weight_variance],
                copied_std=[a.weight_variance for a in cloned])

def regularizer_case():
    z=tensor([[[1,1],[0,1],[0,1]],[[1,1],[1,0],[1,0]]]).requires_grad_()
    l1,l2=hidden_spike_regularizers(z)
    (l1+l2).backward()
    return dict(id="regularizers",expected=[2.,4.],observed=[l1.item(),l2.item()],
                expected_gradient=1.25,observed_gradient=values(z.grad),
                note="Each neuron mean count is 2; 1/(B*H)+2*2/(B*H)=1.25")

def build(args, mode, noise):
    b,h,i,c=args.batch,args.hidden,24,6
    eprop=mode!="bptt"
    common=dict(batch_size=b, fwd_weight_scale=1.,alpha=0.,
                beta=math.exp(-.001/.06) if eprop else .001/.06,
                weight_variance=noise, eprop=eprop,linear_decay=not eprop,
                device=DEVICE,dtype=DTYPE,ref_per=3,gamma=15.,
                spike_threshold=1.,soft_reset=False)
    layers=[recurrent_layer(nb_inputs=i,nb_neurons=h,rec_weight_scale=.02,**common),
            feedforward_layer(nb_inputs=h,nb_neurons=c,**common)]
    weights=[layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]
    for w in weights: w.requires_grad_(True)
    p=dict(eprop=eprop,eprop_mode=mode,nb_input_copies=1,data_steps=args.steps,
           lower_bound=-1.,quantize_weights=8,beta_mem=common["beta"],
           beta_mem_rec=common["beta"],dtype_torch=DTYPE,device=DEVICE,
           nb_hidden=h,delayed_output=None,gamma=15.,soft_reset=False,spike_threshold=1.)
    x=(torch.rand((b,args.steps,i),device=DEVICE,dtype=DTYPE)<.05).to(DTYPE)
    y=torch.arange(b,device=DEVICE)%c
    opt=torch.optim.Adamax(weights,lr=.07944159,betas=(.9,.995))
    return layers,weights,p,x,y,opt

def timed_arm(args, mode, noise):
    # Fresh identical starting weights/input for every arm; no altered production paths.
    torch.manual_seed(args.seed)
    layers,w,p,x,y,opt=build(args,mode,noise)
    initial=[digest(t) for t in w]
    input_hash=digest(x)
    rows=[]
    for j in range(args.warmup+args.repeats):
        opt.zero_grad()
        if DEVICE.type=="cuda":
            sync(); torch.cuda.reset_peak_memory_stats(DEVICE)
        sync(); t0=time.perf_counter()
        out,recs=run_snn(x,layers,p)
        sync(); t1=time.perf_counter()
        scores=out.sum(dim=1)
        if mode=="bptt":
            l1,l2=hidden_spike_regularizers(recs[1])
            loss=torch.nn.functional.cross_entropy(scores,y)+.0015*l1+.01*l2
            loss.backward()
        else:
            # Mirror L0 manual path (including duplicate softmax and quantization).
            yo=torch.softmax(recs[2],dim=2)
            loss=torch.nn.functional.cross_entropy(yo.sum(1),y)
            q=[quantize_weight(t,8) for t in w]
            mask=layers[0].refractory_rec
            grads_batch(x=expand_input_copies(x,1).permute(1,0,2),
                        yo=yo.permute(1,0,2),yt=torch.nn.functional.one_hot(y,6),
                        thr=1.,v=recs[0].permute(1,0,2),z=recs[1].permute(1,0,2),
                        w_in=q[0],w_rec=q[1],w_out=q[2],params=p,grad_targets=tuple(w),
                        refractory_mask=mask.permute(1,0,2) if mask is not None else None)
        sync(); t2=time.perf_counter()
        opt.step()
        sync(); t3=time.perf_counter()
        row=dict(iteration=j,warmup=j<args.warmup,forward_seconds=t1-t0,
                 gradient_and_loss_seconds=t2-t1,optimizer_seconds=t3-t2,total_seconds=t3-t0,
                 loss=loss.detach().item(),forward_graph=[r.requires_grad for r in recs],
                 gradient_graph=[g.grad.requires_grad if g.grad is not None else None for g in w],
                 gradient_finite=[bool(torch.isfinite(g.grad).all()) if g.grad is not None else False for g in w],
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(DEVICE) if DEVICE.type=="cuda" else None,
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE) if DEVICE.type=="cuda" else None)
        rows.append(row)
        del out,recs,scores,loss
        if mode!="bptt": del yo,q,mask
    measured=[r for r in rows if not r["warmup"]]
    return dict(id="timing",mode=mode,noise_percent=noise,input_sha256=input_hash,
                initial_weight_sha256=initial,final_weight_sha256=[digest(t) for t in w],
                rows=rows,median_total_seconds=statistics.median(r["total_seconds"] for r in measured),
                note="Evolving optimizer trajectory, synthetic repeated batch; not full training or kernel profile. None-noise arm is an existing low-level constructor option, not the CLI default; RNG streams may differ.")

def json_safe(obj):
    """Preserve nonfinite observations explicitly instead of dropping a report."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return {"nonfinite": str(obj)}
    if isinstance(obj, dict): return {k: json_safe(v) for k,v in obj.items()}
    if isinstance(obj, (tuple,list)): return [json_safe(v) for v in obj]
    return obj

def main():
    global DEVICE,DTYPE,TOL
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--dtype",choices=["float64","float32"],default="float64")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--hidden",type=int,default=12)
    p.add_argument("--steps",type=int,default=64)
    p.add_argument("--warmup",type=int,default=1)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--mode",choices=["bptt","bellec","frenkel","all"],default="all")
    p.add_argument("--skip-timing",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if min(a.threads,a.batch,a.hidden,a.steps,a.repeats)<1 or a.warmup<0:
        p.error("positive dimensions/repeats/threads; nonnegative warmup")
    # Reject any tracked or untracked changes in production sources. The harness
    # itself is allowed outside utils/ and the original scripts.
    if git("diff",L0,"--","utils","scripts",":(exclude)scripts/research/rsnn_legacy_probe.py","requirements.txt"):
        p.error("Production sources differ from pinned L0; use isolated worktree.")
    untracked=git("ls-files","--others","--exclude-standard","--","utils","scripts")
    if any(s!="scripts/research/rsnn_legacy_probe.py" for s in untracked.splitlines()):
        p.error("Untracked source files found under utils/scripts; isolate worktree.")
    DEVICE=torch.device(a.device)
    if DEVICE.type not in ("cpu","cuda") or (DEVICE.type=="cuda" and not torch.cuda.is_available()):
        p.error("Choose cpu or an available cuda device; no silent fallback.")
    DTYPE=getattr(torch,a.dtype); TOL=1e-12 if DTYPE==torch.float64 else 1e-6
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(DTYPE)
    torch.manual_seed(a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    # Reserve path before expensive execution, never overwrite existing evidence.
    with a.output.open("x",encoding="utf-8") as f:
        f.write('{"status":"RUNNING"}\n')
    report=dict(schema_version=1,status="RUNNING",legacy_sha=L0,head=git("rev-parse","HEAD"),
                git_status=git("status","--porcelain"),harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),config={**vars(a),"output":str(a.output)},
                environment=dict(platform=platform.platform(),python=sys.version,torch=str(torch.__version__),
                    cuda_build=torch.version.cuda,device=str(DEVICE),threads=torch.get_num_threads(),
                    gpu=torch.cuda.get_device_name(DEVICE) if DEVICE.type=="cuda" else None,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                    tf32_cudnn=torch.backends.cudnn.allow_tf32,
                    cpu_count=os.cpu_count(),wsl="microsoft" in platform.release().lower()),
                cases=[],errors=[])
    jobs=[
        ("threshold_hard",lambda:observe_forward("threshold_hard",[.5,.75,.75,0.])),
        ("threshold_soft",lambda:observe_forward("threshold_soft",[.5,.75,.75,0.],soft=True)),
        ("synaptic",lambda:observe_forward("synaptic",[1.,0.,0.],alpha=.5,threshold=2.)),
        ("refractory",lambda:observe_forward("refractory",[1.25,.75,.75,0.],beta=1.,ref=2)),
        ("linear_positive",lambda:observe_forward("A04_positive",[.125,0.,0.,0.],beta=.25,linear=True)),
        ("linear_negative",lambda:observe_forward("A04_negative",[-.125,0.,0.,0.],beta=.25,linear=True)),
        ("clamp",lambda:observe_forward("clamp",[-1.,.75],lower=-.5)),
        ("rng",rng_cases),("regularizers",regularizer_case)]
    if not a.skip_timing:
        modes=["bptt","bellec","frenkel"] if a.mode=="all" else [a.mode]
        for mode in modes:
            for noise in (0.,None):
                jobs.append((f"timing_{mode}_{noise}",lambda m=mode,n=noise:timed_arm(a,m,n)))
    for index,(name,fn) in enumerate(jobs):
        print(name,flush=True)
        try: report["cases"].append(fn())
        except Exception:
            report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
        report["status"]=("ERROR" if report["errors"] else "COMPLETE") if index==len(jobs)-1 else "RUNNING"
        # Write partial evidence atomically after each case.
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+"\n",encoding="utf-8")
        tmp.replace(a.output)
    print(a.output,flush=True)
    return 1 if report["errors"] else 0

if __name__=="__main__":
    raise SystemExit(main())
