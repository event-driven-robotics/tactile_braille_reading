#!/usr/bin/env python3
"""P2b isolated L0 noise/copy/RNG diagnostic; no production edits or real data."""
import argparse
import gc
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.neuron_models import feedforward_layer, recurrent_layer, quantize_weight
from utils.snn import run_snn, expand_input_copies
from utils.train_snn import copy_layers, grads_batch, hidden_spike_regularizers

L0 = "608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7"
DT = torch.float64

def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def rng(device):
    states = {"cpu": sha(torch.get_rng_state())}
    if device.type == "cuda":
        states["cuda"] = sha(torch.cuda.get_rng_state(device))
    return states

def reset_rng(seed):
    torch.manual_seed(seed)

def make_layer(device, kind, noise, *, b=2, n=2, i=2, beta=.5,
               soft=False, eprop=False, linear=False, ref=None, theta=1.5):
    kw = dict(nb_inputs=i, nb_neurons=n, batch_size=b, fwd_weight_scale=1.,
              alpha=0., beta=beta, weight_variance=noise, eprop=eprop,
              linear_decay=linear, device=device, dtype=DT, ref_per=ref,
              gamma=15., spike_threshold=theta, soft_reset=soft)
    return recurrent_layer(**kw, rec_weight_scale=.02) if kind=="rec" else feedforward_layer(**kw)

def observe_layer(model, drive, recurrent, injected=None):
    """Instrument the actual torch.normal calls only outside timed arms."""
    orig = torch.normal
    draws = []
    def record(*args, **kw):
        val = orig(*args, **kw)
        sampled = float(val.item())
        idx = len(draws)
        used = val if injected is None else val.new_tensor(injected[idx])
        draws.append(dict(mean=float(kw["mean"].item()), std=float(kw["std"].item()),
                          shape=list(val.shape), device=str(val.device),
                          sampled=sampled, used=float(used.item())))
        return used
    with patch.object(torch, "normal", side_effect=record):
        z,v = model.compute_activity(drive, drive.shape[1])
    return dict(draws=draws, spikes=z.detach().cpu().tolist(),
                voltage=v.detach().cpu().tolist())

def independent(drive, thresholds, *, beta=.5, soft=False, nominal=1.5,
                sampled_reset=True, recurrent=None):
    # Pure Python scalar recurrence, independent of production code.
    result_v, result_z = [], []
    for sample in drive.tolist():
        m = [0.]*len(sample[0])
        last = [0.]*len(m)
        vs,zs = [],[]
        for t, row in enumerate(sample):
            v = [beta*m[j]+a+(sum(recurrent[j][k]*last[k] for k in range(len(m)) if k!=j)
                 if recurrent is not None else 0.) for j,a in enumerate(row)]
            z = [float(a>thresholds[t]) for a in v]
            m = [a-s*(thresholds[t] if sampled_reset else nominal) if soft else a*(1-s)
                 for a,s in zip(v,z)]
            vs.append(v); zs.append(z); last=z
        result_v.append(vs); result_z.append(zs)
    return dict(voltage=result_v,spikes=result_z)

def compare_trace(obs, expected):
    return {k:dict(equal=obs[k]==expected[k],
                   max_abs=float((torch.tensor(obs[k],dtype=DT)-torch.tensor(expected[k],dtype=DT)).abs().max()))
            for k in expected}

def noise_oracles(device, seed):
    # Binary-exact injected thresholds and drives; same data for CPU/CUDA.
    drive=torch.tensor([[[1.375,1.375],[.375,.375],[1.75,1.75],[.125,.125]],
                        [[1.375,1.375],[.375,.375],[1.75,1.75],[.125,.125]]],dtype=DT)
    thresholds=[1.25,1.75,1.625,1.375]
    rw=[[3.,.25],[-.125,3.]]
    rows=[]
    for kind in ("ff","rec"):
        for soft in (False,True):
            for eprop in (False,True):
                for noise in (None,0.,10.):
                    m=make_layer(device,kind,noise,soft=soft,eprop=eprop)
                    if kind=="rec":
                        with torch.no_grad(): m.rec_weights.copy_(torch.tensor(rw,dtype=DT,device=device))
                    reset_rng(seed)
                    before=rng(device)
                    obs=observe_layer(m,drive.to(device),kind=="rec",thresholds if noise==10. else None)
                    after=rng(device)
                    next_shuffle=torch.randperm(16).tolist()
                    next_uniform=torch.rand(4,dtype=DT).tolist()
                    th=[d["used"] for d in obs["draws"]] or [1.5]*4
                    target=independent(drive,th,soft=soft,recurrent=rw if kind=="rec" else None)
                    legacy=independent(drive,th,soft=soft,sampled_reset=False,recurrent=rw if kind=="rec" else None)
                    rows.append(dict(kind=kind,soft=soft,eprop=eprop,noise_percent=noise,
                                     before=before,after=after,next_shuffle=next_shuffle,
                                     next_uniform=next_uniform,observed=obs,
                                     sampled_reset_expected=target,nominal_reset_expected=legacy,
                                     compare_sampled=compare_trace(obs,target),
                                     compare_nominal=compare_trace(obs,legacy)))
    return rows

def copy_oracles(device,seed):
    rows=[]
    for noise in (None,0.,10.):
        rec=make_layer(device,"rec",noise)
        ff=make_layer(device,"ff",noise)
        original=[rec,ff]
        reset_rng(seed); before=rng(device)
        start=time.perf_counter()
        clone=copy_layers(original)
        sync(device); elapsed=time.perf_counter()-start
        after=rng(device)
        drive=torch.full((2,4,2),1.375,dtype=DT,device=device)
        expected_draws=[1.25,1.75,1.25,1.75]
        traces=[]
        for kind,index in (("rec",0),("ff",1)):
            reset_rng(seed)
            a=observe_layer(original[index],drive,kind=="rec",expected_draws if noise==10. else None)
            reset_rng(seed)
            b=observe_layer(clone[index],drive,kind=="rec",expected_draws if noise==10. else None)
            traces.append(dict(kind=kind,original=a,copy=b))
        rows.append(dict(noise_percent=noise,before=before,after=after,
                         elapsed_seconds=elapsed,original_std=[m.weight_variance for m in original],
                         copied_std=[m.weight_variance for m in clone],
                         weight_hashes_equal=[sha(a)==sha(b) for a,b in zip(
                             [rec.ff_weights,rec.rec_weights,ff.ff_weights],
                             [clone[0].ff_weights,clone[0].rec_weights,clone[1].ff_weights])],
                         traces=traces))
    return rows

def fixture(args):
    g=torch.Generator(device="cpu").manual_seed(args.seed)
    b,t,h=args.batch,args.steps,args.hidden
    x=(torch.rand((b,t,24),generator=g,dtype=DT)<.05).to(DT)
    y=torch.arange(b)%6
    w=[torch.randn((h,24),generator=g,dtype=DT)/math.sqrt(24),
       torch.randn((h,h),generator=g,dtype=DT)*.02/math.sqrt(h),
       torch.randn((6,h),generator=g,dtype=DT)/math.sqrt(h)]
    return x,y,w

def build(args,device,mode,noise,fix):
    e=mode!="bptt"
    beta=math.exp(-.001/.06) if e else .001/.06
    layers=[make_layer(device,"rec",noise,b=args.batch,n=args.hidden,i=24,beta=beta,
                        eprop=e,linear=not e,ref=3,theta=1.),
            make_layer(device,"ff",noise,b=args.batch,n=6,i=args.hidden,beta=beta,
                        eprop=e,linear=not e,ref=3,theta=1.)]
    w=[layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]
    with torch.no_grad():
        for dst,src in zip(w,fix[2]): dst.copy_(src.to(device))
    for a in w: a.requires_grad_(True)
    p=dict(eprop=e,eprop_mode=mode,nb_input_copies=1,data_steps=args.steps,
           lower_bound=-1.,quantize_weights=8,beta_mem=beta,beta_mem_rec=beta,
           dtype_torch=DT,device=device,nb_hidden=args.hidden,delayed_output=None,
           gamma=15.,soft_reset=False,spike_threshold=1.)
    opt=torch.optim.Adamax(w,lr=.07944159,betas=(.9,.995))
    return layers,w,p,fix[0].to(device),fix[1].to(device),opt

def update(obj,device,mode):
    layers,w,p,x,y,opt=obj
    opt.zero_grad()
    sync(device); t0=time.perf_counter()
    out,recs=run_snn(x,layers,p)
    sync(device); t1=time.perf_counter()
    if mode=="bptt":
        l1,l2=hidden_spike_regularizers(recs[1])
        loss=torch.nn.functional.cross_entropy(out.sum(1),y)+.0015*l1+.01*l2
        loss.backward()
    else:
        yo=torch.softmax(recs[2],dim=2)
        loss=torch.nn.functional.cross_entropy(yo.sum(1),y)
        q=[quantize_weight(a,8) for a in w]
        mask=layers[0].refractory_rec
        grads_batch(x=expand_input_copies(x,1).permute(1,0,2),
                    yo=yo.permute(1,0,2),yt=torch.nn.functional.one_hot(y,6),
                    thr=1.,v=recs[0].permute(1,0,2),z=recs[1].permute(1,0,2),
                    w_in=q[0],w_rec=q[1],w_out=q[2],params=p,grad_targets=tuple(w),
                    refractory_mask=mask.permute(1,0,2) if mask is not None else None)
    sync(device); t2=time.perf_counter()
    opt.step()
    sync(device); t3=time.perf_counter()
    return dict(forward=t1-t0,gradient=t2-t1,optimizer=t3-t2,total=t3-t0),loss,out,recs

def snapshot(obj,loss,out,recs):
    _,w,_,_,_,opt=obj
    def snap(t):
        return dict(sha256=sha(t),values=t.detach().cpu().tolist(),finite=bool(torch.isfinite(t).all()))
    return dict(loss=float(loss.detach()),output=sha(out),traces=[sha(t) for t in recs],
                gradients=[snap(t.grad) for t in w],master=[snap(t) for t in w],
                effective=[snap(quantize_weight(t,8)) for t in w],
                optimizer=[{k:snap(v) if torch.is_tensor(v) else v for k,v in opt.state[t].items()} for t in w])

def trial(args,device,mode,noise,fix,seed,record=False):
    # Fresh weights AND Adamax state for every arm/trial. No prior updates.
    gc.collect()
    if device.type=="cuda":
        sync(device); torch.cuda.empty_cache()
    obj=build(args,device,mode,noise,fix)
    reset_rng(seed)
    sync(device)
    before=rng(device)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
        allocated_before=torch.cuda.memory_allocated(device)
    else: allocated_before=None
    timing,loss,out,recs=update(obj,device,mode)
    peak=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None
    result=dict(timing=timing,loss=float(loss.detach()),before=before,after=rng(device),
                peak_allocated_bytes=peak,allocated_before_bytes=allocated_before,
                gradient_finite=[bool(torch.isfinite(w.grad).all()) for w in obj[1]])
    if record: result["snapshot"]=snapshot(obj,loss,out,recs)
    return result

def timing_pairs(args,device,mode,fix):
    order=random.Random(args.seed)
    warm=[]
    for j in range(args.warmup):
        for noise in (0.,None):
            warm.append(dict(noise_percent=noise,**trial(args,device,mode,noise,fix,args.seed+j)))
    rows=[]
    # Balanced order; randomize which of each adjacent two pairs starts with 0.
    for j in range(args.repeats):
        if j%2==0: first_zero=bool(order.getrandbits(1))
        zero_first=first_zero if j%2==0 else not first_zero
        arms=[0.,None] if zero_first else [None,0.]
        pair={}
        for noise in arms:
            print(f"{mode} pair {j+1}/{args.repeats} noise={noise}",flush=True)
            pair[str(noise)]=trial(args,device,mode,noise,fix,args.seed+j,record=(j==0))
        a,b=pair["0.0"],pair["None"]
        rows.append(dict(pair=j,order=arms,zero=a,disabled=b,
                         total_difference=a["timing"]["total"]-b["timing"]["total"]))
    summaries={}
    for arm in ("zero","disabled"):
        summaries[arm]={k:dict(median=statistics.median(r[arm]["timing"][k] for r in rows),
                                minimum=min(r[arm]["timing"][k] for r in rows),
                                maximum=max(r[arm]["timing"][k] for r in rows))
                        for k in ("forward","gradient","optimizer","total")}
    return dict(mode=mode,warmups=warm,pairs=rows,summary=summaries,
                median_paired_total_difference=statistics.median(r["total_difference"] for r in rows),
                first_snapshot_exact=rows[0]["zero"]["snapshot"]==rows[0]["disabled"]["snapshot"])

def profile_once(args,device,mode,noise,fix,outdir):
    obj=build(args,device,mode,noise,fix)
    reset_rng(args.seed)
    update(obj,device,mode) # untimed warmup
    acts=[torch.profiler.ProfilerActivity.CPU]
    if device.type=="cuda": acts.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=acts,record_shapes=False,profile_memory=False) as prof:
        update(obj,device,mode)
    path=outdir/f"{mode}_{'zero' if noise==0. else 'disabled'}.json"
    prof.export_chrome_trace(str(path))
    events=[dict(name=e.key,count=e.count,cpu_total_us=e.cpu_time_total,
                 self_cpu_us=e.self_cpu_time_total,
                 device_total_us=getattr(e,"device_time_total",None))
            for e in prof.key_averages()]
    return dict(mode=mode,noise_percent=noise,trace=str(path),events=events)

def safe(o):
    if isinstance(o,float) and not math.isfinite(o): return {"nonfinite":str(o)}
    if isinstance(o,dict): return {k:safe(v) for k,v in o.items()}
    if isinstance(o,(tuple,list)): return [safe(v) for v in o]
    return o

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--steps",type=int,default=64)
    p.add_argument("--hidden",type=int,default=12)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--repeats",type=int,default=10)
    p.add_argument("--mode",choices=["all","bptt","bellec","frenkel"],default="all")
    p.add_argument("--oracle-only",action="store_true")
    p.add_argument("--profile",action="store_true",help="Separate operation profile at end, not included in timings")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if min(a.batch,a.steps,a.hidden,a.threads,a.repeats)<1 or a.warmup<0: p.error("invalid size")
    # Only the two dedicated research scripts may differ from L0 in production directories.
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           ":(exclude)scripts/research/rsnn_legacy_probe.py",
           ":(exclude)scripts/research/rsnn_noise_probe.py"):
        p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout and output outside the repository")
    device=torch.device(a.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        p.error("Unavailable device; no fallback")
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(DT)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(schema_version=1,status="RUNNING",legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                args={**vars(a),"output":str(a.output)},environment=dict(
                    python=sys.version,torch=str(torch.__version__),platform=platform.platform(),
                    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                    tf32_cudnn=torch.backends.cudnn.allow_tf32),cases={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),indent=2,allow_nan=False)+"\n")
        tmp.replace(a.output)
    def case(name,fn):
        print(name,flush=True)
        try: report["cases"][name]=fn()
        except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
        save()
    fix=fixture(a)
    report["fixture"]={"input_sha256":sha(fix[0]),"labels_sha256":sha(fix[1]),
                       "initial_sha256":[sha(w) for w in fix[2]]}
    case("noise_oracles",lambda:noise_oracles(device,a.seed))
    case("copy_oracles",lambda:copy_oracles(device,a.seed))
    if not a.oracle_only:
        modes=["bptt","bellec","frenkel"] if a.mode=="all" else [a.mode]
        for mode in modes: case(mode,lambda m=mode:timing_pairs(a,device,m,fix))
        if a.profile:
            outdir=a.output.with_suffix(".profiles")
            outdir.mkdir(exist_ok=False)
            for mode in modes:
                for noise in (0.,None):
                    case(f"profile_{mode}_{noise}",lambda m=mode,n=noise:profile_once(a,device,m,n,fix,outdir))
    report["status"]="ERROR" if report["errors"] else "COMPLETE"
    save()
    print(a.output,flush=True)
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
