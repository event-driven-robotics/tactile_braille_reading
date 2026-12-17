#!/usr/bin/env python3
"""P2f.1b: matched W1 learning-path precision diagnostics on unchanged L0."""
import argparse
import gc
import hashlib
import json
import math
import platform
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from rsnn_noise_probe import L0, git, safe, fixture, update, sync, sha, rng, reset_rng
from utils.neuron_models import feedforward_layer, recurrent_layer, quantize_weight

CONFIGS=(("bptt_linear","bptt",True),("bptt_exponential","bptt",False),
         ("bellec","bellec",False),("frenkel","frenkel",False))
DTYPES=(torch.float64,torch.float32,torch.float16)

def snap(t):
    return dict(dtype=str(t.dtype),shape=list(t.shape),sha256=sha(t),
                finite=bool(torch.isfinite(t).all()),values=t.detach().cpu().tolist())

def build(device,dtype,mode,linear,fix,args):
    e=mode!="bptt"
    beta=.001/.06 if linear else math.exp(-.001/.06)
    kw=dict(batch_size=args.batch,fwd_weight_scale=1.,alpha=0.,beta=beta,
            weight_variance=0.,eprop=e,linear_decay=linear,device=device,
            dtype=dtype,ref_per=3,gamma=15.,spike_threshold=1.,soft_reset=False)
    layers=[recurrent_layer(nb_inputs=24,nb_neurons=args.hidden,rec_weight_scale=.02,**kw),
            feedforward_layer(nb_inputs=args.hidden,nb_neurons=6,**kw)]
    w=[layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]
    with torch.no_grad():
        for dst,src in zip(w,fix[2]): dst.copy_(src.to(device=device,dtype=dtype))
    for dst in w: dst.requires_grad_(True)
    p=dict(eprop=e,eprop_mode=mode,nb_input_copies=1,data_steps=args.steps,
           lower_bound=-1.,quantize_weights=8,beta_mem=beta,beta_mem_rec=beta,
           dtype_torch=dtype,device=device,nb_hidden=args.hidden,delayed_output=None,
           gamma=15.,soft_reset=False,spike_threshold=1.)
    opt=torch.optim.Adamax(w,lr=.07944159,betas=(.9,.995))
    return layers,w,p,fix[0].to(device=device,dtype=dtype),fix[1].to(device),opt

def run_case(device,dtype,mode,linear,fix,args):
    gc.collect()
    if device.type=="cuda": sync(device); torch.cuda.empty_cache()
    reset_rng(args.seed)
    obj=build(device,dtype,mode,linear,fix,args)
    layers,w,p,x,y,opt=obj
    result=dict(mode=mode,linear_decay=linear,dtype=str(dtype),
                input=snap(x),labels=snap(y),initial_master=[snap(t) for t in w],
                initial_quantized=[snap(quantize_weight(t,8)) for t in w],
                initial_rng=rng(device),epsilon=opt.defaults["eps"],steps=[])
    reset_rng(args.seed)
    for i in range(args.updates):
        sync(device)
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(device)
            before=torch.cuda.memory_allocated(device)
        else: before=None
        try:
            # E-prop no_grad diagnostic uses the already tested D13 policy,
            # not a production edit. BPTT retains autograd.
            with torch.set_grad_enabled(mode=="bptt"):
                timing,loss,out,recs=update(obj,device,mode)
            sync(device)
            peak=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None
            traces=[snap(t) for t in recs]
            gradients=[snap(t.grad) for t in w]
            masters=[snap(t) for t in w]
            quantized=[snap(quantize_weight(t,8)) for t in w]
            state=[{k:snap(v) if torch.is_tensor(v) else v for k,v in opt.state[t].items()} for t in w]
            scores=out.detach().sum(dim=1)
            wide=out.detach().sum(dim=1,dtype=torch.float64)
            row=dict(step=i+1,timing=timing,loss=snap(loss),output=snap(out),traces=traces,
                     gradients=gradients,master=masters,quantized=quantized,optimizer=state,
                     scores=snap(scores),wide_scores=snap(wide),
                     hidden_spikes_total=float(recs[1].detach().sum(dtype=torch.float64)),
                     hidden_refractory=snap(layers[0].refractory_rec) if layers[0].refractory_rec is not None else None,
                     rng=rng(device),allocated_before_bytes=before,peak_allocated_bytes=peak)
            finite=(row["loss"]["finite"] and row["output"]["finite"] and
                    all(t["finite"] for t in traces+gradients+masters+quantized) and
                    all(v["finite"] for s in state for v in s.values() if isinstance(v,dict) and "finite" in v))
            row["finite"]=finite
            result["steps"].append(row)
            if not finite:
                result["stopped"]="nonfinite"
                break
        except Exception as e:
            result["stopped"]="exception"
            result["exception"]=dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc(),
                                     step=i+1,master=[snap(t) for t in w],
                                     gradients=[snap(t.grad) if t.grad is not None else None for t in w])
            break
    else: result["stopped"]="completed"
    # Explicit cleanup to avoid graph-retaining gradients between arms.
    for t in w: t.grad=None
    return result

def compare(a,b):
    if not a["finite"] or not b["finite"]: return dict(comparable=False)
    av=np.asarray(a["values"],dtype=np.float64); bv=np.asarray(b["values"],dtype=np.float64)
    if av.shape!=bv.shape: return dict(comparable=False,shape_a=list(av.shape),shape_b=list(bv.shape))
    d=av-bv
    norm=float(np.linalg.norm(av.ravel()))
    return dict(comparable=True,unequal=int(np.count_nonzero(d)),max_abs=float(np.max(np.abs(d))) if d.size else 0.,
                relative_l2=float(np.linalg.norm(d.ravel()))/norm if norm else None)

def compare_cases(ref,other):
    rows=[]
    for a,b in zip(ref["steps"],other["steps"]):
        rows.append(dict(step=a["step"],loss=compare(a["loss"],b["loss"]),
                         output=compare(a["output"],b["output"]),
                         traces=[compare(x,y) for x,y in zip(a["traces"],b["traces"])],
                         gradients=[compare(x,y) for x,y in zip(a["gradients"],b["gradients"])],
                         master=[compare(x,y) for x,y in zip(a["master"],b["master"])],
                         quantized=[compare(x,y) for x,y in zip(a["quantized"],b["quantized"])],
                         scores=compare(a["wide_scores"],b["wide_scores"])))
    return dict(initial_master=[compare(x,y) for x,y in zip(ref["initial_master"],other["initial_master"])],
                initial_quantized=[compare(x,y) for x,y in zip(ref["initial_quantized"],other["initial_quantized"])],
                steps=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu"); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2); p.add_argument("--updates",type=int,default=3)
    a=p.parse_args()
    if min(a.threads,a.updates)<1: p.error("positive threads/updates required")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           *[":(exclude)scripts/research/"+s for s in ("rsnn_legacy_probe.py","rsnn_noise_probe.py",
              "rsnn_noise_replay.py","rsnn_dynamics_probe.py","rsnn_eprop_probe.py","rsnn_eprop_paper_probe.py",
              "rsnn_eprop_train_probe.py","rsnn_eprop_copy_rng_probe.py","rsnn_data_probe.py",
              "rsnn_index_probe.py","rsnn_data_impact_probe.py","rsnn_quant_precision_probe.py",
              "rsnn_learning_precision_probe.py")]): p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    device=torch.device(a.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        p.error("Unavailable device; no fallback")
    torch.set_num_threads(a.threads); torch.set_default_dtype(torch.float64)
    cfg=SimpleNamespace(batch=4,steps=64,hidden=12,seed=42,updates=a.updates)
    fix=fixture(cfg)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                imported_harness_sha256=hashlib.sha256((Path(__file__).parent/"rsnn_noise_probe.py").read_bytes()).hexdigest(),
                args={**vars(a),"output":str(a.output)},fixture=vars(cfg),python=sys.version,torch=str(torch.__version__),
                numpy=np.__version__,platform=platform.platform(),cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,cases={},comparisons={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,separators=(",",":"))+"\n")
        tmp.replace(a.output)
    for name,mode,linear in CONFIGS:
        refkey=f"{name}_{torch.float64}"
        for dtype in DTYPES:
            key=f"{name}_{dtype}"; print(key,flush=True)
            try:
                result=run_case(device,dtype,mode,linear,fix,cfg)
                report["cases"][key]=result
                if dtype!=torch.float64 and refkey in report["cases"]:
                    report["comparisons"][key]=compare_cases(report["cases"][refkey],result)
            except Exception:
                report["errors"].append(dict(case=key,traceback=traceback.format_exc()))
            save()
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
