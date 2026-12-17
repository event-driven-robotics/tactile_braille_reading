#!/usr/bin/env python3
"""D12–D17/D23: matched immediate-predecessor/current learning paths.

The independent small-system oracle lives in test_corrected_eprop.py.
Here the same actual forward inputs, weights, RNG and supervision isolate
gradient/graph changes. No real held-out rasterization or evaluation.
"""
import argparse
import gc
import json
import platform
import statistics
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from rsnn_noise_probe import git, fixture, rng, safe, sha, sync
from rsnn_realistic_profile import file_hash, memory, gpu_status
from rsnn_p3_data_probe import prepare
import rsnn_learning_precision_probe as builder
import rsnn_p3_rng_probe as prior
from utils.rsnn_rng import RNGStreams, rng_scope

PREDECESSOR="874d1e4a9e2e012ec907e2f30531da87c752a3e8"
ALLOWED={
    "utils/neuron_models.py","utils/train_snn.py","utils/validate_snn.py",
    "utils/classification_metrics.py","utils/data_loader.py",
    "scripts/braille_reading_rsnn.py","utils/nni_braille_reading_rsnn.py",
    "scripts/monitor_controlled_rsnn.py","scripts/tests/test_rsnn_rng_contract.py",
    "scripts/tests/test_corrected_eprop.py","scripts/research/rsnn_p3_eprop_probe.py",
}
MODES=("bellec","frenkel")
ALL=(True,True,True)

def snap(t):
    if t is None: return None
    d=t.detach()
    return dict(sha256=sha(d),values=d.cpu().tolist(),
                finite=bool(torch.isfinite(d).all()),shape=list(d.shape))

def compare(a,b):
    if a is None or b is None:
        return dict(equal=a is None and b is None,predecessor_present=a is not None,corrected_present=b is not None)
    x=np.asarray(a["values"],dtype=float); y=np.asarray(b["values"],dtype=float)
    d=y-x
    n=float(np.linalg.norm(x.ravel()))
    return dict(equal=a["sha256"]==b["sha256"],max_abs=float(np.max(np.abs(d))),
                relative_l2=float(np.linalg.norm(d.ravel()))/n if n else None)

def arm(impl,variant,device,dtype,mode,linear,fix,cfg,case):
    gc.collect()
    if device.type=="cuda":
        sync(device); torch.cuda.empty_cache()
    torch.manual_seed(cfg.seed)
    with patch.object(builder,"feedforward_layer",impl.neurons.feedforward_layer), \
         patch.object(builder,"recurrent_layer",impl.neurons.recurrent_layer):
        layers,w,p,x,y,unused=builder.build(device,dtype,mode,linear,fix,cfg)
    del unused
    for layer in layers:
        layer.soft_reset=case["soft"]
        layer.weight_variance=layer.spike_threshold*case["noise"]/100
    for t,flag in zip(w,case["flags"]):
        t.requires_grad_(flag)
    p.update(lower_bound=case["lower"],soft_reset=case["soft"],
             delayed_output=case["K"],threshold_noise_std=case["noise"],
             eprop_lr_layer=(.7,1.3,1.1),linear_decay=linear,synapse=False)
    opt=torch.optim.Adamax([a for a in w if a.requires_grad],lr=.07944159,betas=(.9,.995))
    opt.zero_grad()
    initial=[sha(t) for t in w]
    streams=RNGStreams(cfg.seed)
    noise=streams.generator("training_noise")
    before=rng(device); noise_before=sha(noise.get_state())
    sync(device)
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    live_before=memory(device)
    corrected=variant=="corrected"
    # The predecessor really builds graphs for manual e-prop. The corrected
    # arm reproduces the no-grad context of current production train().
    grad_enabled=mode=="bptt" or not corrected
    with rng_scope(noise=noise,noise_enabled=True), torch.set_grad_enabled(grad_enabled):
        sync(device); t0=time.perf_counter()
        out,recs=impl.snn.run_snn(x,layers,p)
        sync(device); t1=time.perf_counter()
        if mode=="bptt":
            scores=out if case["K"] is None else out[:,-case["K"]:]
            l1,l2=impl.training.hidden_spike_regularizers(recs[1])
            loss=torch.nn.functional.cross_entropy(scores.sum(1),y)+.0015*l1+.01*l2
            loss.backward()
        else:
            yo=torch.softmax(recs[2],dim=2)
            scores=yo if case["K"] is None else yo[:,-case["K"]:]
            loss=torch.nn.functional.cross_entropy(scores.sum(1),y)
            q=[impl.neurons.quantize_weight(a,8) for a in w]
            ref=layers[0].refractory_rec
            kwargs=dict(x=x.permute(1,0,2),yo=yo.permute(1,0,2),
                yt=torch.nn.functional.one_hot(y,6),thr=1.,
                v=recs[0].permute(1,0,2),z=recs[1].permute(1,0,2),
                w_in=q[0],w_rec=q[1],w_out=q[2],params=p,grad_targets=tuple(w),
                refractory_mask=None if ref is None else ref.permute(1,0,2))
            if corrected:
                gate=layers[0].clamp_rec
                kwargs.update(clamp_gate=None if gate is None else gate.permute(1,0,2),
                              realized_threshold=layers[0].threshold_rec)
            impl.training.grads_batch(**kwargs)
        sync(device); t2=time.perf_counter()
        opt.step()
        sync(device); t3=time.perf_counter()
    # Record graph lifetime and live memory while all returned histories and
    # gradients still exist; snapshot copies happen outside timed region.
    live_after=memory(device)
    graph=dict(out=bool(out.requires_grad),loss=bool(loss.requires_grad),
               histories=[t.grad_fn is not None for t in recs],
               gradients=[None if t.grad is None else t.grad.grad_fn is not None for t in w])
    after=rng(device); noise_after=sha(noise.get_state())
    assert before==after, "Scoped update unexpectedly advanced global RNG"
    assert bool(torch.isfinite(loss).all()) and all(bool(torch.isfinite(t).all()) for t in (out,*recs,*w))
    assert all(t.grad is None or bool(torch.isfinite(t.grad).all()) for t in w)
    assert all(bool(torch.isfinite(v).all()) for t in w for v in opt.state.get(t,{}).values() if torch.is_tensor(v))
    for t,flag in zip(w,case["flags"]):
        if not flag:
            assert t not in opt.state
            if corrected: assert t.grad is None
    for i,flag in enumerate(case["flags"]):
        if not flag: assert sha(w[i])==initial[i]
    if corrected and mode!="bptt":
        assert not graph["out"] and not graph["loss"] and not any(graph["histories"])
        assert not any(v is True for v in graph["gradients"])
    gate=getattr(layers[0],"clamp_rec",None)
    thresholds=getattr(layers[0],"threshold_rec",None)
    row=dict(initial=initial,before=before,after=after,noise_before=noise_before,noise_after=noise_after,
        timing=dict(forward=t1-t0,gradient=t2-t1,optimizer=t3-t2,total=t3-t0),
        before_memory=live_before,after_memory=live_after,graph=graph,
        loss=float(loss.detach()),output=sha(out),traces=[sha(t) for t in recs],
        refractory=sha(layers[0].refractory_rec),
        clamp_blocked=int((~gate).sum()) if gate is not None else None,
        clamp_hash=sha(gate) if gate is not None else None,
        realized_threshold=snap(thresholds),
        gradients=[snap(t.grad) for t in w],master=[snap(t) for t in w],
        effective=[snap(impl.neurons.quantize_weight(t,8)) for t in w],
        optimizer=[{k:snap(v) if torch.is_tensor(v) else v for k,v in opt.state.get(t,{}).items()} for t in w])
    for t in w: t.grad=None
    return row

def pair(impl,device,dtype,mode,linear,fix,cfg,case,order):
    rows={}
    for variant in order:
        rows[variant]=arm(impl[variant],variant,device,dtype,mode,linear,fix,cfg,case)
    a,b=rows["predecessor"],rows["corrected"]
    for k in ("initial","before","after","noise_before","noise_after","loss","output","traces","refractory"):
        assert a[k]==b[k],(mode,case,k)
    grad=[compare(u,v) for u,v in zip(a["gradients"],b["gradients"])]
    masters=[compare(u,v) for u,v in zip(a["master"],b["master"])]
    # Only hidden eligibility changes under clamp/noise correction;
    # the output gradient is mathematically identical on matched trajectories.
    for i,flag in enumerate(case["flags"]):
        if flag and (mode=="bptt" or (case["lower"] is None and case["noise"]==0.) or i==2):
            assert grad[i]["equal"] and masters[i]["equal"],(mode,case,i,grad[i],masters[i])
    return dict(order=order,case=case,gradient_comparison=grad,master_comparison=masters,**rows)

def config(name,lower=None,noise=0.,soft=True,K=None,flags=ALL):
    return dict(name=name,lower=lower,noise=noise,soft=soft,K=K,flags=flags)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device",default="cpu"); a.add_argument("--trusted-encoded",type=Path)
    a.add_argument("--repeats",type=int,default=3); a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    if p.repeats<1: a.error("positive repeat count required")
    if git("status","--porcelain"): a.error("Use a clean checkout")
    changed=git("diff","--name-only",PREDECESSOR,"HEAD","--","utils","scripts",
                "requirements.txt","pyproject.toml").splitlines()
    if set(changed)-ALLOWED: a.error(f"Unexpected scoped changes: {set(changed)-ALLOWED}")
    device=torch.device(p.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        a.error("Unavailable device; no fallback")
    torch.set_num_threads(2); torch.set_default_dtype(torch.float32)
    p.output.parent.mkdir(parents=True,exist_ok=True)
    with p.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",predecessor=PREDECESSOR,head=git("rev-parse","HEAD"),
        blobs={path:git("rev-parse",f"HEAD:{path}") for path in sorted(ALLOWED)},
        harness_sha256=file_hash(Path(__file__)),
        imported_harness_sha256={s:file_hash(Path(__file__).parent/s) for s in
           ("rsnn_p3_rng_probe.py","rsnn_noise_probe.py","rsnn_learning_precision_probe.py",
            "rsnn_p3_data_probe.py","rsnn_realistic_profile.py","rsnn_data_impact_probe.py",
            "rsnn_index_probe.py","rsnn_noise_replay.py")},
        device=str(device),python=platform.python_version(),torch=str(torch.__version__),
        numpy=np.__version__,platform=platform.platform(),tf32=torch.backends.cuda.matmul.allow_tf32,
        matmul_precision=torch.get_float32_matmul_precision(),args={**vars(p),"output":str(p.output),
            "trusted_encoded":str(p.trusted_encoded) if p.trusted_encoded else None},
        gpu_before=gpu_status() if device.type=="cuda" else None,synthetic=[],real={},errors=[])
    def save():
        tmp=p.output.with_suffix(p.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(p.output)
    try:
        # Reconnect the historical modules exactly as in the accepted RNG
        # comparison; no checkout mutation, no old scripts edited.
        with patch.object(prior,"PREDECESSOR",PREDECESSOR):
            impl=prior.implementations()
        cfg=SimpleNamespace(batch=4,steps=64,hidden=12,seed=42)
        fix=fixture(cfg)
        cases=[config("soft_control"),config("hard_control",soft=False),
               config("clamp_only",lower=-.125,soft=False),
               config("noise_only",noise=20.),
               config("late_clamp_noise",lower=-.125,noise=20.,K=8),
               config("frozen_input",flags=(False,True,True)),
               config("frozen_recurrent",flags=(True,False,True)),
               config("frozen_readout",flags=(True,True,False))]
        for dtype in (torch.float32,torch.float64):
            for mode in MODES:
                for case in cases:
                    row=pair(impl,device,dtype,mode,False,fix,cfg,case,("predecessor","corrected"))
                    report["synthetic"].append(dict(mode=mode,dtype=str(dtype),**row)); save()
            for linear in (False,True):
                row=pair(impl,device,dtype,"bptt",linear,fix,cfg,
                         config("bptt_late_control",lower=-1.,noise=10.,soft=False,K=8),
                         ("predecessor","corrected"))
                report["synthetic"].append(dict(mode="bptt_linear" if linear else "bptt_exponential",
                    dtype=str(dtype),**row)); save()
        if p.trusted_encoded:
            with tempfile.TemporaryDirectory(prefix="rsnn_p3_eprop_",dir=p.output.parent) as tmp:
                ds,meta=prepare(p.trusted_encoded,Path(tmp),16)
            report["data"]=meta; save()
            x=ds["canonical"]["train"].tensors[0][:128].clone()
            y=ds["canonical"]["train"].tensors[1][:128].clone()
            g=torch.Generator(device="cpu").manual_seed(42)
            w=[torch.randn((12,24),generator=g,dtype=torch.float64)/24**.5,
               torch.randn((12,12),generator=g,dtype=torch.float64)*.02/12**.5,
               torch.randn((6,12),generator=g,dtype=torch.float64)/12**.5]
            cfg=SimpleNamespace(batch=128,steps=3700,hidden=12,seed=42)
            fix=(x,y,w)
            for mode in MODES:
                for case in (config("soft_control"),config("extended",lower=-1.,noise=10.,soft=False,K=256)):
                    key=mode+"_"+case["name"]; rows=[]
                    report["real"][key]=dict(input=sha(x),labels=sha(y),pairs=rows)
                    for i in range(p.repeats+1):
                        order=("predecessor","corrected") if i%2 else ("corrected","predecessor")
                        print(f"{key} pair {i}/{p.repeats} (0 is warmup)",flush=True)
                        row=pair(impl,device,torch.float32,mode,False,fix,cfg,case,order)
                        rows.append(dict(index=i,warmup=i==0,**row)); save()
                    report["real"][key]["median_seconds"]={v:{
                        phase:statistics.median(r[v]["timing"][phase] for r in rows[1:])
                        for phase in ("forward","gradient","optimizer","total")} for v in impl}
                    save()
        report["status"]="COMPLETE"
    except Exception:
        report["status"]="ERROR"; report["errors"].append(traceback.format_exc())
    finally:
        report["gpu_after"]=gpu_status() if device.type=="cuda" else None
        save()
    return int(report["status"]!="COMPLETE")

if __name__=="__main__":
    raise SystemExit(main())
