#!/usr/bin/env python3
"""P3 D01–D04/D10–D11: paired predecessor/current learning-path diagnostics.

Use immutable predecessor neuron definitions in memory with the same current
training helpers. Synthetic one-update controls verify exact scientific
outputs and RNG contracts. Optional full-duration corrected-data batches
measure the zero-noise change without changing training membership or weights.
No real held-out rasterization/evaluation, no checkpoint migration.
"""
import argparse
import gc
import json
import platform
import statistics
import tempfile
import traceback
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rsnn_noise_probe import git, safe, fixture, rng, sha, sync, update, snapshot
from rsnn_realistic_profile import file_hash, memory, gpu_status
from rsnn_p3_data_probe import prepare
import rsnn_learning_precision_probe as builder
from utils import neuron_models as current

PREDECESSOR="2d1ee01882ab26838f116aa036ab75055b4c1d1f"
CURRENT_BLOB="02992f50e3a4414b0392b0bcccd16c5f2c084ef9"
MODES=(("bptt_linear","bptt",True),("bptt_exponential","bptt",False),
       ("bellec","bellec",False),("frenkel","frenkel",False))


def predecessor():
    module=types.ModuleType("accepted_predecessor_neuron_models")
    source=git("show",f"{PREDECESSOR}:utils/neuron_models.py")
    exec(compile(source,f"{PREDECESSOR}:utils/neuron_models.py","exec"),module.__dict__)
    return module


def arm(module,device,dtype,mode,linear,noise,soft,fix,cfg,record_draws=False):
    gc.collect()
    if device.type=="cuda":
        sync(device)
        torch.cuda.empty_cache()
    torch.manual_seed(cfg.seed)
    with patch.object(builder,"feedforward_layer",module.feedforward_layer), \
         patch.object(builder,"recurrent_layer",module.recurrent_layer):
        obj=builder.build(device,dtype,mode,linear,fix,cfg)
    layers,w,p,x,y,opt=obj
    # builder creates a zero-percent model. Reconstruct the noise setting
    # exactly as the production constructor does; the constructor contract
    # itself is exercised by the dedicated tests.
    for layer in layers:
        layer.weight_variance=None if noise is None else layer.spike_threshold*noise/100
        layer.soft_reset=soft
    p["soft_reset"]=soft
    initial=[sha(t) for t in w]
    torch.manual_seed(cfg.seed)
    before=rng(device)
    if device.type=="cuda":
        sync(device)
        torch.cuda.reset_peak_memory_stats(device)
    draws=[]
    original=torch.normal
    def record(*args,**kw):
        v=original(*args,**kw)
        draws.append(dict(mean=float(kw["mean"]),std=float(kw["std"]),
                          value=float(v),shape=list(v.shape),device=str(v.device)))
        return v
    if record_draws:
        with patch.object(torch,"normal",record):
            timing,loss,out,recs=update(obj,device,mode)
    else:
        timing,loss,out,recs=update(obj,device,mode)
    sync(device)
    after=rng(device)
    mem=memory(device)
    scientific=snapshot(obj,loss,out,recs)
    scientific["hidden_refractory"]=sha(layers[0].refractory_rec)
    scientific["readout_refractory"]=(None if mode!="bptt" else sha(layers[1].refractory_rec))
    finite=(bool(torch.isfinite(loss).all()) and bool(torch.isfinite(out).all())
            and all(bool(torch.isfinite(t).all()) for t in recs)
            and all(bool(torch.isfinite(t).all()) and bool(torch.isfinite(t.grad).all()) for t in w)
            and all(bool(torch.isfinite(v).all()) for t in w for v in opt.state[t].values() if torch.is_tensor(v)))
    row=dict(initial=initial,before=before,after=after,timing=timing,
             memory=mem,scientific=scientific,finite=finite,draws=draws,
             output_spikes_or_probability_sum=float(out.detach().sum(dtype=torch.float64)),
             hidden_spikes=float(recs[1].detach().sum(dtype=torch.float64)))
    for t in w: t.grad=None
    return row


def compare(a,b):
    if not a["finite"] or not b["finite"]:
        raise FloatingPointError("Nonfinite matched learning path")
    assert a["initial"]==b["initial"] and a["before"]==b["before"]
    return {k:a["scientific"][k]==b["scientific"][k] for k in a["scientific"]}


def synthetic(old,device):
    cfg=SimpleNamespace(batch=4,steps=64,hidden=12,seed=42)
    fix=fixture(cfg)
    rows=[]
    for dtype in (torch.float32,torch.float64):
        for name,mode,linear in MODES:
            for soft in (False,True):
                group={}
                for noise in (None,0.,10.):
                    a=arm(old,device,dtype,mode,linear,noise,soft,fix,cfg,True)
                    b=arm(current,device,dtype,mode,linear,noise,soft,fix,cfg,True)
                    equal=compare(a,b)
                    count=cfg.steps*(2 if mode=="bptt" else 1)
                    assert len(a["draws"])==(0 if noise is None else count)
                    assert len(b["draws"])==(count if noise==10. else 0)
                    if noise in (None,0.):
                        assert all(equal.values()),(name,dtype,soft,noise,equal)
                        assert b["after"]==b["before"]
                        if noise is None: assert a["after"]==a["before"]
                        else: assert a["after"]["cpu"]!=a["before"]["cpu"]
                    else:
                        assert a["draws"]==b["draws"]
                        assert a["after"]==b["after"]
                        if not soft: assert all(equal.values()),(name,dtype,noise,equal)
                    group[noise]=b
                    rows.append(dict(mode=name,dtype=str(dtype),soft=soft,noise=noise,
                                     predecessor=a,corrected=b,scientific_equal=equal))
                assert group[None]["scientific"]==group[0.]["scientific"]
                assert group[None]["after"]==group[0.]["after"]
    return rows


def real_batch(old,device,datasets,repeats,mode_config,save=None):
    name,mode,linear=mode_config
    x=datasets["canonical"]["train"].tensors[0][:128].clone()
    y=datasets["canonical"]["train"].tensors[1][:128].clone()
    g=torch.Generator(device="cpu").manual_seed(42)
    weights=[torch.randn((12,24),generator=g,dtype=torch.float64)/24**.5,
             torch.randn((12,12),generator=g,dtype=torch.float64)*.02/12**.5,
             torch.randn((6,12),generator=g,dtype=torch.float64)/12**.5]
    cfg=SimpleNamespace(batch=128,steps=3700,hidden=12,seed=42)
    fix=(x,y,weights)
    rows=[]
    for i in range(repeats+1):
        # Warmup pair i=0. Alternate ordering for measured adjacent pairs.
        order=("predecessor","corrected") if i%2 else ("corrected","predecessor")
        pair={}
        for variant in order:
            pair[variant]=arm(old if variant=="predecessor" else current,
                              device,torch.float32,mode,linear,0.,False,fix,cfg)
        a,b=pair["predecessor"],pair["corrected"]
        equal=compare(a,b)
        assert all(equal.values()),(name,i,equal)
        assert a["before"]["cpu"]!=a["after"]["cpu"]
        assert b["before"]==b["after"]
        if rows:
            for variant in order:
                assert pair[variant]["scientific"]==rows[0][variant]["scientific"]
                assert pair[variant]["after"]==rows[0][variant]["after"]
        rows.append(dict(index=i,warmup=i==0,order=order,scientific_equal=equal,**pair))
        if save is not None: save(rows)
    medians={variant:{phase:statistics.median(r[variant]["timing"][phase] for r in rows[1:])
                      for phase in ("forward","gradient","optimizer","total")}
             for variant in ("predecessor","corrected")}
    return dict(mode=name,input_hash=sha(x),labels_hash=sha(y),pairs=rows,median_seconds=medians)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device",default="cpu")
    a.add_argument("--trusted-encoded",type=Path,default=None)
    a.add_argument("--repeats",type=int,default=3)
    a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    if p.repeats<1: a.error("positive repeat count required")
    if git("status","--porcelain"): a.error("Use a clean checkout")
    changed=git("diff","--name-only",PREDECESSOR,"HEAD","--","utils","scripts",
                "requirements.txt","pyproject.toml").splitlines()
    allowed={"utils/neuron_models.py","scripts/tests/test_noisy_neuron_dynamics.py",
             "scripts/research/rsnn_p3_noise_probe.py"}
    if set(changed)-allowed: a.error(f"Unexpected production differences: {set(changed)-allowed}")
    if git("rev-parse","HEAD:utils/neuron_models.py")!=CURRENT_BLOB:
        a.error("Expected isolated D01–D04 neuron implementation")
    device=torch.device(p.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        a.error("Unavailable device; no fallback")
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    p.output.parent.mkdir(parents=True,exist_ok=True)
    with p.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",predecessor=PREDECESSOR,head=git("rev-parse","HEAD"),
        neuron_blob=CURRENT_BLOB,harness_sha256=file_hash(Path(__file__)),
        imported_harness_sha256={s:file_hash(Path(__file__).parent/s) for s in
           ("rsnn_noise_probe.py","rsnn_learning_precision_probe.py","rsnn_p3_data_probe.py",
            "rsnn_realistic_profile.py","rsnn_data_impact_probe.py","rsnn_index_probe.py",
            "rsnn_noise_replay.py")},
        device=str(device),python=platform.python_version(),torch=str(torch.__version__),
        platform=platform.platform(),tf32=torch.backends.cuda.matmul.allow_tf32,
        matmul_precision=torch.get_float32_matmul_precision(),
        gpu_before=gpu_status() if device.type=="cuda" else None,
        args={**vars(p),"output":str(p.output),"trusted_encoded":str(p.trusted_encoded) if p.trusted_encoded else None},
        synthetic=[],real={},errors=[])
    def save():
        tmp=p.output.with_suffix(p.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(p.output)
    try:
        old=predecessor()
        report["synthetic"]=synthetic(old,device)
        save()
        if p.trusted_encoded is not None:
            with tempfile.TemporaryDirectory(prefix="rsnn_p3_noise_",dir=p.output.parent) as tmp:
                ds,meta=prepare(p.trusted_encoded,Path(tmp),16)
            report["data"]=meta
            save()
            for config in MODES:
                name=config[0]
                print(f"{name}: matched full-duration zero-noise updates",flush=True)
                def progress(rows):
                    report["real"][name]={"partial_pairs":rows}
                    save()
                report["real"][name]=real_batch(old,device,ds,p.repeats,config,progress)
                save()
        report["status"]="COMPLETE"
    except Exception:
        report["status"]="ERROR"
        report["errors"].append(traceback.format_exc())
    finally:
        report["gpu_after"]=gpu_status() if device.type=="cuda" else None
        save()
    return int(report["status"]!="COMPLETE")


if __name__=="__main__":
    raise SystemExit(main())
