#!/usr/bin/env python3
"""D25/D27 matched native training and precision comparison.

The immediate predecessor is read from immutable Git objects, without
checking it out. Actual train() and evaluator functions are used. Synthetic
FP32/64 comparisons are descriptive across dtypes, exact within dtype.
Optional actual-data benchmark uses a single canonical training batch only.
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
from torch.utils.data import DataLoader, TensorDataset

import rsnn_p3_rng_probe as prior
import rsnn_learning_precision_probe as builder
from rsnn_noise_probe import git, fixture, rng, safe, sha, sync
from rsnn_realistic_profile import file_hash, memory, gpu_status
from rsnn_p3_data_probe import prepare
from rsnn_noise_replay import ForbiddenTest

PREDECESSOR = "c2b919540a4f41dcf4dbfadd4459457ee7bbf8f8"
MODES = prior.MODES
ALLOWED = {
    "utils/rsnn_integrity.py","utils/neuron_models.py","utils/snn.py",
    "utils/train_snn.py","utils/validate_snn.py","utils/data_loader.py",
    "utils/classification_metrics.py","scripts/braille_reading_rsnn.py",
    "utils/nni_braille_reading_rsnn.py","scripts/monitor_controlled_rsnn.py",
    "scripts/tests/test_data_pipeline.py","scripts/tests/test_nni_training_hpo.py",
    "scripts/tests/test_rsnn_integrity.py","scripts/research/rsnn_p3_integrity_probe.py",
}


def snapshot(t):
    return dict(hash=sha(t), values=t.detach().cpu().tolist(),
                dtype=str(t.dtype),finite=bool(torch.isfinite(t).all()))


def implementations():
    with patch.object(prior,"PREDECESSOR",PREDECESSOR):
        impl=prior.implementations()
        metrics=prior.prior_module("classification_metrics")
    # Use predecessor metric functions, not the current widened-reduction code.
    for mod in (impl["predecessor"].training,impl["predecessor"].validation):
        for name in ("ClassificationMetrics","classification_window","expected_correctness",
                     "resolve_supervision","append_history","epoch_record"):
            if hasattr(mod,name):
                setattr(mod,name,getattr(metrics,name))
    return impl


def arm(impl,device,dtype,mode_config,fix,cfg,epochs,real):
    name,mode,linear=mode_config
    gc.collect()
    if device.type=="cuda":
        sync(device); torch.cuda.empty_cache()
    torch.manual_seed(cfg.seed)
    with patch.object(builder,"feedforward_layer",impl.neurons.feedforward_layer), \
         patch.object(builder,"recurrent_layer",impl.neurons.recurrent_layer):
        layers,w,p,_,_,unused=builder.build(device,dtype,mode,linear,fix,cfg)
    del unused
    # Matched actual train() configuration. Zero noise preserves the P2f
    # learning-precision fixture convention; both revisions use accepted D07.
    p.update(batch_size=cfg.batch,epochs=epochs,learning_rate=.07944159,letters=list("GHIJKL"),
             reg_spikes=.0015,reg_neurons=.01,debug=False,early_stop_epochs=0,
             train_eval_interval=0,evaluation_metric="legacy_accuracy" if real else "expected_accuracy",
             random_tie_breaking=True,strict_training=False,weight_telemetry=False,
             rng_master_seed=cfg.seed,threshold_noise_std=0.,linear_decay=linear,synapse=False)
    ds=TensorDataset(fix[0].to(dtype=dtype,device="cpu"),fix[1].cpu())
    va=None if real else TensorDataset(ds.tensors[0].flip(1).contiguous(),ds.tensors[1].roll(1))
    initial=[snapshot(t) for t in w]
    actual_forward=impl.training.run_snn
    actual_step=torch.optim.Adamax.step
    steps=[]; forwards=[]; instrumentation=0.; forward_seconds=0.
    def forward(*a,**kw):
        nonlocal instrumentation,forward_seconds
        sync(device); started=time.perf_counter()
        o,r=actual_forward(*a,**kw)
        sync(device); forward_seconds+=time.perf_counter()-started
        started=time.perf_counter()
        # Hash full forward traces on host in both arms. Exclude measured
        # snapshot duration from the adjusted wall time, retain raw wall too.
        row=dict(input=sha(kw["inputs"]),output=sha(o),traces=[sha(t) for t in r])
        if not real:
            row.update(output_values=o.detach().cpu().tolist(),
                       hidden_spikes=r[1].detach().cpu().tolist())
        forwards.append(row)
        sync(device); instrumentation+=time.perf_counter()-started
        return o,r
    def step(opt,*a,**kw):
        nonlocal instrumentation
        sync(device); started=time.perf_counter()
        gradients=[snapshot(t.grad) for t in w]
        sync(device); instrumentation+=time.perf_counter()-started
        result=actual_step(opt,*a,**kw)
        sync(device); started=time.perf_counter()
        master=[snapshot(t) for t in w]
        effective=[snapshot(impl.neurons.quantize_weight(t,8)) for t in w]
        state=[{k:snapshot(v) if torch.is_tensor(v) else v for k,v in opt.state[t].items()} for t in w]
        assert all(t["finite"] for t in gradients+master+effective)
        assert all(v["finite"] for s in state for v in s.values() if isinstance(v,dict))
        steps.append(dict(gradients=gradients,master=master,effective=effective,optimizer=state))
        sync(device); instrumentation+=time.perf_counter()-started
        return result
    def loader(*a,**kw):
        kw.update(num_workers=0,pin_memory=False)
        return DataLoader(*a,**kw)
    from contextlib import ExitStack
    torch.manual_seed(cfg.seed)
    before=rng(device)
    if device.type=="cuda":
        sync(device); torch.cuda.reset_peak_memory_stats(device)
    start_memory=memory(device)
    history={}
    sync(device); started=time.perf_counter()
    with ExitStack() as stack:
        stack.enter_context(patch.object(impl.training,"run_snn",forward))
        stack.enter_context(patch.object(torch.optim.Adamax,"step",step))
        # Small controls use worker0; real timing uses native four workers.
        if not real:
            stack.enter_context(patch.object(impl.training,"DataLoader",loader))
            stack.enter_context(patch.object(impl.validation,"DataLoader",loader))
        losses,accuracy,best=impl.training.train(p,ds,layers,dataset_test=ForbiddenTest(),
                                             dataset_validation=va,metric_history=history)
    sync(device); elapsed=time.perf_counter()-started
    after=rng(device); end_memory=memory(device)
    assert len(losses)==epochs and len(steps)==len(forwards)==epochs
    assert np.isfinite(losses).all()
    assert before==after
    scientific=dict(initial=initial,forwards=forwards,steps=steps,loss=losses,
                    accuracy=accuracy,selected=[sha(best[0].ff_weights),sha(best[0].rec_weights),sha(best[1].ff_weights)],
                    private_rng=p["rng_training_state"],metrics={k:v for k,v in history.items() if not k.startswith("timing_")})
    for t in w: t.grad=None
    return dict(scientific=safe(scientific),rng_before=before,rng_after=after,
                raw_wall_seconds=elapsed,instrumentation_seconds=instrumentation,
                adjusted_wall_seconds=elapsed-instrumentation,forward_seconds=forward_seconds,
                native_epoch_seconds=history["timing_epoch_seconds"],
                native_optimization_seconds=history["timing_optimization_seconds"],
                before_memory=start_memory,after_memory=end_memory)


def pair(impl,device,dtype,config,fix,cfg,epochs,real,order):
    result={variant:arm(impl[variant],device,dtype,config,fix,cfg,epochs,real) for variant in order}
    a,b=result["predecessor"],result["corrected"]
    eq={k:a["scientific"][k]==b["scientific"][k] for k in a["scientific"]}
    assert all(eq.values()),(str(dtype),config[0],eq)
    assert a["rng_before"]==b["rng_before"] and a["rng_after"]==b["rng_after"]
    return dict(order=order,scientific_equal=eq,**result)


def dtype_comparison(a,b):
    # FP32 relative to explicit FP64, same device/seed and data order.
    result=[]
    for sa,sb,fa,fb in zip(a["steps"],b["steps"],a["forwards"],b["forwards"]):
        entries={}
        for key in ("gradients","master","effective"):
            entries[key]=[]
            for u,v in zip(sa[key],sb[key]):
                x=np.asarray(u["values"],dtype=float); y=np.asarray(v["values"],dtype=float)
                d=x-y;n=np.linalg.norm(y.ravel())
                entry=dict(max_abs=float(np.max(np.abs(d))),
                           relative_l2=float(np.linalg.norm(d.ravel())/n) if n else None)
                if key=="effective":
                    entry["code_mismatches"]=int(np.count_nonzero(np.rint(x*127)!=np.rint(y*127)))
                entries[key].append(entry)
        entries["hidden_spike_mismatches"]=int(np.count_nonzero(
            np.asarray(fa["hidden_spikes"])!=np.asarray(fb["hidden_spikes"])))
        result.append(entries)
    return result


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
        gpu_before=gpu_status() if device.type=="cuda" else None,synthetic={},real={},errors=[])
    def save():
        tmp=p.output.with_suffix(p.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(p.output)
    try:
        impl=implementations()
        cfg=SimpleNamespace(batch=4,steps=64,hidden=12,seed=42)
        fix=fixture(cfg)
        for config in MODES:
            name=config[0]; row={}; report["synthetic"][name]=row
            for dtype in (torch.float32,torch.float64):
                print(f"{name} {dtype}: three matched native updates",flush=True)
                row[str(dtype)]=pair(impl,device,dtype,config,fix,cfg,3,False,("predecessor","corrected"))
                save()
            row["fp32_vs_fp64"]=dtype_comparison(row["torch.float32"]["corrected"]["scientific"],
                                                row["torch.float64"]["corrected"]["scientific"])
            save()
        if p.trusted_encoded:
            with tempfile.TemporaryDirectory(prefix="rsnn_p3_integrity_",dir=p.output.parent) as tmp:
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
            for config in MODES:
                rows=[]; row=dict(input=sha(x),labels=sha(y),pairs=rows)
                report["real"][config[0]]=row
                for i in range(p.repeats+1):
                    order=("predecessor","corrected") if i%2 else ("corrected","predecessor")
                    print(f"{config[0]} pair {i}/{p.repeats} (0 warmup)",flush=True)
                    r=pair(impl,device,torch.float32,config,fix,cfg,1,True,order)
                    rows.append(dict(index=i,warmup=i==0,**r));save()
                row["median_seconds"]={variant:{
                    k:statistics.median(r[variant][k] for r in rows[1:])
                    for k in ("raw_wall_seconds","adjusted_wall_seconds","forward_seconds")}
                    for variant in impl}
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
