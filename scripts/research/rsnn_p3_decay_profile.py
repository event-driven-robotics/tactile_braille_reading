#!/usr/bin/env python3
"""P3 D09: same full-duration phase protocol, isolated corrected neuron code."""
import argparse
import gc
import json
import statistics
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
import torch

from rsnn_realistic_profile import dataset, file_hash, memory, gpu_status, MODES
from rsnn_noise_probe import L0, git, safe, sha, sync, rng, update
from rsnn_learning_precision_probe import build

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--trusted-encoded",type=Path,required=True)
    a.add_argument("--mode",choices=("bptt_linear","bptt_exponential"),required=True)
    a.add_argument("--device",default="cpu"); a.add_argument("--output",type=Path,required=True)
    a.add_argument("--repeats",type=int,default=3); a.add_argument("--profile-steps",type=int,default=256)
    p=a.parse_args()
    if p.repeats<1 or not 1<=p.profile_steps<=3700: a.error("invalid size")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",":(exclude)scripts/research/**",":(exclude)utils/neuron_models.py",":(exclude)scripts/tests/test_saturating_linear_decay.py"):
        a.error("Unexpected production difference beyond D09")
    if git("rev-parse","HEAD:utils/neuron_models.py") != "10936b9404b9c3a2cd1d21e21f5749437c35286a":
        a.error("Expected isolated D09 neuron implementation")
    if git("status","--porcelain"): a.error("Use a clean checkout")
    device=torch.device(p.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        a.error("Unavailable device; no fallback")
    torch.set_num_threads(2); torch.set_default_dtype(torch.float32)
    p.output.parent.mkdir(parents=True,exist_ok=True)
    with p.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",correction="D09",legacy=L0,head=git("rev-parse","HEAD"),
        harness_sha256=file_hash(Path(__file__)),
        imported_harness_sha256={s:file_hash(Path(__file__).parent/s) for s in
           ("rsnn_realistic_profile.py","rsnn_noise_probe.py","rsnn_learning_precision_probe.py",
            "rsnn_data_impact_probe.py","rsnn_index_probe.py","rsnn_noise_replay.py")},
        args={**vars(p),"output":str(p.output),"trusted_encoded":str(p.trusted_encoded)},
        torch=str(torch.__version__),tf32=torch.backends.cuda.matmul.allow_tf32,
        matmul_precision=torch.get_float32_matmul_precision(),gpu_before=gpu_status() if device.type=="cuda" else None,
        trials=[],errors=[])
    def save():
        tmp=p.output.with_suffix(p.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(p.output)
    try:
        with tempfile.TemporaryDirectory(prefix="rsnn_p2g_phase_",dir=p.output.parent) as tmp:
            ds,meta=dataset(p.trusted_encoded,Path(tmp),16)
        # Fixed ordered first 128 training records, not shuffled full epoch.
        x=ds["train"].tensors[0][:128].clone(); y=ds["train"].tensors[1][:128].clone()
        report["batch"]=dict(source_row_ids=meta["splits"]["train"]["source_row_ids"][:128],
            input_sha256=sha(x),labels_sha256=sha(y),dataset_sha256=meta["sha256"])
        del ds
        g=torch.Generator(device="cpu").manual_seed(42)
        weights=[torch.randn((12,24),generator=g,dtype=torch.float64)/24**.5,
                 torch.randn((12,12),generator=g,dtype=torch.float64)*.02/12**.5,
                 torch.randn((6,12),generator=g,dtype=torch.float64)/12**.5]
        mode="bptt" if p.mode.startswith("bptt") else p.mode
        def fresh(steps):
            cfg=SimpleNamespace(batch=128,steps=steps,hidden=12,seed=42)
            torch.manual_seed(42)
            obj=build(device,torch.float32,mode,p.mode=="bptt_linear",(x[:,:steps].contiguous(),y,weights),cfg)
            torch.manual_seed(42)
            sync(device)
            if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
            return obj
        def one(steps,profile=False):
            obj=fresh(steps)
            initial=[sha(t) for t in obj[1]]
            if profile:
                acts=[torch.profiler.ProfilerActivity.CPU]
                if device.type=="cuda": acts.append(torch.profiler.ProfilerActivity.CUDA)
                with torch.profiler.profile(activities=acts,record_shapes=False,profile_memory=False) as prof:
                    timing,loss,out,recs=update(obj,device,mode)
                events=[dict(name=e.key,count=e.count,cpu_total_us=e.cpu_time_total,
                    self_cpu_us=e.self_cpu_time_total,device_total_us=getattr(e,"device_time_total",None))
                    for e in prof.key_averages()]
            else:
                timing,loss,out,recs=update(obj,device,mode); events=None
            row=dict(steps=steps,timing=timing,loss=float(loss.detach()),initial=initial,
                output=sha(out),traces=[sha(t) for t in recs],
                gradients=[sha(t.grad) for t in obj[1]],master=[sha(t) for t in obj[1]],
                finite=all(bool(torch.isfinite(t).all()) and bool(torch.isfinite(t.grad).all()) for t in obj[1]),
                rng=rng(device),memory=memory(device),events=events)
            for t in obj[1]: t.grad=None
            return row
        # Warmup on fresh state, then independent updates from identical masters.
        report["warmup"]=one(3700); gc.collect(); save()
        for i in range(p.repeats):
            print(f"{p.mode} full batch repeat {i+1}/{p.repeats}",flush=True)
            row=one(3700); report["trials"].append(row); gc.collect(); save()
            if not row["finite"]: raise FloatingPointError("Nonfinite full-batch result")
        report["median_seconds"]={k:statistics.median(r["timing"][k] for r in report["trials"])
            for k in ("forward","gradient","optimizer","total")}
        # Profile shorter prefix only, to bound profiler memory and event volume.
        # Compare matched unprofiled prefix to profiled prefix, not to full-duration timing.
        report["prefix_unprofiled"]=one(p.profile_steps); gc.collect(); save()
        report["prefix_profiled"]=one(p.profile_steps,True)
        report["status"]="COMPLETE"
    except Exception:
        report["status"]="ERROR"; report["errors"].append(traceback.format_exc())
    finally:
        report["gpu_after"]=gpu_status() if device.type=="cuda" else None
        save()
    return int(report["status"]!="COMPLETE")
if __name__=="__main__":
    raise SystemExit(main())
