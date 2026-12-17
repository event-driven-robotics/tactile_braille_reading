#!/usr/bin/env python3
"""P2g.1: actual unchanged L0 train() on a verified train/validation-only FP32 dataset.
Never invoke standalone/HPO entry points that evaluate held-out features.
One device/mode per process; no automatic OOM fallback or shortened workload.
"""
import argparse
import gc
import hashlib
import importlib
import json
import pickle
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

from rsnn_noise_probe import L0, git, safe, sha, rng, sync
from rsnn_noise_replay import ForbiddenTest
from rsnn_data_impact_probe import capture_legacy
from rsnn_learning_precision_probe import build
from utils.neuron_models import quantize_weight

TRAIN=importlib.import_module("utils.train_snn")
KNOWN_HASH="cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02"
LETTERS=list("GHIJKL")
MODES=("bptt_linear","bptt_exponential","bellec","frenkel")

def file_hash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def memory(device):
    info={}
    if device.type=="cuda":
        sync(device)
        free,total=torch.cuda.mem_get_info(device)
        info=dict(allocated=torch.cuda.memory_allocated(device),
                  reserved=torch.cuda.memory_reserved(device),
                  peak_allocated=torch.cuda.max_memory_allocated(device),
                  peak_reserved=torch.cuda.max_memory_reserved(device),
                  device_free=free,device_total=total)
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmRSS:","VmHWM:")):
                k,v=line.split(":",1); info[k+"_bytes"]=int(v.split()[0])*1024
    except OSError: pass
    return info

def gpu_status():
    try:
        return subprocess.check_output(["nvidia-smi","--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw",
                                        "--format=csv"],text=True,timeout=10).strip()
    except Exception as e: return f"unavailable: {type(e).__name__}: {e}"

def dataset(path,folder,chunk):
    start=time.perf_counter()
    checksum=file_hash(path)
    if checksum!=KNOWN_HASH:
        raise ValueError(f"Dataset differs from measured P2e file: {checksum}")
    with path.open("rb") as f: raw=pickle.load(f)
    keys=("letter","taxel_data","fa_spikes","sa_spikes")
    if len({len(raw[k]) for k in keys})!=1: raise ValueError("Unequal source lengths")
    labels=raw["letter"]
    ids=np.array([i for i,l in enumerate(labels) if l in LETTERS],dtype=np.int64)
    yy=[LETTERS.index(labels[i]) for i in ids]
    tr,rest,_,yr=train_test_split(ids,yy,test_size=.30,shuffle=True,stratify=yy,random_state=42)
    va,_,_,_=train_test_split(rest,yr,test_size=1/3,shuffle=True,stratify=yr,random_state=42)
    if (len(tr),len(va))!=(840,240) or set(tr)&set(va):
        raise ValueError("Unexpected declared split")
    result={}; meta={}
    for name,membership,expected in (("train",tr,856719),("validation",va,241783)):
        x=torch.empty((len(membership),3700,24),dtype=torch.float32)
        y=torch.empty(len(membership),dtype=torch.long)
        for offset in range(0,len(membership),chunk):
            block=membership[offset:offset+chunk]
            subset={k:[raw[k][int(i)] for i in block] for k in keys}
            temp=folder/"selected_records.pkl"
            with temp.open("wb") as f: pickle.dump(subset,f)
            cfg=dict(max_time=3700,time_bin_size=1,encoding_type="mechanoreceptor",
                     selected_channels=list(range(12)),dtype_torch=torch.float32,
                     validation=True,debug=False,split_seed=42)
            observed=capture_legacy(temp,cfg,LETTERS)
            bx=torch.from_numpy(observed["x"])
            by=torch.tensor(observed["y"],dtype=torch.long)
            if tuple(bx.shape)!=(len(block),3700,24) or bx.dtype!=torch.float32:
                raise RuntimeError(f"Unexpected legacy input shape/dtype: {bx.shape}/{bx.dtype}")
            if by.tolist()!=[LETTERS.index(labels[int(i)]) for i in block]:
                raise RuntimeError("Legacy labels differ")
            x[offset:offset+len(block)].copy_(bx); y[offset:offset+len(block)].copy_(by)
        occupied=int(x.sum(dtype=torch.float64))
        if occupied!=expected: raise RuntimeError(f"{name}: {occupied} != P2e {expected}")
        result[name]=TensorDataset(x,y)
        meta[name]=dict(count=len(membership),source_row_ids=membership.tolist(),
                        ordered_membership_hash=hashlib.sha256(membership.tobytes()).hexdigest(),
                        input_sha256=sha(x),labels_sha256=sha(y),shape=list(x.shape),
                        occupied_bins=occupied,class_counts=torch.bincount(y,minlength=6).tolist())
    return result,dict(file=path.name,sha256=checksum,split_seed=42,letters=LETTERS,
                       semantics="L0 shifted FA/SA, not corrected zero-based inputs",
                       splits=meta,load_seconds=time.perf_counter()-start)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--trusted-encoded",type=Path,required=True)
    a.add_argument("--device",default="cpu"); a.add_argument("--mode",choices=MODES,required=True)
    a.add_argument("--epochs",type=int,default=2); a.add_argument("--threads",type=int,default=2)
    a.add_argument("--chunk",type=int,default=16); a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    if min(p.epochs,p.threads,p.chunk)<1: a.error("positive sizes required")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           ":(exclude)scripts/research/**"): a.error("Production differs from L0")
    if git("status","--porcelain"): a.error("Use a clean checkout")
    device=torch.device(p.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        a.error("Unavailable device; no fallback")
    torch.set_num_threads(p.threads); torch.set_default_dtype(torch.float32)
    torch.manual_seed(42)
    p.output.parent.mkdir(parents=True,exist_ok=True)
    with p.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
        harness_sha256=file_hash(Path(__file__)),
        imported_harness_sha256={s:file_hash(Path(__file__).parent/s) for s in
           ("rsnn_noise_probe.py","rsnn_noise_replay.py","rsnn_data_impact_probe.py",
            "rsnn_index_probe.py","rsnn_learning_precision_probe.py")},
        args={**vars(p),"output":str(p.output),"trusted_encoded":str(p.trusted_encoded)},
        python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
        platform=platform.platform(),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        gpu_before=gpu_status() if device.type=="cuda" else None,epochs=[],errors=[])
    def save():
        tmp=p.output.with_suffix(p.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(p.output)
    try:
        with tempfile.TemporaryDirectory(prefix="rsnn_p2g_",dir=p.output.parent) as tmp:
            ds,meta=dataset(p.trusted_encoded,Path(tmp),p.chunk)
        report["dataset"]=meta; save()
        cfg=SimpleNamespace(batch=128,steps=3700,hidden=12,seed=42)
        g=torch.Generator(device="cpu").manual_seed(42)
        weights=[torch.randn((12,24),generator=g,dtype=torch.float64)/24**.5,
                 torch.randn((12,12),generator=g,dtype=torch.float64)*.02/12**.5,
                 torch.randn((6,12),generator=g,dtype=torch.float64)/12**.5]
        # build consumes only weight fixture; dummy input/target not used in training.
        dummy=(torch.zeros((1,1,24)),torch.zeros(1,dtype=torch.long),weights)
        mode="bptt" if p.mode.startswith("bptt") else p.mode
        layers,w,params,_,_,unused_opt=build(device,torch.float32,mode,p.mode=="bptt_linear",dummy,cfg)
        del unused_opt
        params.update(batch_size=128,epochs=p.epochs,learning_rate=.07944159,letters=LETTERS,
                      reg_spikes=.0015,reg_neurons=.01,debug=False,early_stop_epochs=0,
                      train_eval_interval=0,evaluation_metric="expected_accuracy",
                      random_tie_breaking=True,strict_training=True,weight_telemetry=True)
        report["params"]={k:str(v) if isinstance(v,(torch.device,torch.dtype)) else v for k,v in params.items()}
        report["initial_master"]=[sha(t) for t in w]
        report["initial_effective"]=[sha(quantize_weight(t,8)) for t in w]
        torch.manual_seed(42); gc.collect()
        if device.type=="cuda":
            torch.cuda.empty_cache(); sync(device); torch.cuda.reset_peak_memory_stats(device)
        report["before_train_memory"]=memory(device); report["rng_before_train"]=rng(device)
        history={}
        def epoch_callback(metrics):
            sync(device)
            report["epochs"].append(dict(metrics=metrics,memory=memory(device),
              rng=rng(device),master_hashes=[sha(t) for t in w],
              effective_hashes=[sha(quantize_weight(t,8)) for t in w]))
            report["metric_history"]=history
            save()
            if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
        save()
        sync(device); start=time.perf_counter()
        # Native L0 train incl graph-enabled e-prop. No per-step wrappers,
        # no altered DataLoader, no no_grad correction, no test-set access.
        loss,acc,selected=TRAIN.train(params,ds["train"],layers,dataset_test=ForbiddenTest(),
                dataset_validation=ds["validation"],metric_history=history,epoch_callback=epoch_callback)
        sync(device)
        report["elapsed_train_seconds"]=time.perf_counter()-start
        report.update(loss=loss,accuracy=acc,metric_history=history,
                      final_master=[sha(t) for t in w],
                      final_finite=[bool(torch.isfinite(t).all()) for t in w],
                      selected_master=[sha(selected[0].ff_weights),sha(selected[0].rec_weights),sha(selected[1].ff_weights)],
                      rng_after_train=rng(device),after_train_memory=memory(device))
        if len(loss)!=p.epochs or len(report["epochs"])!=p.epochs:
            raise RuntimeError("Unexpected number of completed epochs")
        report["status"]="COMPLETE"
    except Exception:
        report["status"]="ERROR"
        report["errors"].append(traceback.format_exc())
        report["failure_memory"]=memory(device)
    finally:
        report["gpu_after"]=gpu_status() if device.type=="cuda" else None
        save()
    return int(report["status"]!="COMPLETE")

if __name__=="__main__":
    raise SystemExit(main())
