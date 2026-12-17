#!/usr/bin/env python3
"""P2d/A23: isolate checkpoint-copy RNG in actual multi-epoch e-prop training."""
import argparse
import gc
import hashlib
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from rsnn_noise_probe import L0, DT, git, safe, rng, sha, fixture
from rsnn_eprop_train_probe import run_case, train_module, layer_weights

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu"); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.threads<1: p.error("positive threads required")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           *[":(exclude)scripts/research/"+s for s in ("rsnn_legacy_probe.py","rsnn_noise_probe.py",
              "rsnn_noise_replay.py","rsnn_dynamics_probe.py","rsnn_eprop_probe.py",
              "rsnn_eprop_paper_probe.py","rsnn_eprop_train_probe.py","rsnn_eprop_copy_rng_probe.py")]):
        p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    device=torch.device(a.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        p.error("Unavailable device; no fallback")
    torch.set_num_threads(a.threads); torch.set_default_dtype(DT)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    fix=fixture(SimpleNamespace(batch=7,steps=64,hidden=12,seed=a.seed))
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                imported_harness_sha256={s:hashlib.sha256((Path(__file__).parent/s).read_bytes()).hexdigest()
                    for s in ("rsnn_noise_probe.py","rsnn_noise_replay.py","rsnn_eprop_probe.py","rsnn_eprop_train_probe.py")},
                args={**vars(a),"output":str(a.output)},python=sys.version,torch=str(torch.__version__),
                fixture=dict(input_sha256=sha(fix[0]),labels_sha256=sha(fix[1]),initial_sha256=[sha(t) for t in fix[2]]),
                cases={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,separators=(",",":"))+"\n")
        tmp.replace(a.output)
    original=train_module.copy_layers
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=="cuda" else []
    for mode in ("bellec","frenkel"):
        for isolate in (False,True):
            name=mode+("_isolated" if isolate else "_legacy")
            copies=[]
            def observed_copy(layers):
                before=rng(device)
                if isolate:
                    with torch.random.fork_rng(devices=devices):
                        copied=original(layers)
                        inside=rng(device)
                else:
                    copied=original(layers)
                    inside=rng(device)
                copies.append(dict(before=before,inside=inside,after=rng(device),
                    source=[sha(t) for t in layer_weights(layers)],copied=[sha(t) for t in layer_weights(copied)]))
                return copied
            print(name,flush=True)
            try:
                with patch.object(train_module,"copy_layers",new=observed_copy):
                    result=run_case(a,device,mode,None,False,fix)
                result["copies"]=copies
                report["cases"][name]=result
            except Exception:
                report["errors"].append(dict(case=name,traceback=traceback.format_exc(),copies=copies))
            gc.collect()
            if device.type=="cuda": torch.cuda.empty_cache()
            save()
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
