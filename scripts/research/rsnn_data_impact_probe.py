#!/usr/bin/env python3
"""P2e: trusted local train/validation input impact and raw-source metadata only.
No real held-out feature inspection, training, data rewrites or production edits.
"""
import argparse
import hashlib
import json
import pickle
import sys
import tempfile
import time
import traceback
from collections import Counter
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from rsnn_noise_probe import L0, git, safe
from rsnn_index_probe import digest
from utils import data_loader

class CapturedBeforeSplit(Exception):
    pass

def capture_legacy(path,p,letters):
    captured={}
    def capture(x,y,*args,**kwargs):
        captured["x"]=x.numpy().copy()
        captured["y"]=y.tolist()
        raise CapturedBeforeSplit()
    with patch.object(data_loader,"train_test_split",new=capture):
        try:
            data_loader.load_and_extract(p,str(path),letters)
        except CapturedBeforeSplit:
            pass
    if not captured: raise RuntimeError("Pre-split tensor not captured")
    return captured

def raster(rows,T,dt,base,policy):
    # Independent scatter into grouped FA/SA feature order.
    N=round(T/dt+.5) if policy=="legacy_grid" else (T+dt-1)//dt
    x=np.zeros((N,24),dtype=bool)
    stats=Counter()
    for s,stream in enumerate(rows):
        a=np.asarray(stream)
        if a.size==0: continue
        if a.ndim!=2 or a.shape[1]!=2: raise ValueError(f"Bad event shape {a.shape}")
        for t,raw_id in a:
            stats["raw_rows"]+=1
            if not np.isfinite(t) or not np.isfinite(raw_id) or raw_id!=int(raw_id):
                raise ValueError("Nonfinite or fractional event in source")
            ch=int(raw_id)-base
            if not 0<=ch<12:
                stats["channel_rejected"]+=1; continue
            if policy=="legacy_grid":
                # L0 truncates seconds*1000 to integer ms, then nearest-even.
                k=int(round(int(t*1000)/dt))
                if k>=T//dt:
                    stats["time_rejected"]+=1; continue
                if k<0: stats["negative_wrap"]+=1
                if k < -N: raise ValueError("L0 negative index out of bounds")
            else:
                ms=Decimal(str(float(t)))*1000
                if ms<0 or ms>=T:
                    stats["time_rejected"]+=1; continue
                k=int((ms/Decimal(dt)).to_integral_value(rounding=ROUND_FLOOR))
            j=s*12+ch
            if x[k,j]: stats["collisions"]+=1
            x[k,j]=True
            stats["accepted_rows"]+=1
    stats["occupied_bins"]=int(x.sum())
    return x,stats

def accumulate(acc,key,x,stats,steps):
    d=acc.setdefault(key,dict(stats=Counter(),features=np.zeros(24,dtype=np.int64),
                               simulated_features=np.zeros(24,dtype=np.int64)))
    d["stats"].update(stats)
    d["features"]+=x.sum(axis=0)
    d["simulated_features"]+=x[:steps].sum(axis=0)

def run_impact(path,letters,seed,T,dt,chunk,folder):
    with path.open("rb") as f: p=pickle.load(f)
    if not isinstance(p,dict): raise ValueError("Expected trusted mechanoreceptor dict")
    keys=("letter","taxel_data","fa_spikes","sa_spikes")
    if len({len(p[k]) for k in keys})!=1: raise ValueError("Unequal per-trial lengths")
    labels=p["letter"]
    ids=np.array([i for i,l in enumerate(labels) if l in letters])
    y=[letters.index(labels[i]) for i in ids]
    tr,rem,_,yr=train_test_split(ids,y,test_size=.30,shuffle=True,stratify=y,random_state=seed)
    va,_,_,_=train_test_split(rem,yr,test_size=1/3,shuffle=True,stratify=yr,random_state=seed)
    steps=(T+dt-1)//dt
    report=dict(file=path.name,sha256=digest(path),file_bytes=path.stat().st_size,
                mtime_ns=path.stat().st_mtime_ns,letters=letters,seed=seed,
                max_time_ms=T,bin_ms=dt,steps=steps,filtered_count=len(ids),
                scope="declared split train/validation only, historical membership not verified",
                splits={})
    for name,membership in (("train",tr),("validation",va)):
        acc={}; diffs=Counter(); legacy_seconds=0.
        for start in range(0,len(membership),chunk):
            block=membership[start:start+chunk]
            subset={k:[p[k][int(i)] for i in block] for k in keys}
            for data in subset["taxel_data"]:
                if np.asarray(data).ndim!=2 or np.asarray(data).shape[1]!=12:
                    raise ValueError("Expected 12 taxels")
            temp=folder/"selected_records.pkl"
            with temp.open("wb") as f: pickle.dump(subset,f)
            cfg=dict(max_time=T,time_bin_size=dt,encoding_type="mechanoreceptor",
                     selected_channels=list(range(12)),dtype_torch=torch.float64,
                     validation=True,debug=False,split_seed=seed)
            t0=time.perf_counter()
            captured=capture_legacy(temp,cfg,letters)
            legacy_seconds+=time.perf_counter()-t0
            actual=captured["x"]
            if captured["y"]!=[letters.index(x) for x in subset["letter"]]:
                raise RuntimeError("Legacy labels differ")
            for j in range(len(block)):
                rows=[subset[k][j] for k in ("fa_spikes","sa_spikes")]
                old,so=raster(rows,T,dt,1,"legacy_grid")
                index,si=raster(rows,T,dt,0,"legacy_grid")
                floor,sf=raster(rows,T,dt,0,"floor")
                if not np.array_equal(old,actual[j]):
                    raise RuntimeError("Independent L0 raster differs from actual loader")
                accumulate(acc,"legacy",old,so,steps)
                accumulate(acc,"index_only",index,si,steps)
                accumulate(acc,"index_and_floor_candidate",floor,sf,steps)
                diffs["index_only_coordinate_changes"]+=int(np.count_nonzero(old[:steps]!=index[:steps]))
                diffs["floor_additional_coordinate_changes"]+=int(np.count_nonzero(index[:steps]!=floor))
                diffs["total_coordinate_changes"]+=int(np.count_nonzero(old[:steps]!=floor))
                diffs["samples_changed_index_only"]+=int(not np.array_equal(old[:steps],index[:steps]))
                diffs["samples_changed_floor_additional"]+=int(not np.array_equal(index[:steps],floor))
                # After explicitly remapping the legacy columns back, test retained physical events.
                restored=np.zeros_like(old)
                restored[:,1:12]=old[:,:11]; restored[:,13:24]=old[:,12:23]
                diffs["retained_physical_coordinate_changes"]+=int(np.count_nonzero(restored[:steps,1:12]!=index[:steps,1:12]))
                diffs["retained_physical_coordinate_changes"]+=int(np.count_nonzero(restored[:steps,13:24]!=index[:steps,13:24]))
                diffs["taxel0_simulated_occupied_bins"]+=int(index[:steps,[0,12]].sum())
            print(f"{name}: {min(start+chunk,len(membership))}/{len(membership)}",flush=True)
        report["splits"][name]=dict(count=len(membership),legacy_actual_matches=len(membership),
            legacy_loader_seconds=legacy_seconds,differences=dict(diffs),
            arms={k:dict(stats=dict(v["stats"]),features=v["features"].tolist(),
                         simulated_features=v["simulated_features"].tolist()) for k,v in acc.items()})
    return report

def raw_metadata(paths,encoded):
    # Trusted local raw pickles only: no feature/timestamp values read, no re-encoding.
    records=[]; totals=Counter()
    for path in paths:
        with path.open("rb") as f: p=pickle.load(f)
        if not isinstance(p,(dict,pd.DataFrame)): raise ValueError("Unexpected raw schema")
        counts=Counter(str(l) for l in p["letter"])
        totals.update(counts)
        records.append(dict(name=path.name,sha256=digest(path),file_bytes=path.stat().st_size,
                            keys=[str(k) for k in p.keys()],label_counts=dict(counts),
                            trial_count=sum(counts.values())))
    with encoded.open("rb") as f: p=pickle.load(f)
    ec=Counter(str(l) for l in p["letter"])
    return dict(raw_files=records,combined_raw_label_counts=dict(totals),
                encoded_label_counts=dict(ec),counts_equal=totals==ec,
                limitation="Counts and hashes do not establish original trial-to-source mapping or independent acquisition group. No raw sensor values inspected.")

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--trusted-encoded",type=Path,required=True)
    a.add_argument("--trusted-raw",type=Path,nargs="+",default=[])
    a.add_argument("--letters",nargs="+",default=list("GHIJKL"))
    a.add_argument("--split-seed",type=int,default=42)
    a.add_argument("--max-time-ms",type=int,default=3700)
    a.add_argument("--bin-ms",type=int,default=1)
    a.add_argument("--chunk",type=int,default=16)
    a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    if min(p.max_time_ms,p.bin_ms,p.chunk)<1 or len(set(p.letters))!=len(p.letters):
        a.error("Positive sizes and unique letters required")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           *[":(exclude)scripts/research/"+s for s in ("rsnn_legacy_probe.py","rsnn_noise_probe.py",
              "rsnn_noise_replay.py","rsnn_dynamics_probe.py","rsnn_eprop_probe.py",
              "rsnn_eprop_paper_probe.py","rsnn_eprop_train_probe.py","rsnn_eprop_copy_rng_probe.py",
              "rsnn_data_probe.py","rsnn_index_probe.py","rsnn_data_impact_probe.py")]):
        a.error("Production differs from L0")
    if git("status","--porcelain"): a.error("Use a clean checkout")
    torch.set_num_threads(2)
    p.output.parent.mkdir(parents=True,exist_ok=True)
    with p.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=digest(Path(__file__)),python=sys.version,torch=str(torch.__version__),
                numpy=np.__version__,pandas=pd.__version__,cases={},errors=[])
    def save():
        tmp=p.output.with_suffix(p.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(p.output)
    def case(name,fn):
        try: report["cases"][name]=fn()
        except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
        save()
    with tempfile.TemporaryDirectory(prefix="rsnn_p2e_impact_",dir=p.output.parent) as tmp:
        case("impact",lambda:run_impact(p.trusted_encoded,p.letters,p.split_seed,p.max_time_ms,p.bin_ms,p.chunk,Path(tmp)))
    if p.trusted_raw:
        case("raw_metadata",lambda:raw_metadata(p.trusted_raw,p.trusted_encoded))
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
