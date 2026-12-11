#!/usr/bin/env python3
"""P2e synthetic encoder/loader compatibility, boundaries and split diagnostics."""
import argparse
import copy
import hashlib
import json
import math
import pickle
import platform
import sys
import tempfile
import time
import traceback
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_EVEN
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rsnn_noise_probe import L0, git, safe, sha
from utils.data_loader import load_and_extract
from utils.nni_event_transform import EncodingConfig, encode_mechanoreceptor, encode_sigma_delta

LETTERS=["C","A","B"]
N=60
LABELS=["A","B","C"]*20
CHANNELS=3

def json_params(p):
    return {k:str(v) if isinstance(v,torch.dtype) else v for k,v in p.items()}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def payload(encoding,rows,base=1):
    # Rows are (milliseconds, physical taxel, polarity/stream).
    if encoding=="mechanoreceptor":
        streams=[np.array([[ms/1000.,ch+base] for ms,ch,k in rows if k==s],
                          dtype=float).reshape(-1,2) for s in (0,1)]
        return dict(letter=list(LABELS),taxel_data=[np.zeros((1,CHANNELS)) for _ in LABELS],
                    fa_spikes=[streams[0].copy() for _ in LABELS],
                    sa_spikes=[streams[1].copy() for _ in LABELS])
    events=[[[ms/1000. for ms,ch,k in rows if ch==j and k==s]
             for s in (0,1)] for j in range(CHANNELS)]
    return dict(letter=list(LABELS),events=[copy.deepcopy(events) for _ in LABELS])

def candidate(rows,encoding,T,dt,selected,method):
    # Independent candidate, explicit physical IDs; neither bin policy approved.
    taxels=list(range(CHANNELS)) if selected is None else selected
    n=(T+dt-1)//dt
    if len(set(taxels))!=len(taxels) or any(t<0 or t>=CHANNELS for t in taxels):
        return dict(status="invalid_selection")
    occupied=set(); rejected=[]; collisions=0
    for ms,ch,s in rows:
        if not math.isfinite(ms) or not 0<=ch<CHANNELS or ch!=int(ch) or s not in (0,1):
            rejected.append(dict(event=[ms,ch,s],reason="invalid_event")); continue
        if ms<0 or ms>=T:
            rejected.append(dict(event=[ms,ch,s],reason="outside_window")); continue
        if ch not in taxels: continue
        b=int((Decimal(str(ms))/Decimal(dt)).to_integral_value(
            rounding=ROUND_FLOOR if method=="floor" else ROUND_HALF_EVEN))
        if not 0<=b<n:
            rejected.append(dict(event=[ms,ch,s],reason="outside_grid")); continue
        j=taxels.index(ch)
        column=j+s*len(taxels) if encoding=="mechanoreceptor" else 2*j+s
        coord=(b,column)
        if coord in occupied: collisions+=1
        occupied.add(coord)
    return dict(status="ok",shape=[n,2*len(taxels)],coords=[list(x) for x in sorted(occupied)],
                rejected=rejected,collisions=collisions)

def params(encoding,T,dt,selected,validation=True,seed=42):
    return dict(max_time=T,time_bin_size=dt,encoding_type=encoding,
                selected_channels=selected,dtype_torch=torch.float64,validation=validation,
                debug=False,split_seed=seed,delayed_output=3)

def write(path,p):
    with path.open("wb") as f: pickle.dump(p,f)

def observe(path,p,letters=LETTERS,identical=True):
    cfg=copy.deepcopy(p)
    start=time.perf_counter()
    try:
        train,val,test,labels=load_and_extract(cfg,str(path),letters)
    except Exception as e:
        return dict(status="exception",type=type(e).__name__,message=str(e),
                    elapsed_seconds=time.perf_counter()-start,params=json_params(cfg))
    elapsed=time.perf_counter()-start
    splits={}
    for name,ds in (("train",train),("validation",val),("synthetic_test",test)):
        if ds is None: splits[name]=None; continue
        x,y=ds.tensors
        splits[name]=dict(shape=list(x.shape),dtype=str(x.dtype),labels=y.tolist(),
                          label_counts=torch.bincount(y,minlength=len(letters)).tolist(),
                          hash=sha(x),labels_hash=sha(y),spike_count=int(x.sum()),
                          first_coords=torch.nonzero(x[0],as_tuple=False).tolist(),
                          all_rows_identical=bool(torch.equal(x,x[:1].expand_as(x))) if identical else None)
    return dict(status="ok",elapsed_seconds=elapsed,params=json_params(cfg),labels=labels.tolist(),splits=splits)

def boundary_cases(folder):
    cases=[]
    def run(name,enc,T,dt,rows,base=1,selected=None,modify=None):
        data=payload(enc,rows,base)
        if modify: modify(data)
        path=folder/"fixture.pkl"; write(path,data)
        p=params(enc,T,dt,selected)
        if name=="unknown_encoding": p["encoding_type"]="unknown"
        obs=observe(path,p)
        expected={m:candidate(rows,enc,T,dt,selected,m) for m in ("floor","nearest_even")} if modify is None else None
        if expected and obs["status"]=="ok":
            for value in expected.values():
                if value["status"]=="ok":
                    observed=obs["splits"]["train"]
                    value["coords_equal"]=value["coords"]==observed["first_coords"]
                    value["shape_equal"]=value["shape"]==observed["shape"][1:]
        cases.append(dict(name=name,encoding=enc,max_time=T,bin_ms=dt,channel_base=base,
                          selected=selected,rows=rows,fixture_sha256=digest(path),
                          observed=obs,candidates=expected))
    for enc in ("mechanoreceptor","sigma-delta"):
        for T,dt in ((8,1),(9,1),(10,3),(3700,3),(3501,1)):
            rows=[(0.,0,0),(.49,0,0),(.51,0,0),(1.5,1,1),(2.5,2,0),
                  (float(T)-.1,2,1)]
            run("boundary",enc,T,dt,rows)
        for t in (-1.,-.1,8.,8.1,100.):
            run("outside_"+str(t),enc,8,1,[(t,0,0),(2.,1,1)])
        rows=[(1.,0,0),(2.,1,0),(3.,2,0),(4.,0,1),(5.,1,1),(6.,2,1)]
        for selected in ([2,0],[0,0],[-1],[3],[],None):
            run("selection",enc,8,1,rows,selected=selected)
        run("silent",enc,8,1,[])
    for base in (0,1):
        run("channel_base","mechanoreceptor",8,1,rows,base=base)
    run("empty_vector","mechanoreceptor",8,1,[],modify=lambda p:p.update(
        fa_spikes=[np.array([]) for _ in LABELS]))
    run("zip_truncation","mechanoreceptor",8,1,rows,modify=lambda p:p["sa_spikes"].pop())
    run("unknown_encoding","sigma-delta",8,1,rows)
    run("invalid_channel_id","mechanoreceptor",8,1,[(1.,-1,0),(2.,3,1)])
    run("fractional_channel_id","mechanoreceptor",8,1,[(1.,.5,0)])
    run("malformed_excluded","mechanoreceptor",8,1,rows,modify=lambda p:(
        p["letter"].__setitem__(0,"X"),p["fa_spikes"].__setitem__(0,np.array([]))))
    return cases

def producer_cases(folder):
    raw=folder/"raw.pkl"
    timestamps=np.array([0.,.01,.02,.03,.04])
    taxels=np.array([[0.,0.,0.],[255.,128.,64.],[128.,255.,128.],
                     [64.,128.,255.],[128.,64.,128.]])
    frame=pd.DataFrame(dict(letter=LABELS,taxel_data=[taxels.copy() for _ in LABELS],
                            timestamp=[timestamps.copy() for _ in LABELS]))
    frame.to_pickle(raw)
    result=[]
    for enc,fn,keys in (("mechanoreceptor",encode_mechanoreceptor,("fa_spikes","sa_spikes")),
                        ("sigma-delta",encode_sigma_delta,("ON_spikes","OFF_spikes"))):
        config=EncodingConfig(encoding_type=enc.replace("-","_"),data_path=folder,
                              data_files=(raw.name,),save_output=False)
        out,longest,shortest=fn(config,LETTERS,False)
        path=folder/(enc+".pkl"); write(path,out)
        p=params(enc,50,1,None)
        obs=observe(path,p)
        streams=[np.asarray(out[k][0]) for k in keys]
        rows=[(float(t)*1000,int(ch),s) for s,stream in enumerate(streams)
              for t,ch in stream.reshape(-1,2)]
        result.append(dict(encoding=enc,raw_sha256=digest(raw),encoded_sha256=digest(path),
                           keys=list(out),lengths={k:len(v) for k,v in out.items()},
                           duration=[longest,shortest],stream_shapes=[list(s.shape) for s in streams],
                           event_rows=[s.tolist() for s in streams],observed=obs,
                           candidates={m:candidate(rows,enc,50,1,None,m) for m in ("floor","nearest_even")}))
    # Real producer silent stream: no raw sensor change and no sustained positive signal.
    frame["taxel_data"]=[np.zeros_like(taxels) for _ in LABELS]
    frame.to_pickle(raw)
    cfg=EncodingConfig(encoding_type="mechanoreceptor",data_path=folder,data_files=(raw.name,))
    out,_,_=encode_mechanoreceptor(cfg,LETTERS,False)
    path=folder/"silent_producer.pkl"; write(path,out)
    result.append(dict(encoding="silent_mechanoreceptor",raw_sha256=digest(raw),
                       encoded_sha256=digest(path),stream_shapes=[list(out[k][0].shape) for k in ("fa_spikes","sa_spikes")],
                       observed=observe(path,params("mechanoreceptor",50,1,None))))
    return result

def split_cases(folder):
    result=[]
    for enc in ("mechanoreceptor","sigma-delta"):
        all_payloads=[payload(enc,[(b+.1,0,0) for b in range(6) if i & (1<<b)]) for i in range(1,N+1)]
        data={k:[p[k][i] for i,p in enumerate(all_payloads)] for k in all_payloads[0]}
        path=folder/"split.pkl"; write(path,data)
        for validation in (True,False):
            records=[]
            for seed,selected in ((42,[0,1,2]),(42,[0,1,2]),(43,[0,1,2]),(42,[2,0,1])):
                np.random.random(19); torch.rand(19)
                p=params(enc,8,1,selected,validation,seed)
                train,val,test,labels=load_and_extract(p,str(path),LETTERS)
                splits={}
                # Synthetic data only: recover unique source trial IDs from known binary code.
                id_col=selected.index(0)*(2 if enc=="sigma-delta" else 1)
                for name,ds in (("train",train),("validation",val),("synthetic_test",test)):
                    if ds is None: continue
                    x,y=ds.tensors
                    ids=(x[:,:6,id_col]*2**torch.arange(6)).sum(dim=1).long().tolist()
                    splits[name]=dict(ids=ids,labels=y.tolist(),input_hash=sha(x),
                        alignment=all(LETTERS[c]==LABELS[i-1] for i,c in zip(ids,y.tolist())),
                        group_ids=sorted(set((i-1)//10 for i in ids)),
                        label_counts=torch.bincount(y,minlength=3).tolist())
                ids=[i for v in splits.values() for i in v["ids"]]
                records.append(dict(seed=seed,selected=selected,params=json_params(p),splits=splits,
                                    full_disjoint_coverage=sorted(ids)==list(range(1,N+1))))
            result.append(dict(encoding=enc,validation=validation,fixture_sha256=digest(path),runs=records))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.threads<1: p.error("positive threads required")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           *[":(exclude)scripts/research/"+s for s in ("rsnn_legacy_probe.py","rsnn_noise_probe.py",
              "rsnn_noise_replay.py","rsnn_dynamics_probe.py","rsnn_eprop_probe.py",
              "rsnn_eprop_paper_probe.py","rsnn_eprop_train_probe.py","rsnn_eprop_copy_rng_probe.py",
              "rsnn_data_probe.py")]):
        p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    torch.set_num_threads(a.threads); torch.manual_seed(42); np.random.seed(42)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=digest(Path(__file__)),args={**vars(a),"output":str(a.output)},
                python=sys.version,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,
                platform=platform.platform(),cases={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(a.output)
    with tempfile.TemporaryDirectory(prefix="rsnn_p2e_",dir=a.output.parent) as tmp:
        folder=Path(tmp)
        for name,fn in (("boundary_schema",boundary_cases),("actual_producers",producer_cases),("split",split_cases)):
            print(name,flush=True)
            try: report["cases"][name]=fn(folder)
            except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
            save()
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
