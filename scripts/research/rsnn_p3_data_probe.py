#!/usr/bin/env python3
"""P3 data correction: exact P2e train/validation coordinate audit and paired D09 training.

Trusted audited local source only. The original L0 loader is imported from its
immutable git object in memory, solely to capture pre-split selected records.
No real held-out event rasterization or evaluation. No dataset writes except
private temporary selected-record subsets.
"""
import argparse
import gc
import hashlib
import importlib
import json
import pickle
import platform
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

from rsnn_noise_probe import L0, git, safe, sha, rng, sync
from rsnn_realistic_profile import file_hash, memory, gpu_status
from rsnn_data_impact_probe import raster
from rsnn_learning_precision_probe import build
from rsnn_noise_replay import ForbiddenTest
from utils import data_loader as corrected

TRAIN=importlib.import_module("utils.train_snn")
LETTERS=list("GHIJKL")
KNOWN=corrected.AUDITED_FA_SA_HASH
ALLOWED={
    "utils/data_loader.py","utils/encoding_provenance.py","utils/nni_event_transform.py",
    "scripts/event_transform.py","scripts/mechanoreceptor_encoding.py",
    "scripts/braille_reading_rsnn.py","utils/nni_braille_reading_rsnn.py",
    "utils/train_snn.py","utils/classification_metrics.py",
    "scripts/tests/test_event_data_contract.py","scripts/tests/test_data_pipeline.py",
    "scripts/tests/test_nni_training_hpo.py","scripts/tests/test_saturating_linear_decay.py",
    "scripts/monitor_controlled_rsnn.py","utils/event_transform.py",
}

def legacy_module():
    m=types.ModuleType("immutable_l0_data_loader")
    # git returns text from the pinned, previously audited repository object.
    exec(compile(git("show",f"{L0}:utils/data_loader.py"),f"{L0}:utils/data_loader.py","exec"),m.__dict__)
    return m

class Captured(Exception):
    pass

def before_split(legacy, path, cfg, letters):
    capture={}
    def stop(x,y,*a,**kw):
        capture["x"]=x
        capture["y"]=y
        raise Captured()
    with patch.object(legacy,"train_test_split",stop):
        try: legacy.load_and_extract(cfg,str(path),letters)
        except Captured: pass
    if not capture: raise RuntimeError("Legacy capture failed")
    return capture["x"],capture["y"]

def corrected_before_split(path,cfg,letters):
    # Capture selected subset in original order. This diagnostic deliberately
    # substitutes a trivial index split; synthetic tests exercise real splitting.
    def keep_all(ids,*a,**kw):
        return ids,np.array([],dtype=np.int64)
    with patch.object(corrected,"train_test_split",keep_all):
        train,_,_,y=corrected.load_and_extract(cfg,str(path),letters)
    return train.tensors[0],y

def prepare(source,folder,chunk):
    with source.open("rb") as f:
        checksum=corrected._hash_stream(f)
        if checksum!=KNOWN: raise ValueError(f"Expected P2e audited dataset, got {checksum}")
        f.seek(0)
        raw=pickle.load(f)
    layout,base,declaration,_=corrected._resolve_schema(raw,{"encoding_type":"mechanoreceptor"},checksum)
    if (layout,base)!=("fa-sa-rows",0): raise AssertionError("Unexpected audited import")
    labels=raw["letter"]
    ids=np.array([i for i,l in enumerate(labels) if l in LETTERS],dtype=np.int64)
    yy=[LETTERS.index(labels[i]) for i in ids]
    tr,rest,_,yr=train_test_split(ids,yy,test_size=.30,stratify=yy,random_state=42,shuffle=True)
    va,_,_,_=train_test_split(rest,yr,test_size=1/3,stratify=yr,random_state=42,shuffle=True)
    if (len(tr),len(va))!=(840,240) or set(tr)&set(va):
        raise AssertionError("Unexpected split")
    old_module=legacy_module()
    datasets={"legacy_shifted":{},"canonical":{}}
    report=dict(dataset_sha256=checksum,import_declaration=declaration,splits={})
    keys=("letter","taxel_data","fa_spikes","sa_spikes")
    for name,membership,expected_old,expected_new,expected_changed in (
        ("train",tr,856719,865723,1381562),
        ("validation",va,241783,243913,391846)):
        old=torch.empty((len(membership),3700,24),dtype=torch.float32)
        new=torch.empty_like(old)
        y=torch.tensor([LETTERS.index(labels[i]) for i in membership],dtype=torch.long)
        old_seconds=new_seconds=oracle_seconds=0.
        changed=changed_samples=floor_extra=0
        for offset in range(0,len(membership),chunk):
            block=membership[offset:offset+chunk]
            subset={k:[raw[k][int(i)] for i in block] for k in keys}
            local_letters=[l for l in LETTERS if l in subset["letter"]]
            path=folder/"selected_records.pkl"
            with path.open("wb") as f: pickle.dump(subset,f)
            cfg=dict(max_time=3700,time_bin_size=1,encoding_type="mechanoreceptor",
                     selected_channels=list(range(12)),dtype_torch=torch.float32,
                     validation=False,debug=False,split_seed=42)
            t=time.perf_counter()
            ox,oy=before_split(old_module,path,dict(cfg),local_letters)
            old_seconds+=time.perf_counter()-t
            new_cfg=dict(cfg,source_channel_base=0,
                         source_schema_provenance=f"P2e audited source SHA256 {checksum}; selected rows only")
            t=time.perf_counter()
            nx,ny=corrected_before_split(path,new_cfg,local_letters)
            new_seconds+=time.perf_counter()-t
            expected=[local_letters.index(l) for l in subset["letter"]]
            assert oy.tolist()==ny.tolist()==expected
            assert tuple(ox.shape)==tuple(nx.shape)==(len(block),3700,24)
            t=time.perf_counter()
            for j in range(len(block)):
                rows=[subset[k][j] for k in ("fa_spikes","sa_spikes")]
                l0,_=raster(rows,3700,1,1,"legacy_grid")
                index,_=raster(rows,3700,1,0,"legacy_grid")
                floor,_=raster(rows,3700,1,0,"floor")
                assert np.array_equal(ox[j].numpy(),l0),f"L0 oracle row {block[j]}"
                assert np.array_equal(nx[j].numpy(),floor),f"Corrected oracle row {block[j]}"
                floor_extra+=int(np.count_nonzero(index!=floor))
                changed+=int(np.count_nonzero(l0!=floor))
                changed_samples+=int(not np.array_equal(l0,floor))
                for start in (0,12):
                    assert np.array_equal(l0[:,start:start+11],floor[:,start+1:start+12])
                    assert not l0[:,start+11].any()
            oracle_seconds+=time.perf_counter()-t
            old[offset:offset+len(block)].copy_(ox)
            new[offset:offset+len(block)].copy_(nx)
        assert int(old.sum(dtype=torch.float64))==expected_old
        assert int(new.sum(dtype=torch.float64))==expected_new
        assert changed==expected_changed and changed_samples==len(membership)
        assert floor_extra==0
        datasets["legacy_shifted"][name]=TensorDataset(old,y)
        datasets["canonical"][name]=TensorDataset(new,y.clone())
        membership_hash=hashlib.sha256(membership.astype("<i8").tobytes()).hexdigest()
        expected_hash={"train":"cbd30562ad7b465519c940297b8983b3e881b692fcdc7860ef75e20cbce77b8b",
                       "validation":"778d5195d405503aafea20cdaee1f31a4a0b42dac9ab188e36094f7ba9f93073"}[name]
        assert membership_hash==expected_hash,"P2g ordered membership mismatch"
        expected_legacy={"train":"8e189d8a2fc667962b2e00c4775d4e76ef681722ab25ffa99c6fdaa8fea9dfd0",
                         "validation":"94f1c84ff661b8242b84e5529d31e22fe6413e1cfbe53287e8012d9bf80aefe8"}[name]
        expected_labels={"train":"cd9566edc3f4b0b8adc659dcf2facad0a4c2940337135d434a54ee77af3cddb9",
                         "validation":"00de0a04284428be16483a5ebd98cdd2a5c29da02019449f564b6165e304de77"}[name]
        assert sha(old)==expected_legacy and sha(y)==expected_labels, "P2g tensor identity mismatch"
        report["splits"][name]=dict(source_row_ids=membership.tolist(),ordered_membership_sha256=membership_hash,
            legacy_hash=sha(old),corrected_hash=sha(new),labels_hash=sha(y),
            legacy_occupied=expected_old,corrected_occupied=expected_new,
            changed_coordinates=changed,changed_samples=changed_samples,additional_floor_changes=floor_extra,
            legacy_loader_seconds=old_seconds,corrected_loader_seconds=new_seconds,oracle_seconds=oracle_seconds)
        print(f"{name}: {changed} changed coordinates, {expected_new-expected_old} recovered bins",flush=True)
    return datasets,report

def train_arm(ds,device,epochs):
    # Same accepted D09 dynamics and seed/initialization as P2g; only data differs.
    g=torch.Generator(device="cpu").manual_seed(42)
    weights=[torch.randn((12,24),generator=g,dtype=torch.float64)/24**.5,
             torch.randn((12,12),generator=g,dtype=torch.float64)*.02/12**.5,
             torch.randn((6,12),generator=g,dtype=torch.float64)/12**.5]
    cfg=SimpleNamespace(batch=128,steps=3700,hidden=12,seed=42)
    dummy=(torch.zeros((1,1,24)),torch.zeros(1,dtype=torch.long),weights)
    torch.manual_seed(42)
    layers,w,p,_,_,_=build(device,torch.float32,"bptt",True,dummy,cfg)
    p.update(batch_size=128,epochs=epochs,learning_rate=.07944159,letters=LETTERS,
             reg_spikes=.0015,reg_neurons=.01,debug=False,early_stop_epochs=0,
             train_eval_interval=0,evaluation_metric="expected_accuracy",
             random_tie_breaking=True,strict_training=True,weight_telemetry=True)
    initial=[sha(t) for t in w]
    torch.manual_seed(42)
    gc.collect()
    if device.type=="cuda":
        torch.cuda.empty_cache(); sync(device); torch.cuda.reset_peak_memory_stats(device)
    before=memory(device); initial_rng=rng(device)
    history={}
    sync(device); t=time.perf_counter()
    loss,acc,selected=TRAIN.train(p,ds["train"],layers,dataset_test=ForbiddenTest(),
                                 dataset_validation=ds["validation"],metric_history=history)
    sync(device); elapsed=time.perf_counter()-t
    assert len(loss)==epochs
    finite=[bool(torch.isfinite(t).all()) for t in w]
    assert all(finite)
    return dict(initial_master=initial,initial_rng=initial_rng,elapsed_seconds=elapsed,
                loss=loss,accuracy=acc,history=history,final_master=[sha(t) for t in w],
                selected_master=[sha(selected[0].ff_weights),sha(selected[0].rec_weights),
                                 sha(selected[1].ff_weights)],final_finite=finite,
                rng_after=rng(device),before_memory=before,after_memory=memory(device))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--trusted-encoded",type=Path,required=True)
    a.add_argument("--device",default="cpu"); a.add_argument("--epochs",type=int,default=1)
    a.add_argument("--chunk",type=int,default=16); a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    if p.epochs<0 or p.chunk<1: a.error("invalid size")
    if git("status","--porcelain"): a.error("Use clean checkout")
    changed=git("diff","--name-only","a1b4ea27aee90bce6ad5301226692c1950d32f05","HEAD",
                "--","utils","scripts","requirements.txt","pyproject.toml").splitlines()
    extra=[f for f in changed if f not in ALLOWED and not f.startswith("scripts/research/")]
    if extra: a.error(f"Unexpected production differences: {extra}")
    if git("rev-parse","HEAD:utils/neuron_models.py")!="10936b9404b9c3a2cd1d21e21f5749437c35286a":
        a.error("Expected accepted D09 neuron implementation")
    device=torch.device(p.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        a.error("Unavailable device; no fallback")
    torch.set_num_threads(2); torch.set_default_dtype(torch.float32)
    p.output.parent.mkdir(parents=True,exist_ok=True)
    with p.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",legacy=L0,head=git("rev-parse","HEAD"),
        harness_sha256=file_hash(Path(__file__)),
        imported_harness_sha256={s:file_hash(Path(__file__).parent/s) for s in
            ("rsnn_noise_probe.py","rsnn_realistic_profile.py","rsnn_data_impact_probe.py",
             "rsnn_learning_precision_probe.py","rsnn_noise_replay.py","rsnn_index_probe.py")},args={**vars(p),"output":str(p.output),"trusted_encoded":str(p.trusted_encoded)},
        python=sys.version,torch=str(torch.__version__),numpy=np.__version__,platform=platform.platform(),
        gpu_before=gpu_status() if device.type=="cuda" else None,
        tf32=torch.backends.cuda.matmul.allow_tf32,matmul_precision=torch.get_float32_matmul_precision(),
        cases={},errors=[])
    def save():
        temp=p.output.with_suffix(p.output.suffix+".tmp")
        temp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        temp.replace(p.output)
    try:
        with tempfile.TemporaryDirectory(prefix="rsnn_p3_data_",dir=p.output.parent) as tmp:
            ds,report["data"]=prepare(p.trusted_encoded,Path(tmp),p.chunk)
        save()
        if p.epochs:
            for name in ("legacy_shifted","canonical"):
                print(f"{name}: matched D09 training",flush=True)
                report["cases"][name]=train_arm(ds[name],device,p.epochs)
                gc.collect(); save()
            x,y=report["cases"].values()
            assert x["initial_master"]==y["initial_master"] and x["initial_rng"]==y["initial_rng"]
        report["status"]="COMPLETE"
    except Exception:
        report["status"]="ERROR"; report["errors"].append(traceback.format_exc())
    finally:
        report["gpu_after"]=gpu_status() if device.type=="cuda" else None
        save()
    return int(report["status"]!="COMPLETE")

if __name__=="__main__":
    raise SystemExit(main())
