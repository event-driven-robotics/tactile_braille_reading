#!/usr/bin/env python3
"""Exercise both production entrypoints on generated data (no real held-out data).

Creates an isolated temporary run root, tests best-repetition saving with two
different realized splits, inference restoration, fresh warm-start training,
and rejection of a conflicting explicit split. Logs and JSON are portable.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from utils.data_loader import event_schema
from utils.rsnn_checkpoint import load_model_checkpoint


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fixture(path):
    letters=["A","B"]*20
    data=dict(letter=letters, taxel_data=[np.zeros((2,2)) for _ in letters],
              fa_spikes=[np.array([[.1*(i+1),j%2] for i in range(10)]) for j in range(len(letters))],
              sa_spikes=[np.array([[.15*(i+1),j%2] for i in range(6)]) for j in range(len(letters))],
              encoding_schema=event_schema("fa-sa-rows"))
    with path.open("wb") as f: pickle.dump(data,f)


def run_entrypoint(entrypoint, folder, report, device, log_dir):
    paths={k:folder/k for k in ("results","models","figures","logs")}
    for p in paths.values(): p.mkdir()
    data=folder/"synthetic.pkl"
    fixture(data)
    executable=([sys.executable,str(ROOT/"scripts/braille_reading_rsnn.py")] if entrypoint=="cli"
                else [sys.executable,"-m","utils.nni_braille_reading_rsnn"])
    common=["--results_path",str(paths["results"]),"--model_path",str(paths["models"]),
            "--fig_path",str(paths["figures"]),"--log_path",str(paths["logs"]),
            "--no-cuda" if device=="cpu" else "--cuda"]
    def launch(tag,args,expect_fail=False):
        before=set(paths["results"].iterdir())
        cmd=executable+common+args
        log=log_dir/f"{entrypoint}_{tag}.log"
        start=time.perf_counter()
        env=dict(os.environ,MPLBACKEND="Agg")
        with log.open("w") as f:
            p=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        elapsed=time.perf_counter()-start
        new=set(paths["results"].iterdir())-before
        record=dict(returncode=p.returncode,seconds=elapsed,log=log.name,
                    result_dirs=sorted(x.name for x in new))
        report[tag]=record
        if bool(p.returncode)!=expect_fail or len(new)!=1:
            raise RuntimeError(f"{entrypoint} {tag} unexpected result: {record}; see {log}")
        return new.pop(),record

    source,record=launch("train",["--encoded-data-path",str(data),"--selected_channels","0","1",
        "--letters","A","B","--epochs","1","--repetitions","2","--batch_size","8",
        "--nb_hidden","4","--time_bin_size","100","--seed","42","--validation",
        "--quantize_weights","8","--save_artifacts_for","best","--train-eval-interval","1"])
    source_models=paths["models"]/source.name
    candidates=list(source_models.glob("best_model_*.pt"))
    assert len(candidates)==1
    model=candidates[0]
    cp=load_model_checkpoint(model)
    m=cp.metadata
    rep=m["repetition"]
    manifests=[json.loads((source/f"data_manifest_rep_{i}.json").read_text()) for i in range(2)]
    assert manifests[0]["split_fingerprint"]!=manifests[1]["split_fingerprint"]
    assert m["split_fingerprint"]==manifests[rep-1]["split_fingerprint"]
    assert m["split_seed"]==manifests[rep-1]["split_seed"]
    assert m["config"]["preprocessing_identifier"]==manifests[rep-1]["preprocessing_identifier"]
    original=digest(model)
    record.update(checkpoint=model.name,selected_repetition=rep,checkpoint_bytes=model.stat().st_size,
                  checkpoint_sha256=original,source_split_seed=m["split_seed"],
                  source_split_fingerprint=m["split_fingerprint"],weight_sha256=m["weight_sha256"])
    source_args=["--resume-run-id",source.name,"--resume-model-name",model.name,
                 "--repetitions","1","--seed","99"]
    for tag,extra,mode in (("inference",["--inference-only","--save_artifacts_for","none"],"inference"),
                          ("warm_start",["--epochs","1","--save_artifacts_for","best"],"warm-start")):
        dest,record=launch(tag,source_args+extra)
        imported=json.loads((dest/"model_import.json").read_text())
        data_manifest=json.loads((dest/"data_manifest_rep_0.json").read_text())
        assert imported["mode"]==mode and imported["exact_continuation"] is False
        assert imported["source_weight_sha256"]==m["weight_sha256"]
        assert data_manifest["split_fingerprint"]==m["split_fingerprint"]
        assert data_manifest["split_seed"]==m["split_seed"]
        assert not list(dest.glob("failed_rep_*.json"))
        record.update(import_manifest=imported,split_fingerprint=data_manifest["split_fingerprint"])
        if tag=="warm_start":
            initial=list((paths["models"]/dest.name).glob("initial_weights_*.npz"))
            assert len(initial)==1
            with np.load(initial[0],allow_pickle=False) as arrays:
                for k,v in cp.weights.items(): np.testing.assert_array_equal(arrays[k],v.numpy())
            record["initial_master_exact"]=True
        assert digest(model)==original
    rejected,record=launch("wrong_split",source_args+["--inference-only","--save_artifacts_for","none",
        "--split-seed",str((m["split_seed"]+1)%2**32)],expect_fail=True)
    failed=json.loads((rejected/"failed_rep_0.json").read_text())
    assert failed["status"]=="FAILED" and failed["stage"]=="persistence"
    assert not list((paths["models"]/rejected.name).glob("best_model_*.pt"))
    record["failure"]=failed
    assert digest(model)==original


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda:0"),default="cpu")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output=args.output.resolve()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    log_dir=args.output.parent/(args.output.stem+"_logs")
    log_dir.mkdir(exist_ok=False)
    report=dict(status="RUNNING",device=args.device,torch=str(torch.__version__),
                head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                entrypoints={})
    try:
        if args.device!="cpu" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        with tempfile.TemporaryDirectory(prefix="rsnn_p3_checkpoint_") as tmp:
            for name in ("cli","nni"):
                report["entrypoints"][name]={}
                folder=Path(tmp)/name
                folder.mkdir()
                run_entrypoint(name,folder,report["entrypoints"][name],args.device,log_dir)
        report["status"]="COMPLETE"
    except Exception:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
