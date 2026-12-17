#!/usr/bin/env python3
"""D26/D30/D31 matched reporting and production consumer validation.

Synthetic data only. Retain all reports, raw logs, fixture and artifacts
under the requested permanent local output directory.
"""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types

import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from rsnn_p3_checkpoint_probe import fixture
from scripts.tests.test_rsnn_monitoring import observe_training, check_reporting
from scripts.load_experiment_data import load_selected_trace
from scripts.create_circuit_level_spk_file import (
    load_spike_records, trace_address_maps, infer_timing_header_values,
    write_circuit_spike_file, load_selected_final_weights,
)
from utils import train_snn as current
from utils.rsnn_checkpoint import load_model_checkpoint
from utils.rsnn_connectivity import load_active_connectivity

PREDECESSOR="0fb04b13d11020bdec692e0876d54776c2692b77"
MODES=("bptt_linear","bptt_exponential","bellec","frenkel")


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def old_module(path, name):
    source=subprocess.check_output(["git","show",PREDECESSOR+":"+path],cwd=ROOT,text=True)
    module=types.ModuleType("utils."+name)
    module.__package__="utils"
    module.__file__=str(ROOT/path)
    exec(compile(source,module.__file__,"exec"),module.__dict__)
    return module


def matched(device,report,folder):
    predecessor=old_module("utils/train_snn.py","_d30_predecessor")
    predecessor.WeightTelemetry=old_module("utils/weight_telemetry.py","_d26_predecessor").WeightTelemetry
    logger=logging.getLogger("braille_training")
    old_level=logger.level
    logger.setLevel(logging.DEBUG)
    try:
        for mode in MODES:
            arms={}
            report[mode]=arms
            for name,module in (("predecessor",predecessor),("corrected",current)):
                handler=logging.FileHandler(folder/f"{mode}_{name}.log",mode="x")
                logger.addHandler(handler)
                start=time.perf_counter()
                try:
                    with pytest.MonkeyPatch.context() as monkeypatch:
                        result=observe_training(module,mode,device,monkeypatch)
                    arms[name]=result
                    arms[name]["wall_seconds"]=time.perf_counter()-start
                finally:
                    logger.removeHandler(handler)
                    handler.close()
            before,after=arms["predecessor"],arms["corrected"]
            for key in ("initial","initial_rng","batches","steps","best","rng","accuracy"):
                if before[key]!=after[key]:
                    raise AssertionError(f"{mode}: science changed: {key}")
            check_reporting(after)
            if not np.isclose(before["loss"],np.mean([b["total"] for b in before["batches"]]),rtol=2e-6,atol=2e-7):
                raise AssertionError("Predecessor batch-mean reporting mismatch")
            arms["science_exact"]=True
            arms["legacy_mean"]=before["loss"]
            arms["weighted_mean"]=after["loss"]
    finally:
        logger.setLevel(old_level)


def production(entrypoint,mode,device,folder,report,*,allow_autapses=False):
    folder.mkdir()
    dirs={k:folder/k for k in ("results","models","figures","logs")}
    for p in dirs.values(): p.mkdir()
    data=folder/"synthetic.pkl"
    fixture(data)
    executable=([sys.executable,str(ROOT/"scripts/braille_reading_rsnn.py")] if entrypoint=="cli"
                else [sys.executable,"-m","utils.nni_braille_reading_rsnn"])
    eprop=mode in ("bellec","frenkel")
    # Both artifact modes exercised on both entrypoints and devices. All mode
    # additionally guarantees an actual second-repetition trace is inspected.
    artifact_mode="best" if eprop else "all"
    command=executable+[
        "--results_path",str(dirs["results"]),"--model_path",str(dirs["models"]),
        "--fig_path",str(dirs["figures"]),"--log_path",str(dirs["logs"]),
        "--no-cuda" if device=="cpu" else "--cuda",
        "--encoded-data-path",str(data),"--selected_channels","0","1",
        "--letters","A","B","--epochs","1","--repetitions","2","--batch_size","8",
        "--nb_hidden","4","--time_bin_size","100","--seed","42","--validation",
        "--quantize_weights","1","--save_artifacts_for",artifact_mode,
        "--train-eval-interval","1","--threshold_noise_std","20",
        "--evaluation-metric","expected_accuracy","--random_tie_breaking","--weight-telemetry",
    ]
    if eprop:
        command+=["--eprop","--eprop_mode",mode,"--eprop-delayed-output","8"]
    elif mode=="bptt_linear":
        command+=["--linear_decay"]
    if allow_autapses:
        command+=["--allow-autapses"]
    report.update(command=command,artifact_mode=artifact_mode,allow_autapses=allow_autapses)
    started=time.perf_counter()
    with (folder/"console.log").open("x") as log:
        proc=subprocess.run(command,cwd=ROOT,env=dict(os.environ,MPLBACKEND="Agg"),stdout=log,stderr=subprocess.STDOUT)
    report.update(returncode=proc.returncode,wall_seconds=time.perf_counter()-started)
    if proc.returncode:
        raise RuntimeError(f"{entrypoint}/{mode}: see {folder/'console.log'}")
    runs=list(dirs["results"].iterdir())
    assert len(runs)==1
    run=runs[0]
    models=dirs["models"]/run.name
    assert not list(run.glob("failed_rep_*.json"))
    traces=sorted(run.glob("best_model_traces_*.npz"))
    assert len(traces)==(1 if eprop else 2)
    report["run_id"]=run.name
    report["models"]=[]
    for path in traces:
        suffix=path.stem.removeprefix("best_model_traces_")
        model=load_model_checkpoint(models/f"best_model_{suffix}.pt")
        assert model.metadata["config"].get("allow_autapses",False) is allow_autapses
        rep=model.metadata["repetition"]
        manifest=json.loads((run/f"data_manifest_rep_{rep-1}.json").read_text())
        info=dict(repetition=rep,split_fingerprint=manifest["split_fingerprint"],splits={})
        report["models"].append(info)
        for split in ("train","test"):
            meta,a=load_selected_trace(path,model,split)
            assert meta.get("allow_autapses",False) is allow_autapses
            assert meta["split_fingerprint"]==manifest["split_fingerprint"]
            assert meta["split_seed"]==manifest["split_seed"]
            assert meta["preprocessing_identifier"]==manifest["preprocessing_identifier"]
            r=meta["traces"][split]
            assert r["purpose"]=="trace_"+split
            assert r["purpose"]!=meta["summary_test_purpose"]
            info["splits"][split]=r
        assert info["splits"]["train"]["realization_id"]!=info["splits"]["test"]["realization_id"]
        active,masks,cm=load_active_connectivity(models/f"best_model_connectivity_{suffix}.npz")
        assert cm["master_sha256"]==model.metadata["weight_sha256"]
        assert cm.get("allow_autapses",False) is allow_autapses
        assert np.all(np.diag(masks["rec_rec_weights"])==allow_autapses)
        assert masks["rec_rec_weights"].sum()==(16 if allow_autapses else 12)
        if allow_autapses:
            assert np.all(np.abs(np.diag(active["rec_rec_weights"]))==1)
        else:
            assert not np.diag(active["rec_rec_weights"]).any()
        info["active_recurrent_entries"]=int(masks["rec_rec_weights"].sum())
        _,used=load_selected_final_weights(models,suffix,trace_path=path)
        for key in used: np.testing.assert_array_equal(used[key],active[key])
        if eprop:
            try: load_spike_records(path)
            except ValueError as exc:
                assert "probability" in str(exc)
                info["probability_export_rejected"]=True
            else: raise AssertionError("Probability export was accepted")
            selected=load_spike_records(path,layers=("hidden_layer",))
        else:
            selected=load_spike_records(path)
        mappings=trace_address_maps(path,selected)
        info["circuit_events"]={}
        for (name,values),mapping in zip(selected,mappings):
            event=folder/f"rep{rep}_{name}_trial0.txt"
            header=infer_timing_header_values(meta,values.shape[1])
            write_circuit_spike_file(values,mapping,0,event,"synthetic","validation",header)
            lines=event.read_text().split("ADDRESS\n",1)[1].splitlines()
            assert len(lines)==values.shape[1]+int(values[0].sum())
            info["circuit_events"][name]=dict(spikes=int(values[0].sum()),clock=values.shape[1],
                                             local_to_address=mapping)
        info["master_sha256"]=model.metadata["weight_sha256"]
        info["trace_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    if not eprop:
        assert sorted(v["repetition"] for v in report["models"])==[1,2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda:0"),default="cpu")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output=args.output.resolve()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists(): raise FileExistsError(args.output)
    folder=args.output.parent/(args.output.stem+"_artifacts")
    folder.mkdir()
    report=dict(status="RUNNING",device=args.device,head=git("rev-parse","HEAD"),
                predecessor=PREDECESSOR,torch=str(torch.__version__),numpy=np.__version__,
                matched={},production={})
    try:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        matched(args.device,report["matched"],folder)
        for entrypoint in ("cli","nni"):
            for mode in ("bptt_exponential","bellec"):
                key=entrypoint+"_"+mode
                report["production"][key]={}
                production(entrypoint,mode,args.device,folder/key,report["production"][key])
        report["status"]="COMPLETE"
    except Exception:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        from utils.classification_metrics import json_safe
        with args.output.open("x") as f:
            json.dump(json_safe(report),f,indent=2,allow_nan=False)
            f.write("\n")


if __name__=="__main__":
    main()
