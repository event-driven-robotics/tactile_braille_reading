#!/usr/bin/env python3
"""D32 matched default-off regression and opt-in production smoke probes."""
import argparse
import json
import logging
from pathlib import Path
import subprocess
import sys
import traceback
import types

import pytest
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from rsnn_p3_monitoring_probe import git, production, MODES
from scripts.tests.test_rsnn_monitoring import observe_training, check_reporting
from utils import train_snn as current
from utils.classification_metrics import json_safe

PREDECESSOR="fe6265fdc441bdfa6fa5140bda5d0e261b63bf0e"


def old_module(path,name):
    source=subprocess.check_output(["git","show",PREDECESSOR+":"+path],cwd=ROOT,text=True)
    module=types.ModuleType("utils."+name)
    module.__package__="utils"
    module.__file__=str(ROOT/path)
    exec(compile(source,module.__file__,"exec"),module.__dict__)
    return module


def matched(device,report,folder):
    predecessor=old_module("utils/train_snn.py","_d32_predecessor")
    predecessor.WeightTelemetry=old_module("utils/weight_telemetry.py","_d32_telemetry").WeightTelemetry
    logger=logging.getLogger("braille_training")
    old_level=logger.level
    logger.setLevel(logging.DEBUG)
    try:
        for mode in MODES:
            arms={}
            report[mode]=arms
            for name,module,enabled in (("predecessor",predecessor,False),
                                        ("default_off",current,False),
                                        ("enabled",current,True)):
                handler=logging.FileHandler(folder/f"{mode}_{name}.log",mode="x")
                logger.addHandler(handler)
                try:
                    with pytest.MonkeyPatch.context() as monkeypatch:
                        arms[name]=observe_training(module,mode,device,monkeypatch,allow_autapses=enabled)
                    check_reporting(arms[name])
                finally:
                    logger.removeHandler(handler)
                    handler.close()
            before,off,on=arms["predecessor"],arms["default_off"],arms["enabled"]
            for key in ("initial","initial_rng","batches","steps","best","rng","accuracy","loss"):
                if before[key]!=off[key]:
                    raise AssertionError(f"{mode}: default-off science changed: {key}")
            assert before["initial"]==on["initial"] and before["initial_rng"]==on["initial_rng"]
            assert off["history"]["weight_recurrent_active_eligible_entries"]==[6]
            assert on["history"]["weight_recurrent_active_eligible_entries"]==[9]
            arms["default_off_exact"]=True
            # This synthetic fixture is a correctness/smoke test, not a
            # measure of the accuracy or efficiency benefit of autapses.
    finally:
        logger.setLevel(old_level)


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
                predecessor=PREDECESSOR,torch=str(torch.__version__),matched={},production={})
    try:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        matched(args.device,report["matched"],folder)
        for entrypoint in ("cli","nni"):
            for mode in MODES:
                key=entrypoint+"_"+mode
                report["production"][key]={}
                production(entrypoint,mode,args.device,folder/key,report["production"][key],
                           allow_autapses=True)
        report["status"]="COMPLETE"
    except Exception:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        with args.output.open("x") as f:
            json.dump(json_safe(report),f,indent=2,allow_nan=False)
            f.write("\n")


if __name__=="__main__":
    main()
