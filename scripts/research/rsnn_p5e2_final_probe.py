#!/usr/bin/env python3
"""One clean two-batch CUDA pair against the reviewed P5e.2 diagnostic."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
from unittest.mock import patch
import zipfile

import rsnn_p5e2_input_probe as d

p4,a=d.p4,d.a
ROOT=d.ROOT
BASE="ca0bb1380d1711d8628598fb6a104734bd36c04f"
PINS={k:d.PINS[k] for k in ("p5e1","candidate")}
PROBE="scripts/research/rsnn_p5e2_final_probe.py"
RUNNER="scripts/research/run_rsnn_p5e2_final_validation.sh"
ARCHIVE_SHA="80d44a251bb63c90cb8c4678cb3375bdf8cc27b24832da10b48c59cb52bd077a"
REPORT_SHA="831011934455611472edcb9adb920a59e52b5519fd9f6ae906483d014fedefd9"
RAW_SHA={"p5e1":"6d5e0e5b305974381acb664c1e0268a359b39cd782e3ee84fc9ec71f7af47bc3",
         "candidate":"0f801740a281dad7a8b5470fa094d19b4dc4b8522ade13b338db37bda775d5a5"}
FULL=1935


def source():
    if p4.git("branch","--show-current")!="research/rsnn-performance":
        raise RuntimeError("Wrong branch")
    if p4.git("status","--porcelain","--untracked-files=all"):
        raise RuntimeError("Clean checkout required")
    changed=p4.git("diff","--name-only",BASE,"HEAD").splitlines()
    if any(p not in (PROBE,RUNNER) and not (p.endswith(".md") and
           (p.startswith("docs/") or "/" not in p)) for p in changed):
        raise RuntimeError("Reviewed diagnostic source changed: "+str(changed))
    if p4.git("diff","--name-only",d.CANDIDATE,"HEAD","--","utils","poetry.lock"):
        raise RuntimeError("Production/lock differs from candidate")
    return dict(head=p4.git("rev-parse","HEAD"),pins=PINS,
                production_sha256=d.hashes(ROOT,d.PRODUCTION),
                helper_sha256=d.hashes(ROOT,d.HELPERS),
                diagnostic_sha256=d.hashes(ROOT,(d.PROBE,d.RUNNER,d.TEST)),
                final_sha256=d.hashes(ROOT,(PROBE,RUNNER)),
                lock_sha256=p4.file_hash(ROOT/"poetry.lock"))


def read_reviewed(path,identity):
    import hashlib
    if p4.file_hash(path)!=ARCHIVE_SHA:
        raise RuntimeError("Expected the original reviewed diagnostic ZIP")
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:
            raise RuntimeError("Diagnostic ZIP CRC failure")
        def read(name,digest):
            raw=z.read(name)
            if hashlib.sha256(raw).hexdigest()!=digest:
                raise RuntimeError("Diagnostic member differs: "+name)
            return json.loads(raw)
        prior=read("comparison.json",REPORT_SHA)
        historical={k:read("W2/cuda0/"+k+"/frenkel_c2.json",v) for k,v in RAW_SHA.items()}
        if z.read("exit_status.txt").strip()!=b"0":
            raise RuntimeError("Historical runner did not pass")
    if prior["status"]!="COMPLETE" or prior["disposition"]!="MEMORY_DIAGNOSTIC_READY_FOR_REVIEW":
        raise RuntimeError("Diagnostic not complete")
    if prior["source"]["head"]!=BASE or prior["source"]["pins"]!=d.PINS:
        raise RuntimeError("Wrong diagnostic source")
    for key in ("production_sha256","helper_sha256","lock_sha256"):
        p4.require_exact(identity[key],prior["source"][key])
    p4.require_exact(identity["diagnostic_sha256"],prior["source"]["harness_sha256"])
    p4.require_exact(prior["source"],prior["source_end"])
    p4.require_exact(prior["exported_production_sha256"],prior["exported_production_sha256_end"])
    p4.require_exact(a.stable_environment(prior["environment"]),a.stable_environment(prior["environment_end"]))
    if prior["targeted_tests"]!=dict(tests=52,failures=0,errors=0,skipped=0):
        raise RuntimeError("Historical targeted tests incomplete")
    if set(prior["W1"])!={"cpu","cuda:0"} or any(
        set(rows)!=set(d.cases()) or not all(r["exact"] for r in rows.values())
        for rows in prior["W1"].values()):
        raise RuntimeError("Historical W1 incomplete")
    w2=prior["W2"]["frenkel_c2"]
    if not w2["exact"] or w2["updates"]!=4:
        raise RuntimeError("Historical W2 incomplete")
    expected=p4.case("frenkel",batch=64,samples=128,steps=3700,
                     epochs=1,input_copies=2,workers=4,extended=False)
    for role,row in historical.items():
        p4.require_exact(expected,row["config"])
        p4.require_exact(expected,w2["config"])
        if row["status"]!="COMPLETE" or row["result"]["updates_expected"]!=2:
            raise RuntimeError("Historical arm incomplete")
        if any(len(row["result"]["capture"][k])!=2 for k in ("batches","forwards","updates")):
            raise RuntimeError("Historical capture incomplete")
    a.exact(historical["p5e1"],historical["candidate"],capture=True)
    return prior,historical,expected


def worker(args):
    p4.load_modules()
    p4.configure()
    if not p4.torch.cuda.is_available():
        raise RuntimeError("CUDA required; no fallback")
    device=p4.torch.device("cuda:0")
    p4.torch.cuda.set_device(device)
    row=dict(status="RUNNING",role=args.role,root=str(ROOT),
             environment=p4.environment(),production_sha256=d.hashes(ROOT,d.PRODUCTION),
             helper_sha256=d.hashes(ROOT,d.HELPERS),
             diagnostic_sha256=p4.file_hash(ROOT/d.PROBE),
             probe_sha256=p4.file_hash(Path(__file__)))
    try:
        imports={}
        for name,module in tuple(sys.modules.items()):
            if name=="utils" or name.startswith(("utils.","scripts.","rsnn_")):
                file=getattr(module,"__file__",None)
                if file:
                    file=Path(file).resolve()
                    if not file.is_relative_to(ROOT):
                        raise RuntimeError("Cross-checkout import: "+str(file))
                    imports[name]=str(file.relative_to(ROOT))
        if not set(d.PRODUCTION).issubset(imports.values()):
            raise RuntimeError("Missing production imports")
        row["imports"]=imports
        data=tuple(p4.torch.load(args.fixture,map_location="cpu",weights_only=True))
        row.update(input_sha256=p4.sha(data[0]),labels_sha256=p4.sha(data[1]),
                   config=p4.case("frenkel",batch=64,samples=128,steps=3700,
                                  epochs=1,input_copies=2,workers=4,extended=False))
        if row["input_sha256"]!=p4.INPUT_HASH or row["labels_sha256"]!=p4.LABEL_HASH:
            raise RuntimeError("Wrong audited batch")
        # Only fixture construction is adapted; capture=False runs native
        # training with no forward/gradient/optimizer wrappers or phase resets.
        with patch.object(p4,"make_layers",d.width_aware_factory()):
            row["result"]=p4.train_arm(row["config"],device,data,capture=False)
        if row["result"]["updates_expected"]!=2 or "capture" in row["result"]:
            raise AssertionError("Expected exactly two clean native updates")
        row["production_sha256_end"]=d.hashes(ROOT,d.PRODUCTION)
        row["environment_end"]=p4.environment()
        p4.require_exact(row["production_sha256"],row["production_sha256_end"])
        p4.require_exact(a.stable_environment(row["environment"]),a.stable_environment(row["environment_end"]))
        row["status"]="COMPLETE"
    except BaseException:
        row["status"]="FAILED"
        row["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output,row)


def run(args):
    identity=source()
    report=dict(status="RUNNING",source=identity,arms={},minimum_peak_reduction=.05)
    p4.save(args.output,report)
    try:
        prior,historical,expected=read_reviewed(args.diagnostic_archive,identity)
        report.update(diagnostic_archive_sha256=ARCHIVE_SHA,diagnostic_report_sha256=REPORT_SHA,
                      diagnostic_raw_sha256=RAW_SHA,config=expected,
                      instrumented_aggregate_reduction=prior["W2"]["frenkel_c2"]["instrumented_aggregate_reduction"])
        p4.load_modules()
        p4.configure()
        if not p4.torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        report["environment"]=p4.environment()
        p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(prior["environment"]))
        data,report["data"]=p4.real_batch(args.trusted_encoded)
        p4.require_exact({k:v for k,v in report["data"].items() if k!="data_prep_seconds"},
                         {k:v for k,v in prior["data"].items() if k!="data_prep_seconds"})
        with tempfile.TemporaryDirectory(prefix="rsnn_p5e2_final_") as folder:
            tmp=Path(folder)
            fixture=tmp/"batch.pt"
            p4.torch.save(data,fixture)
            del data
            report["verified_blobs"]={}
            report["exported_production_sha256"]={}
            records={}
            for role,rev in PINS.items():
                root=tmp/role
                report["verified_blobs"][role]=d.export(rev,root)
                hashes=d.hashes(root,d.PRODUCTION)
                report["exported_production_sha256"][role]=hashes
                p4.require_exact(hashes,prior["exported_production_sha256"][role])
                for path in (d.PROBE,PROBE):
                    shutil.copyfile(ROOT/path,root/path)
                outfile=args.output.parent/(role+".json")
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1")
                env.pop("PYTHONPATH",None)
                print("Clean two-batch arm:",role,flush=True)
                with (args.output.parent/(role+".log")).open("x") as log:
                    subprocess.run([sys.executable,str(root/PROBE),"--worker","--role",role,
                                    "--fixture",str(fixture),"--output",str(outfile)],
                                   cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                row=json.loads(outfile.read_text())
                if row["status"]!="COMPLETE" or row["root"]!=str(root) or row["role"]!=role:
                    raise RuntimeError("Incomplete or wrong worker")
                p4.require_exact(row["production_sha256"],hashes)
                p4.require_exact(row["helper_sha256"],identity["helper_sha256"])
                p4.require_exact(row["diagnostic_sha256"],identity["diagnostic_sha256"][d.PROBE])
                p4.require_exact(row["probe_sha256"],identity["final_sha256"][PROBE])
                p4.require_exact(a.stable_environment(row["environment"]),a.stable_environment(report["environment"]))
                p4.require_exact(hashes,d.hashes(root,d.PRODUCTION))
                a.exact(historical[role],row,capture=False)
                records[role]=row
                report["arms"][role]=dict(exact_historical_final=True,updates=2,
                    memory_before=row["result"]["memory_before"],
                    memory_after=row["result"]["memory_after"])
                p4.save(args.output,report)
            a.exact(records["p5e1"],records["candidate"],capture=False)
            report["exact_pair_final"]=True
            old,new=(report["arms"][k]["memory_after"]["peak_allocated"] for k in PINS)
            if min(old,new)<=0:
                raise AssertionError("Invalid allocated peak")
            report["peak_saved_bytes"]=old-new
            report["peak_reduction"]=1-new/old
            report["memory_gate_passed"]=100*new<=95*old
        report["source_end"]=source()
        report["environment_end"]=p4.environment()
        p4.require_exact(identity,report["source_end"])
        p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(report["environment_end"]))
        report["status"]="COMPLETE"
        report["disposition"]="READY_FOR_FULL_REGRESSION" if report["memory_gate_passed"] else "MEMORY_GATE_NOT_MET"
    except BaseException:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-encoded",type=Path)
    parser.add_argument("--diagnostic-archive",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--role",choices=tuple(PINS))
    parser.add_argument("--fixture",type=Path)
    args=parser.parse_args()
    args.output=args.output.resolve()
    if args.output.exists():
        parser.error("Unique --output required")
    if args.worker:
        worker(args)
    elif args.trusted_encoded and args.diagnostic_archive:
        run(args)
    else:
        parser.error("--trusted-encoded and --diagnostic-archive required")


if __name__=="__main__":
    main()
