#!/usr/bin/env python3
"""Bounded cumulative R1/P5 assessment; no production changes or automatic repeats."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import traceback
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import rsnn_p5e2_input_probe as d

p4, a, ROOT = d.p4, d.a, d.ROOT
BASE = "da8b8f79af6189c1bb92d63e3089453fd122f70e"
VALIDATED = "2cb6202e720f30a97d1a5e7adab68d6848402de4"
PINS = {"r1": p4.PIN, "p5": d.CANDIDATE}
PROBE = "scripts/research/rsnn_p5_cumulative_probe.py"
RUNNER = "scripts/research/run_rsnn_p5_cumulative_validation.sh"
SHARED = (*d.HELPERS, d.PROBE, PROBE)
ARCHIVE = ROOT / "results/rsnn_performance/p5/p5e2_inputs/final_validation/run_20261216_180451_1cCkhM.zip"
ARCHIVE_SHA = "f231fde0e761d6251808f3437cdfec9f89dca35aaa06877cb9f3c558f6098db4"
LOCK_SHA = "0c43b860559367062b1bf283cdc3d70541df21291ed042046283220af41da28c"
COUNTS = dict(tests=1935, failures=0, errors=0, skipped=0)
DEVICES = ("cpu", "cuda:0")
BUDGET = dict(W1_executions=56, W1_updates=168, W2a_executions=80,
              W2a_updates=80, W2b_executions=8, W2b_updates=16,
              total_executions=144, total_updates=264, timing_pairs=24,
              two_copy_clean_pairs=2)


def source():
    if p4.git("branch", "--show-current") != "research/rsnn-performance":
        raise RuntimeError("Expected research/rsnn-performance branch")
    if p4.git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("Clean checkout required; preserve local changes")
    changed = p4.git("diff", "--name-only", "--no-renames", BASE, "HEAD").splitlines()
    def docs(path):
        return path.endswith(".md") and (path.startswith("docs/") or "/" not in path)
    if any(p not in (PROBE, RUNNER) and not docs(p) for p in changed):
        raise RuntimeError("Unreviewed source change: " + str(changed))
    validated_delta = p4.git("diff", "--name-only", "--no-renames", VALIDATED, "HEAD").splitlines()
    if any(p not in (PROBE, RUNNER) and not docs(p) for p in validated_delta):
        raise RuntimeError("Validated tests or source changed: " + str(validated_delta))
    lock = p4.file_hash(ROOT / "poetry.lock")
    if lock != LOCK_SHA:
        raise RuntimeError("Frozen environment lock differs; review before execution")
    if p4.git("diff", "--name-only", PINS["p5"], "HEAD", "--", "utils"):
        raise RuntimeError("P5 production pin differs")
    if p4.git("diff", "--name-only", *PINS.values(), "--", "utils/data_loader.py"):
        raise RuntimeError("Audited loader differs between endpoints")
    return dict(head=p4.git("rev-parse", "HEAD"), pins=PINS,
                trees={k:p4.git("rev-parse", v+"^{tree}") for k,v in PINS.items()},
                production_sha256=d.hashes(ROOT, d.PRODUCTION),
                shared_sha256=d.hashes(ROOT, SHARED),
                runner_sha256=p4.file_hash(ROOT / RUNNER),
                lock_sha256=lock, validated_checkout=VALIDATED,
                validated_delta=validated_delta, clean=True)


def check_junit(raw):
    root = ET.fromstring(raw)
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    counts = {k:sum(int(s.get(k, 0)) for s in suites) for k in COUNTS}
    cases = list(root.iter("testcase"))
    ids = {(t.get("classname"), t.get("name")) for t in cases}
    if counts != COUNTS or len(cases) != COUNTS["tests"] or len(ids) != len(cases):
        raise AssertionError("Regression counts/unique IDs differ: " + str(counts))
    if any(t.find(tag) is not None for t in cases for tag in ("failure","error","skipped")):
        raise AssertionError("Failed/skipped testcase in JUnit")
    return counts


def regression(out, identity, env, archive):
    # Reuse only the accepted, immutable archive, never just a test-count claim.
    reason = None
    try:
        if p4.file_hash(archive) != ARCHIVE_SHA:
            raise ValueError("Accepted archive SHA256 differs")
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None or z.read("exit_status.txt").strip() != b"0":
                raise ValueError("Archive CRC or exit status invalid")
            prior = json.loads(z.read("comparison.json"))
            counts = json.loads(z.read("full_counts.json"))
            xml = z.read("full.xml")
        p4.require_exact(counts, COUNTS)
        check_junit(xml)
        if (prior["status"] != "COMPLETE" or prior["disposition"] != "READY_FOR_FULL_REGRESSION"
                or not prior["exact_pair_final"] or not prior["memory_gate_passed"]
                or prior["source"]["head"] != VALIDATED
                or prior["source"]["pins"]["candidate"] != PINS["p5"]):
            raise ValueError("Accepted final validation identity/gates differ")
        p4.require_exact(prior["source"], prior["source_end"])
        p4.require_exact(prior["source"]["production_sha256"], identity["production_sha256"])
        p4.require_exact(prior["source"]["lock_sha256"], identity["lock_sha256"])
        p4.require_exact(a.stable_environment(prior["environment"]), a.stable_environment(prior["environment_end"]))
        p4.require_exact(a.stable_environment(env), a.stable_environment(prior["environment"]))
    except (OSError, ValueError, KeyError, TypeError, AssertionError, zipfile.BadZipFile, ET.ParseError) as e:
        reason = str(e)
    if reason is None:
        (out / "full.xml").write_bytes(xml)
        result = dict(method="reused_verified_archive", archive=str(archive),
                      archive_sha256=ARCHIVE_SHA, junit_sha256=hashlib.sha256(xml).hexdigest(),
                      counts=COUNTS, historical_environment=prior["environment"])
    else:
        # One conditional W0 only, before any scientific or timing arms.
        print("W0 archive not reusable; one full suite:", reason, flush=True)
        with (out / "W0.log").open("x") as log:
            proc = subprocess.run([sys.executable, "-m", "pytest", "scripts/tests", "-ra", "-q",
                                   "--junitxml="+str(out/"full.xml")],
                                  cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError("W0 regression failed; no benchmark")
        xml = (out / "full.xml").read_bytes()
        result = dict(method="fresh_full_suite", reuse_rejection=reason,
                      junit_sha256=hashlib.sha256(xml).hexdigest(), counts=check_junit(xml))
    p4.save(out / "regression.json", result)
    return result


def configs(stage):
    if stage == "W1":
        return p4.cases_w1()
    if stage == "W2a":
        return p4.cases_w2()
    if stage == "W2b":
        return {m:p4.case(m, batch=64, samples=128, steps=3700, epochs=1,
                          input_copies=2, workers=4, extended=False)
                for m in ("bellec", "frenkel")}
    raise ValueError(stage)


def worker(args):
    out = args.output
    state = dict(status="RUNNING", role=args.role, device=args.device,
                 stage=args.stage, kind=args.kind, root=str(ROOT), cases={})
    try:
        p4.load_modules()
        p4.configure()
        if not p4.torch.cuda.is_available():
            raise RuntimeError("CUDA required; no fallback")
        device = p4.torch.device(args.device)
        if device.type == "cuda":
            p4.torch.cuda.set_device(device)
        state.update(environment=p4.environment(), production_sha256=d.hashes(ROOT,d.PRODUCTION),
                     shared_sha256=d.hashes(ROOT,SHARED))
        imports = {}
        for name, module in tuple(sys.modules.items()):
            if name == "utils" or name.startswith(("utils.", "scripts.", "rsnn_")):
                file = getattr(module, "__file__", None)
                if file:
                    file = Path(file).resolve()
                    if not file.is_relative_to(ROOT):
                        raise RuntimeError("Cross-export import: " + str(file))
                    imports[name] = str(file.relative_to(ROOT))
        if not set(d.PRODUCTION).issubset(imports.values()):
            raise RuntimeError("Missing native production imports")
        state["imports"] = imports
        cases = configs(args.stage)
        if args.stage == "W1":
            if args.case is not None or args.kind != "capture":
                raise ValueError("W1 runs all cases, capture only")
            real = None
        else:
            if args.case not in cases or args.fixture is None:
                raise ValueError("Real stage requires case and fixture")
            if args.stage == "W2b" and (device.type != "cuda" or args.kind == "warmup"):
                raise ValueError("W2b CUDA capture/clean only")
            real = tuple(p4.torch.load(args.fixture, map_location="cpu", weights_only=True))
            if p4.sha(real[0]) != p4.INPUT_HASH or p4.sha(real[1]) != p4.LABEL_HASH:
                raise RuntimeError("Audited fixture differs")
            cases = {args.case:cases[args.case]}
        for name,c in cases.items():
            row = dict(status="RUNNING", config=c)
            try:
                data = p4.synthetic(c) if real is None else real
                row.update(input_sha256=p4.sha(data[0]), labels_sha256=p4.sha(data[1]))
                if c["input_copies"] > 1:
                    with patch.object(p4, "make_layers", d.width_aware_factory()):
                        result = p4.train_arm(c,device,data,capture=args.kind=="capture")
                else:
                    result = p4.train_arm(c,device,data,capture=args.kind=="capture")
                expected = c["epochs"] * math.ceil(c["samples"]/c["batch"])
                if result["updates_expected"] != expected or ("capture" in result) != (args.kind=="capture"):
                    raise AssertionError("Wrong update count or capture mode")
                row.update(status="COMPLETE", result=result)
            except BaseException:
                row.update(status="FAILED", error=traceback.format_exc())
                raise
            finally:
                p4.save(out/(name+".json"),row)
                state["cases"][name] = name+".json"
        state["environment_end"] = p4.environment()
        p4.require_exact(a.stable_environment(state["environment"]),a.stable_environment(state["environment_end"]))
        p4.require_exact(state["production_sha256"],d.hashes(ROOT,d.PRODUCTION))
        p4.require_exact(state["shared_sha256"],d.hashes(ROOT,SHARED))
        state["status"] = "COMPLETE"
    except BaseException:
        state.update(status="FAILED",error=traceback.format_exc())
        raise
    finally:
        p4.save(out/"worker.json",state)


def timing_summary(pairs):
    old = [x["r1"]["wall_seconds"] for x in pairs]
    new = [x["p5"]["wall_seconds"] for x in pairs]
    if min(old+new) <= 0 or not all(math.isfinite(x) for x in old+new):
        raise AssertionError("Invalid elapsed time")
    med_old, med_new = statistics.median(old),statistics.median(new)
    reductions = [100*(1-y/x) for x,y in zip(old,new)]
    spread_old,spread_new = (max(old)-min(old))/med_old,(max(new)-min(new))/med_new
    median_reduction = statistics.median(reductions)
    faster = sum(y<x for x,y in zip(old,new))
    noisy = max(spread_old,spread_new) > .10
    timing_flag = ("REVIEW_VARIABILITY" if noisy else "REVIEW_REGRESSION" if median_reduction < -5
                   else "IMPROVEMENT_SCREEN" if median_reduction >= 5 and faster >= 2 else "NO_CLEAR_BENEFIT")
    return dict(r1_seconds=old,p5_seconds=new,r1_median=med_old,p5_median=med_new,
                r1_range_fraction=spread_old,p5_range_fraction=spread_new,
                paired_reduction_percent=reductions,median_paired_reduction_percent=median_reduction,
                median_paired_speedup=statistics.median(x/y for x,y in zip(old,new)),
                ratio_of_medians=med_old/med_new,r1_samples_per_second=128/med_old,
                p5_samples_per_second=128/med_new,faster_pairs=faster,timing_flag=timing_flag,
                variability_review=noisy,runtime_regression_review=median_reduction < -5)


def memory_summary(pairs, device):
    keys = ("allocated","reserved","peak_allocated","peak_reserved","VmRSS_bytes","VmHWM_bytes")
    rows = {}
    for role in PINS:
        rows[role] = dict(before=[x[role]["memory_before"] for x in pairs],
                          after=[x[role]["memory_after"] for x in pairs])
    maxima = {}
    for role in PINS:
        maxima[role] = {k:max(m[k] for m in rows[role]["after"] if k in m)
                        for k in keys if any(k in m for m in rows[role]["after"])}
    result = dict(samples=rows,max_end_or_peak_bytes=maxima)
    if device.startswith("cuda"):
        if any("peak_allocated" not in m for r in rows.values() for m in r["after"]):
            raise AssertionError("Missing CUDA peak")
        old,new = (maxima[r]["peak_allocated"] for r in PINS)
        if min(old,new)<=0:
            raise AssertionError("Invalid CUDA allocated peak")
        pct=100*(1-new/old)
        result.update(peak_allocated_reduction_percent=pct,peak_allocated_saved_bytes=old-new,
                      memory_flag="IMPROVEMENT_SCREEN" if 100*new<=95*old else
                      "REVIEW_REGRESSION" if 100*new>105*old else "NO_CLEAR_BENEFIT")
    else:
        if any("VmHWM_bytes" not in m or "VmRSS_bytes" not in m
               for r in rows.values() for m in r["after"]):
            raise AssertionError("Missing Linux process RSS/HWM")
        old,new=(maxima[r]["VmHWM_bytes"] for r in PINS)
        result.update(process_hwm_change_percent=100*(new/old-1),
                      memory_flag="REVIEW_PROCESS_HWM" if 100*new>105*old else "DESCRIPTIVE_PROCESS_MEMORY")
    return result


def run(args):
    out = args.output
    report = dict(status="RUNNING", budget=BUDGET, W1={}, W2a={}, W2b={},
                  captures={}, warmups={}, execution_order=[], executed=dict(executions=0,updates=0))
    def save():
        p4.save(out/"comparison.json",report)
    save()
    try:
        identity=source()
        report["source"]=identity
        if p4.file_hash(args.trusted_encoded)!=p4.SOURCE_HASH:
            raise RuntimeError("Audited dataset SHA256 differs")
        p4.load_modules()
        p4.configure()
        if not p4.torch.cuda.is_available():
            raise RuntimeError("CPU and CUDA required")
        report["environment"]=p4.environment()
        report["W0"]=regression(out,identity,report["environment"],args.regression_archive)
        p4.require_exact(identity,source())
        p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(p4.environment()))
        save()
        with tempfile.TemporaryDirectory(prefix="rsnn_p5_cumulative_") as folder:
            tmp=Path(folder)
            roots={r:tmp/r for r in PINS}
            report["verified_blobs"]={r:d.export(rev,roots[r]) for r,rev in PINS.items()}
            for root in roots.values():
                for path in (d.PROBE,PROBE):
                    shutil.copyfile(ROOT/path,root/path)
            production={r:d.hashes(root,d.PRODUCTION) for r,root in roots.items()}
            p4.require_exact(production["p5"],identity["production_sha256"])
            # Hash every exported file, including the deliberate shared helper overlay.
            def manifest(root):
                return {str(p.relative_to(root)):p4.file_hash(p) for p in sorted(root.rglob("*")) if p.is_file()}
            manifests={r:manifest(root) for r,root in roots.items()}
            report.update(exported_production_sha256=production,exported_files_sha256=manifests)
            fixture=tmp/"batch.pt"

            def launch(role,device,stage,kind,name=None,repeat=0):
                root=roots[role]
                case_dir=name or "matrix"
                dest=out/"raw"/stage/device.replace(":","")/case_dir/(kind+"_"+str(repeat))/role
                dest.mkdir(parents=True,exist_ok=False)
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1")
                env.pop("PYTHONPATH",None)
                cmd=[sys.executable,str(root/PROBE),"--worker","--role",role,"--device",device,
                     "--stage",stage,"--kind",kind,"--output",str(dest)]
                if name is not None:
                    cmd+=["--case",name,"--fixture",str(fixture)]
                record=dict(role=role,device=device,stage=stage,kind=kind,case=name,repeat=repeat,
                            raw=str(dest.relative_to(out)),status="STARTED")
                report["execution_order"].append(record)
                save()
                print(stage,device,case_dir,kind,repeat,role,flush=True)
                with (dest/"console.log").open("x") as log:
                    subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                state=json.loads((dest/"worker.json").read_text())
                for k,v in dict(status="COMPLETE",role=role,root=str(root),device=device,
                                stage=stage,kind=kind).items():
                    p4.require_exact(state[k],v)
                p4.require_exact(state["production_sha256"],production[role])
                p4.require_exact(state["shared_sha256"],identity["shared_sha256"])
                p4.require_exact(a.stable_environment(state["environment"]),a.stable_environment(report["environment"]))
                p4.require_exact(a.stable_environment(state["environment_end"]),a.stable_environment(report["environment"]))
                expected=configs(stage) if name is None else {name:configs(stage)[name]}
                if set(state["cases"])!=set(expected):
                    raise AssertionError("Worker cases incomplete")
                rows={k:json.loads((dest/v).read_text()) for k,v in state["cases"].items()}
                for k,row in rows.items():
                    p4.require_exact(row["status"],"COMPLETE")
                    p4.require_exact(row["config"],expected[k])
                    if stage!="W1":
                        p4.require_exact(row["input_sha256"],p4.INPUT_HASH)
                        p4.require_exact(row["labels_sha256"],p4.LABEL_HASH)
                    if ("capture" in row["result"])!=(kind=="capture"):
                        raise AssertionError("Unexpected capture")
                record["status"]="COMPLETE"
                report["executed"]["executions"]+=len(rows)
                report["executed"]["updates"]+=sum(row["result"]["updates_expected"] for row in rows.values())
                save()
                return rows if name is None else rows[name]

            for device in DEVICES:
                old=launch("r1",device,"W1","capture")
                new=launch("p5",device,"W1","capture")
                report["W1"][device]={}
                for name in configs("W1"):
                    a.exact(old[name],new[name],capture=True)
                    report["W1"][device][name]=dict(exact=True,config=old[name]["config"])
                    save()
            data,report["data"]=p4.real_batch(args.trusted_encoded)
            p4.torch.save(data,fixture)
            del data
            # Every long captured pair must pass before any clean measurements.
            arms=[("W2a",device,name) for device in DEVICES for name in p4.MODES]
            arms += [("W2b","cuda:0",name) for name in ("bellec","frenkel")]
            captures={}
            for i,(stage,device,name) in enumerate(arms):
                order=tuple(PINS) if i%2==0 else tuple(reversed(PINS))
                rows={r:launch(r,device,stage,"capture",name) for r in order}
                a.exact(rows["r1"],rows["p5"],capture=True)
                captures[(stage,device,name)]=rows
                report["captures"]["/".join((stage,device,name))]=dict(exact=True,config=rows["r1"]["config"])
                save()
            report["scientific_capture_gate"]="PASS"
            save()

            def clean_pair(stage,device,name,kind,repeat,order):
                rows={r:launch(r,device,stage,kind,name,repeat) for r in order}
                for r in PINS:
                    a.exact(captures[(stage,device,name)][r],rows[r],capture=False)
                a.exact(rows["r1"],rows["p5"],capture=False)
                return {r:rows[r]["result"] for r in PINS}

            for i,(stage,device,name) in enumerate(arms):
                key=device+"/"+name
                order=tuple(PINS) if i%2==0 else tuple(reversed(PINS))
                if stage=="W2a":
                    clean_pair(stage,device,name,"warmup",0,order)
                    report["warmups"][key]=dict(exact_final=True)
                    save()
                    pairs=[]
                    for rep in range(3):
                        pair_order=order if rep%2==0 else tuple(reversed(order))
                        pairs.append(clean_pair(stage,device,name,"clean",rep+1,pair_order))
                        # Partial pairs remain available even if a subsequent arm fails.
                        report["W2a"][key]=dict(config=configs(stage)[name],
                                              exact_final_pairs=len(pairs),pairs=pairs)
                        save()
                    report["W2a"][key].update(timing=timing_summary(pairs),memory=memory_summary(pairs,device))
                else:
                    pair=clean_pair(stage,device,name,"clean",1,order)
                    report["W2b"][key]=dict(config=configs(stage)[name],exact_final_pairs=1,
                                            memory=memory_summary([pair],device))
                save()
            p4.require_exact(manifests,{r:manifest(root) for r,root in roots.items()})
            report["exported_files_end_verified"]=True
        p4.require_exact(report["executed"],dict(executions=144,updates=264))
        if len(report["W2a"])!=8 or len(report["W2b"])!=2:
            raise AssertionError("Incomplete matrix")
        report["source_end"]=source()
        report["environment_end"]=p4.environment()
        p4.require_exact(identity,report["source_end"])
        p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(report["environment_end"]))
        report["status"]="COMPLETE"
        report["disposition"]="READY_FOR_REVIEW"
    except BaseException:
        report.update(status="FAILED",error=traceback.format_exc())
        raise
    finally:
        save()


def make_report(out):
    path=out/"comparison.json"
    dct=json.loads(path.read_text()) if path.exists() else {}
    rc=(out/"exit_status.txt").read_text().strip()
    lines=["# Cumulative P5 versus frozen R1","",
           "Status: "+str(dct.get("status","PREFLIGHT_FAILED"))+"; exit "+rc+
           ". Review required; no automatic acceptance or extension.","",
           "## Scientific and provenance gates","",
           "- R1: "+PINS["r1"],"- P5: "+PINS["p5"],
           "- W0: "+str(dct.get("W0",{}).get("method","not reached"))+
           "; counts: "+str(dct.get("W0",{}).get("counts","unavailable")),
           "- Direct W1 exact cases: "+str(sum(len(v) for v in dct.get("W1",{}).values()))+"/28",
           "- Long captured exact pairs: "+str(len(dct.get("captures",{})))+"/10",
           "- Final exact warmup pairs: "+str(len(dct.get("warmups",{})))+"/8",
           "- Executed budget: "+str(dct.get("executed",{}))+" / 144 executions, 264 updates.",
           "- Full capture gate: "+str(dct.get("scientific_capture_gate","not passed")),
           "- Export end verification: "+str(dct.get("exported_files_end_verified",False)),
           "- Captures compare exposed actual forward histories and per-update gradients, optimizer/master/RNG/metric records. Internal eligibility arrays are not independently materialized by the P4 helper; existing oracle tests cover scoped eligibility mathematics.",
           "- Clean runs compare final scientific records to their captured arms, not every intermediate tensor.",
           "- Data: "+str({k:v for k,v in dct.get("data",{}).items() if k in ("source_sha256","input_sha256","labels_sha256","train_membership_sha256","preprocessing_identifier","held_out_rasterized","held_out_evaluated")}),
           "- Environment: "+str({k:v for k,v in dct.get("environment",{}).items() if k in ("platform","torch","numpy","devices","torch_threads","tf32","matmul_precision")}),
           "", "## Single-copy performance (B128/T3700/H12, FP32 8-bit, seed42)","",
           "| Device / mode | R1 seconds (3) | P5 seconds (3) | Median paired speedup | Median paired reduction | Faster pairs | Samples/s R1 → P5 | Screen |",
           "|---|---|---|---:|---:|---:|---:|---|"]
    completed={k:v for k,v in dct.get("W2a",{}).items() if "timing" in v and "memory" in v}
    csvrows=[]
    for key,v in completed.items():
        t,m=v["timing"],v["memory"]
        fmt=lambda xs:", ".join(f"{x:.4f}" for x in xs)
        lines.append(f"| {key} | {fmt(t['r1_seconds'])} | {fmt(t['p5_seconds'])} | {t['median_paired_speedup']:.3f}x | {t['median_paired_reduction_percent']:.2f}% | {t['faster_pairs']}/3 | {t['r1_samples_per_second']:.2f} → {t['p5_samples_per_second']:.2f} | {t['timing_flag']} |")
        csvrows.append(dict(workload="single_copy",arm=key,r1_median_seconds=t["r1_median"],
                            p5_median_seconds=t["p5_median"],paired_speedup=t["median_paired_speedup"],
                            paired_reduction_percent=t["median_paired_reduction_percent"],
                            faster_pairs=t["faster_pairs"],r1_relative_range=t["r1_range_fraction"],
                            p5_relative_range=t["p5_range_fraction"],r1_samples_per_second=t["r1_samples_per_second"],
                            p5_samples_per_second=t["p5_samples_per_second"],timing_flag=t["timing_flag"],
                            runtime_regression_review=t["runtime_regression_review"],variability_review=t["variability_review"],
                            memory_flag=m["memory_flag"]))
    lines+=["","## Memory (clean native training only)","",
            "| Workload | Device / mode | R1 allocated / reserved peak MiB | P5 allocated / reserved peak MiB | Allocated reduction | R1 / P5 process HWM MiB | Screen |",
            "|---|---|---:|---:|---:|---:|---|"]
    for workload,entries in (("single_copy",completed),("two_copy",dct.get("W2b",{}))):
        for key,v in entries.items():
            m=v["memory"]; old,new=(m["max_end_or_peak_bytes"][r] for r in PINS)
            def mib(n):
                return f"{n/2**20:.3f}" if n is not None else "n/a"
            def gpu(row):
                return mib(row.get("peak_allocated"))+" / "+mib(row.get("peak_reserved"))
            pct=m.get("peak_allocated_reduction_percent")
            reduction="n/a" if pct is None else f"{pct:.2f}%"
            lines.append(f"| {workload} | {key} | {gpu(old)} | {gpu(new)} | {reduction} | {mib(old.get('VmHWM_bytes'))} / {mib(new.get('VmHWM_bytes'))} | {m['memory_flag']} |")
            row=next((x for x in csvrows if x["workload"]==workload and x["arm"]==key),None)
            if row is None:
                row=dict(workload=workload,arm=key,memory_flag=m["memory_flag"]);csvrows.append(row)
            for role,values in (("r1",old),("p5",new)):
                row.update({role+"_"+k:v for k,v in values.items()})
            row.update(peak_allocated_reduction_percent=pct,process_hwm_change_percent=m.get("process_hwm_change_percent"))
    flags=[(x["arm"],x.get("timing_flag"),x.get("memory_flag")) for x in csvrows
           if x.get("runtime_regression_review") or x.get("variability_review") or
           str(x.get("memory_flag","")).startswith("REVIEW")]
    lines+=["","## Assessment and limitations","",
            "- Potential regressions / variability requiring review: "+str(flags),
            "- Improvement screens: "+str([(x["workload"],x["arm"],x.get("timing_flag"),x.get("memory_flag")) for x in csvrows
                                            if "IMPROVEMENT_SCREEN" in (x.get("timing_flag"),x.get("memory_flag"))]),
            "- Timing uses three counterbalanced fresh-process pairs per mode/device. Warmup is a separate fresh-process session warmup, not an in-process steady-state measurement. Native loader, transfers, mandatory checks and optimizer are included; model/fixture setup excluded. No timing claims from captured or two-copy arms.",
            "- Runtime screen: median of paired percent reductions >=5% and >=2/3 faster; >5% deterioration or >10% relative range triggers review, not a significance test. All observations retained. GPU utilization samples in raw worker manifests cannot prove exclusive occupancy.",
            "- CUDA single-copy memory uses maximum of three clean peaks per revision; two-copy uses one observed two-update clean pair per algorithm. Reserved bytes are caching, not live tensor size. Before/after memory and individual peaks are in comparison.json/raw records.",
            "- CPU RSS/HWM are process-wide (including interpreter/setup), not tensor allocator or aggregate worker memory. Reported descriptively; >5% HWM rise flags review.",
            "- Two-copy B64/T3700/H12, two consecutive batches from same audited first128 training rows; only Bellec/Frenkel CUDA. No CPU/BPTT two-copy claim. No held-out use, H50/H450 scaling, convergence, full epochs beyond the scoped fixtures, HPO, compilation, or automatic extensions.",
            "- Preserve P5d local-memory-only caveat, P5e.1 redundant-computation-only acceptance and P5e.2 prior workload-specific memory benefit. Do not sum incremental percentages or infer phase attribution from clean peaks.",
            "- Historical P4 timings are context only. This report uses contemporaneous R1 and P5 measurements on the same backend; no cross-device exactness claim.",
            "- All raw observations, provenance and execution order: comparison.json and raw/. No raw dataset is archived."]
    if dct.get("error"):
        lines+=["","## Failure","","    "+dct["error"].replace("\n","\n    ")]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    fields=list(dict.fromkeys(k for row in csvrows for k in row))
    with (out/"summary.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=fields or ["workload","arm"])
        writer.writeheader();writer.writerows(csvrows)
    if not csvrows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures=out/"figures";figures.mkdir(exist_ok=True)
    def grouped(filename,labels,old,new,ylabel):
        if not labels:return
        fig,ax=plt.subplots(figsize=(max(7,len(labels)*1.25),4.8))
        xs=list(range(len(labels)))
        ax.bar([i-.19 for i in xs],old,.38,label="R1")
        ax.bar([i+.19 for i in xs],new,.38,label="P5")
        ax.set_xticks(xs,labels,rotation=35,ha="right");ax.set_ylabel(ylabel);ax.legend()
        fig.tight_layout();fig.savefig(figures/filename,dpi=150);plt.close(fig)
    names=list(completed)
    if names:
        grouped("runtime.png",names,[completed[k]["timing"]["r1_median"] for k in names],
                [completed[k]["timing"]["p5_median"] for k in names],"Median seconds")
        fig,ax=plt.subplots(figsize=(10,5))
        ax.bar(names,[completed[k]["timing"]["median_paired_speedup"] for k in names])
        ax.axhline(1,color="black",linestyle="--");ax.set_ylabel("Median paired speedup (R1/P5)")
        ax.tick_params(axis="x",rotation=35);fig.tight_layout();fig.savefig(figures/"speedup.png",dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(10,5))
        for i,k in enumerate(names):
            ax.scatter([i]*3,completed[k]["timing"]["paired_reduction_percent"])
        ax.axhline(0,color="black");ax.axhline(5,color="gray",linestyle="--");ax.axhline(-5,color="gray",linestyle="--")
        ax.set_xticks(range(len(names)),names,rotation=35,ha="right");ax.set_ylabel("Paired runtime reduction (%)")
        fig.tight_layout();fig.savefig(figures/"paired_variability.png",dpi=150);plt.close(fig)
    for filename,entries in (("single_copy_cuda_memory.png",completed),("two_copy_cuda_memory.png",dct.get("W2b",{}))):
        keys=[k for k in entries if k.startswith("cuda:")]
        grouped(filename,keys,*[[entries[k]["memory"]["max_end_or_peak_bytes"][r]["peak_allocated"]/2**20 for k in keys] for r in PINS],"Peak allocated MiB")
    with (out/"report.md").open("a") as f:
        f.write("\n## Figures\n\n")
        for p in sorted(figures.glob("*.png")):
            f.write("!["+p.stem+"](figures/"+p.name+")\n\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--trusted-encoded",type=Path)
    parser.add_argument("--regression-archive",type=Path,default=ARCHIVE)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--report",action="store_true")
    parser.add_argument("--role",choices=tuple(PINS))
    parser.add_argument("--device",choices=DEVICES)
    parser.add_argument("--stage",choices=("W1","W2a","W2b"))
    parser.add_argument("--kind",choices=("capture","warmup","clean"))
    parser.add_argument("--case")
    parser.add_argument("--fixture",type=Path)
    args=parser.parse_args()
    args.output=args.output.resolve()
    if args.report:
        make_report(args.output)
    elif args.worker:
        worker(args)
    elif args.trusted_encoded and not (args.output/"comparison.json").exists():
        run(args)
    else:
        parser.error("Trusted encoded file and unique output required")


if __name__=="__main__":
    main()
