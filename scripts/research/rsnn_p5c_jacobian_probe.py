#!/usr/bin/env python3
"""P5c: independent R1/P5b/candidate exports; exact-first local screening."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import shutil
import subprocess
import traceback
import rsnn_p5a_refractory_probe as a
import rsnn_p4_reference_probe as p4

PREDECESSOR = "6c10b5ca429bbc4906f4d33bda6adfb219fe2e59"
CANDIDATE = "42b4b41e5a2559f50adaa784894d04366c526050"
HARNESS_BASE = "7a15ecea48aa993322709339ba1b7b9f8c05a0f1"
PRODUCTION = ("utils/neuron_models.py","utils/snn.py","utils/train_snn.py")
HELPERS = (a.PROBE,"scripts/research/rsnn_p4_reference_probe.py")
ROOT = p4.ROOT
# Explicitly approved 2026-12-16 retention of P5c as code simplification.
RETAINED_SCREEN_SHA256 = "e9844c23c197e30b61a1fc0020f2000097b01da3456f2a782c58b97caaa72b2e"
SCREEN_CONTROLLER_SHA256 = "506125404214dc832f2e4f22a72ae32bbd25b09d437f3bf8a03d76603889b607"

def export(rev, folder):
    # Reuse the accepted blob-verifying extraction, changing only its pin
    # in this controller process. Worker processes import their own sources.
    old = a.PIN
    try:
        a.PIN = rev
        return a.extract_reference(folder)
    finally:
        a.PIN = old

def source():
    if p4.git("branch", "--show-current") != "research/rsnn-performance":
        raise RuntimeError("Wrong branch")
    if p4.git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("Clean checkout required")
    changed=p4.git("diff","--name-only",CANDIDATE,"HEAD").splitlines()
    allowed={"scripts/research/rsnn_p5c_jacobian_probe.py",
             "scripts/research/run_rsnn_p5c_jacobian_validation.sh"}
    if any(p not in allowed and not (p.endswith(".md") and
           (p.startswith("docs/") or "/" not in p)) for p in changed):
        raise RuntimeError("Unexpected change from P5c pin: "+str(changed))
    if p4.git("diff","--name-only",HARNESS_BASE,"HEAD","--",*HELPERS):
        raise RuntimeError("Accepted measurement helpers changed")
    if p4.git("diff","--name-only",PREDECESSOR,CANDIDATE,"--","utils")!="utils/train_snn.py":
        raise RuntimeError("P5c must modify only train_snn.py in production")
    return dict(head=p4.git("rev-parse","HEAD"), reference=p4.PIN,
                predecessor=PREDECESSOR, candidate=CANDIDATE,
                production_sha256={path:p4.file_hash(ROOT/path) for path in PRODUCTION},
                helper_sha256={path:p4.file_hash(ROOT/path) for path in HELPERS},
                controller_sha256=p4.file_hash(Path(__file__)),
                lock_sha256=p4.file_hash(ROOT/"poetry.lock"))

def scientific_source(value):
    return {k:v for k,v in value.items() if k!="head"}

def w1_cases():
    return {k:c for k,c in p4.cases_w1().items()
            if c["mode"] in ("bellec","frenkel")}

def verify_targeted(folder):
    counts=a.junit_counts(folder/"targeted.xml")
    if counts["tests"]!=595 or any(counts[k] for k in ("failures","errors","skipped")):
        raise AssertionError("Targeted oracle suite incomplete: "+str(counts))
    return counts

def explicit_stats(pairs):
    # Reuse the accepted calculation, not the historical baseline label.
    result=a.stats([dict(r1=p["p5b"],candidate=p["candidate"]) for p in pairs])
    return {(k.replace("r1_","p5b_") if k.startswith("r1_") else k):
            ({("p5b" if role=="r1" else role):v for role,v in value.items()}
             if k in ("peak_allocated","peak_reserved") else value)
            for k,value in result.items()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-encoded",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repeats",type=int,choices=(3,5),default=3)
    parser.add_argument("--cpu-confirm",action="store_true")
    parser.add_argument("--block-size",type=int,choices=(1,5),default=1)
    parser.add_argument("--screen-report",type=Path)
    parser.add_argument("--mode",choices=("bellec","frenkel"))
    args=parser.parse_args()
    if args.block_size != 1 and not args.cpu_confirm:
        parser.error("Block timing is CPU confirmation only")
    args.output=args.output.resolve()
    if args.output.exists(): raise FileExistsError(args.output)
    report=dict(status="RUNNING",source=source(),W1={},W2={},repeats=args.repeats,block_size=args.block_size)
    p4.save(args.output,report)
    try:
        if args.cpu_confirm:
            if not args.screen_report: raise ValueError("Retained screen required")
            previous=json.loads(args.screen_report.read_text())
            screen_hash=p4.file_hash(args.screen_report)
            retained=screen_hash==RETAINED_SCREEN_SHA256
            if previous["status"]!="COMPLETE":
                raise ValueError("Screen incomplete")
            old_source=scientific_source(previous["source"])
            new_source=scientific_source(report["source"])
            if retained:
                if previous["disposition"]!="INCONCLUSIVE_EXTEND_TARGETED":
                    raise ValueError("Unexpected approved retention screen disposition")
                if old_source.pop("controller_sha256")!=SCREEN_CONTROLLER_SHA256:
                    raise ValueError("Unexpected historical controller identity")
                new_source.pop("controller_sha256")
                report["retention_policy"]="user_approved_code_simplification_no_cuda_speedup_claim"
                if args.mode is not None and args.mode!="frenkel":
                    raise ValueError("Approved retention confirmation is CPU Frenkel only")
                if (args.repeats,args.block_size)!=(3,5):
                    raise ValueError("Approved retention budget is three five-update blocks")
                args.mode="frenkel"
            elif previous["disposition"] not in ("PROMISING","NO_CLEAR_BENEFIT"):
                raise ValueError("Review screen before confirmation")
            p4.require_exact(old_source,new_source)
            if set(previous["W2"])!={"bellec","frenkel"} or any(
                not row["exact"] or len(row["pairs"])!=3 or row["summary"]["material_runtime_regression"]
                for row in previous["W2"].values()):
                raise ValueError("Incomplete or regressing CUDA screen")
            if set(previous["W1"])!={"cpu","cuda:0"} or any(set(rows)!=set(w1_cases()) or not all(row["exact"] for row in rows.values()) for rows in previous["W1"].values()):
                raise ValueError("Incomplete screen scientific evidence")
            report["targeted_tests"]=verify_targeted(args.screen_report.parent)
            p4.require_exact(report["targeted_tests"],previous["targeted_tests"])
            report["screen_report_sha256"]=p4.file_hash(args.screen_report)
            if args.mode is None:
                args.mode=max(previous["W2"],key=lambda k:previous["W2"][k]["summary"]["reduction"])
        else:
            report["targeted_tests"]=verify_targeted(args.output.parent)
        p4.load_modules()
        p4.configure()
        report["environment"]=p4.environment()
        if args.cpu_confirm:
            p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(previous["environment"]))
        with tempfile.TemporaryDirectory(prefix="rsnn_p5c_") as tmp:
            tmp=Path(tmp)
            roots={k:tmp/k for k in ("r1","p5b","candidate")}
            report["verified_blobs"]={k:export(rev,roots[k]) for k,rev in
                (("r1",p4.PIN),("p5b",PREDECESSOR),("candidate",CANDIDATE))}
            report["exported_production_sha256"]={role:{path:p4.file_hash(root/path) for path in PRODUCTION} for role,root in roots.items()}
            p4.require_exact(report["exported_production_sha256"]["candidate"],report["source"]["production_sha256"])
            # All workers use the same accepted measurement/controller files.
            for root in roots.values():
                for path in (a.PROBE,"scripts/research/rsnn_p4_reference_probe.py"):
                    shutil.copyfile(ROOT/path,root/path)
            from contextlib import ExitStack
            def workers(stack, roles, device, folder, data):
                result={}
                for role in roles:
                    root=roots[role]
                    w=a.Worker(root,role,device,folder/role,data,p4.file_hash(root/a.PRODUCTION))
                    stack.callback(w.close)
                    result[role]=w
                first=next(iter(result.values()))
                for w in result.values():
                    p4.require_exact(a.stable_environment(first.info["environment"]),
                                     a.stable_environment(w.info["environment"]))
                return result
            for device in (() if args.cpu_confirm else ("cpu","cuda:0")):
                rows=report["W1"][device]={}
                with ExitStack() as stack:
                    ws=workers(stack,roots,device,args.output.parent/"correctness"/device.replace(":",""),None)
                    for name,c in w1_cases().items():
                        results={k:w.run(name,c,capture=True,real=False) for k,w in ws.items()}
                        for k in ("r1","p5b"): a.exact(results[k],results["candidate"],capture=True)
                        rows[name]=dict(exact=True,config=c)
                        p4.save(args.output,report)
            data,report["data"]=p4.real_batch(args.trusted_encoded)
            fixture=tmp/"batch.pt"
            p4.torch.save(data,fixture)
            del data
            with ExitStack() as stack:
                ws=workers(stack,("p5b","candidate"),("cpu" if args.cpu_confirm else "cuda:0"),args.output.parent/"timings",fixture)
                for mode in ((args.mode,) if args.mode else ("bellec","frenkel")):
                    c=p4.cases_w2()[mode]
                    diag={k:w.run(mode+"_diagnostic",c,capture=True,real=True) for k,w in ws.items()}
                    a.exact(diag["p5b"],diag["candidate"],capture=True)
                    for k,w in ws.items(): a.exact(diag[k],w.run(mode+"_warmup",c,capture=False,real=True),capture=False)
                    row=report["W2"][mode]=dict(pairs=[],exact=True)
                    for i in range(args.repeats):
                        order=("p5b","candidate") if i%2==0 else ("candidate","p5b")
                        pair=dict(index=i+1,order=order)
                        for k in order:
                            samples=[]
                            for j in range(args.block_size):
                                result=ws[k].run(f"{mode}_pair{i+1}_update{j+1}",c,capture=False,real=True)
                                a.exact(diag[k],result,capture=False)
                                rr=result["result"]
                                samples.append(dict(seconds=rr["wall_seconds"],memory=rr["memory_after"]))
                            memory={key:max(sample["memory"][key] for sample in samples)
                                    for key in samples[0]["memory"]
                                    if isinstance(samples[0]["memory"][key],(int,float))}
                            pair[k]=dict(seconds=sum(x["seconds"] for x in samples),memory=memory,samples=samples)
                        row["pairs"].append(pair)
                        p4.save(args.output,report)
                    summary=explicit_stats(row["pairs"])
                    row["summary"]=summary
                    row["block_size"]=args.block_size
                    row["baseline"]="p5b"
                    peaks=summary["peak_allocated"]
                    row["memory_reduction"]=1-peaks["candidate"]/peaks["p5b"] if peaks["p5b"] else None
                    p4.save(args.output,report)
            end={role:{path:p4.file_hash(root/path) for path in PRODUCTION} for role,root in roots.items()}
            p4.require_exact(report["exported_production_sha256"],end)
        p4.require_exact(report["source"],source())
        p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(p4.environment()))
        report["status"]="COMPLETE"
        rows=list(report["W2"].values())
        report["disposition"]=("INCONCLUSIVE_EXTEND_TARGETED" if any(r["summary"]["noisy"] for r in rows)
            else "REVIEW_REGRESSION" if any(r["summary"]["material_runtime_regression"] for r in rows)
            else "CONFIRMATION_READY_FOR_REVIEW" if args.cpu_confirm
            else "PROMISING" if any(r["summary"]["qualifies"] for r in rows)
            else "NO_CLEAR_BENEFIT")
    except BaseException:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output,report)

if __name__=="__main__":
    main()
