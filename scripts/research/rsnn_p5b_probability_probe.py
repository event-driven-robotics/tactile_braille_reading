#!/usr/bin/env python3
"""P5b screen: independent source exports, exact replay, incremental timing."""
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

PREDECESSOR = "3a5c0600925f71ec98d19383847b262dbe5e82f9"
CANDIDATE = "6c10b5ca429bbc4906f4d33bda6adfb219fe2e59"
ROOT = p4.ROOT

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
    if p4.git("diff", "--name-only", CANDIDATE, "HEAD", "--", "utils", "poetry.lock"):
        raise RuntimeError("Candidate production or lock differs from pin")
    return dict(head=p4.git("rev-parse","HEAD"), reference=p4.PIN,
                predecessor=PREDECESSOR, candidate=CANDIDATE,
                lock_sha256=p4.file_hash(ROOT/"poetry.lock"))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-encoded",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repeats",type=int,choices=(3,5),default=3)
    parser.add_argument("--cpu-confirm",action="store_true")
    parser.add_argument("--block-size",type=int,choices=(1,5),default=1)
    parser.add_argument("--screen-report",type=Path)
    args=parser.parse_args()
    if args.block_size != 1 and not args.cpu_confirm:
        parser.error("Block timing is CPU confirmation only")
    args.output=args.output.resolve()
    if args.output.exists(): raise FileExistsError(args.output)
    report=dict(status="RUNNING",source=source(),W1={},W2={})
    p4.save(args.output,report)
    try:
        if args.cpu_confirm:
            if not args.screen_report: raise ValueError("Retained screen required")
            previous=json.loads(args.screen_report.read_text())
            if previous["status"]!="COMPLETE" or previous["disposition"]!="NO_CLEAR_BENEFIT" or previous["source"]["candidate"]!=CANDIDATE:
                raise ValueError("Unexpected screen identity or disposition")
            if set(previous["W1"])!={"cpu","cuda:0"} or any(len(rows)!=14 or not all(row["exact"] for row in rows.values()) for rows in previous["W1"].values()):
                raise ValueError("Incomplete screen scientific evidence")
            a.require_junit(args.screen_report.parent/"targeted.xml",5)
            report["screen_report_sha256"]=p4.file_hash(args.screen_report)
        p4.load_modules()
        p4.configure()
        report["environment"]=p4.environment()
        with tempfile.TemporaryDirectory(prefix="rsnn_p5b_") as tmp:
            tmp=Path(tmp)
            roots={k:tmp/k for k in ("r1","p5a","candidate")}
            report["verified_blobs"]={k:export(rev,roots[k]) for k,rev in
                (("r1",p4.PIN),("p5a",PREDECESSOR),("candidate",CANDIDATE))}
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
                    for name,c in p4.cases_w1().items():
                        results={k:w.run(name,c,capture=True,real=False) for k,w in ws.items()}
                        for k in ("r1","p5a"): a.exact(results[k],results["candidate"],capture=True)
                        rows[name]=dict(exact=True,config=c)
                        p4.save(args.output,report)
            data,report["data"]=p4.real_batch(args.trusted_encoded)
            fixture=tmp/"batch.pt"
            p4.torch.save(data,fixture)
            del data
            with ExitStack() as stack:
                ws=workers(stack,("p5a","candidate"),("cpu" if args.cpu_confirm else "cuda:0"),args.output.parent/"timings",fixture)
                for mode in (("frenkel",) if args.cpu_confirm else ("bellec","frenkel")):
                    c=p4.cases_w2()[mode]
                    diag={k:w.run(mode+"_diagnostic",c,capture=True,real=True) for k,w in ws.items()}
                    a.exact(diag["p5a"],diag["candidate"],capture=True)
                    for k,w in ws.items(): a.exact(diag[k],w.run(mode+"_warmup",c,capture=False,real=True),capture=False)
                    row=report["W2"][mode]=dict(pairs=[],exact=True)
                    for i in range(args.repeats):
                        order=("p5a","candidate") if i%2==0 else ("candidate","p5a")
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
                            pair["r1" if k=="p5a" else k]=dict(seconds=sum(x["seconds"] for x in samples),memory=memory,samples=samples)
                        row["pairs"].append(pair)
                        p4.save(args.output,report)
                    summary=a.stats(row["pairs"])
                    # Historical stats helper calls its baseline r1; here it is P5a.
                    row["summary"]=summary
                    row["block_size"]=args.block_size
                    row["baseline"]="p5a"
                    peaks=summary["peak_allocated"]
                    row["memory_reduction"]=1-peaks["candidate"]/peaks["r1"] if peaks["r1"] else None
                    p4.save(args.output,report)
        p4.require_exact(report["source"],source())
        p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(p4.environment()))
        report["status"]="COMPLETE"
        rows=list(report["W2"].values())
        report["disposition"]=("INCONCLUSIVE_EXTEND_TARGETED" if any(r["summary"]["noisy"] for r in rows)
            else "REVIEW_REGRESSION" if any(r["summary"]["material_runtime_regression"] for r in rows)
            else "CONFIRMATION_READY_FOR_REVIEW" if args.cpu_confirm
            else "PROMISING" if any(r["summary"]["qualifies"] or (r["memory_reduction"] or 0)>=.05 for r in rows)
            else "NO_CLEAR_BENEFIT")
    except BaseException:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output,report)

if __name__=="__main__":
    main()
