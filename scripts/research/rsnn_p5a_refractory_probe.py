#!/usr/bin/env python3
"""P5a: independent R1/candidate exact replay and paired timing screen."""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET

import rsnn_p4_reference_probe as p4

ROOT = p4.ROOT
PIN = p4.PIN
P4 = "aa4cbb11cb7cfc467fd8dd9bcf717bde40286c4c"
P50 = "d95f6cf4e1a8190bd6aeaff78a271f2dfbf7ba22"
PRODUCTION = "utils/neuron_models.py"
TEST = "scripts/tests/test_rsnn_p5a_refractory.py"
PROBE = "scripts/research/rsnn_p5a_refractory_probe.py"
RUNNER = "scripts/research/run_rsnn_p5a_refractory_validation.sh"
OLDER = set(p4.HARNESS) | {
    "scripts/research/rsnn_p5_memory_probe.py",
    "scripts/research/run_rsnn_p5_memory_validation.sh",
}
MODES = ("bptt_exponential", "frenkel")
OLD = """        batch_slice[batch_slice > 0.0] -= 1
        batch_slice[spk > 0.0] = ref_per_value
        self.ref_per_tensor[:current_batch_size,
                            :current_neurons] = batch_slice"""
NEW = """        # P5a: fixed-shape operations avoid materializing dynamic index lists.
        # Subtract only from positive counters (including preserving negative
        # values), then reset emitted-spike entries. The slice aliases the
        # original tensor; rows/columns outside it remain untouched.
        batch_slice.sub_((batch_slice > 0.0).to(batch_slice.dtype))
        if spk.shape != batch_slice.shape:
            raise IndexError("Spike mask must match the refractory counter slice")
        batch_slice.masked_fill_(spk > 0.0, ref_per_value)"""


def git_bytes(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def identity():
    if p4.git("branch", "--show-current") != "research/rsnn-performance":
        raise RuntimeError("Expected research/rsnn-performance")
    if p4.git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("Clean checkout required; do not discard local changes")
    head = p4.git("rev-parse", "HEAD")
    paths = p4.git("diff", "--name-only", "--no-renames", PIN, head).splitlines()
    allowed = OLDER | {PRODUCTION, TEST, PROBE, RUNNER}
    if any(p not in allowed and not (p.endswith(".md") and
           (p.startswith("docs/") or "/" not in p)) for p in paths):
        raise RuntimeError("Unexpected source change: "+str(paths))
    old = git_bytes("show", PIN+":"+PRODUCTION).decode("utf-8")
    if old.count(OLD) != 2 or (ROOT/PRODUCTION).read_bytes() != old.replace(OLD, NEW).encode("utf-8"):
        raise RuntimeError("Production diff is not exactly the two approved P5a updates")
    for path in sorted(OLDER):
        rev = P4 if path in p4.HARNESS else P50
        if (ROOT/path).read_bytes() != git_bytes("show", rev+":"+path):
            raise RuntimeError("Previously accepted harness modified: "+path)
    return dict(reference=PIN, candidate=head, changed_paths=paths,
                reference_production_sha256=hashlib.sha256(old.encode("utf-8")).hexdigest(),
                candidate_production_sha256=p4.file_hash(ROOT/PRODUCTION),
                harness_sha256={p:p4.file_hash(ROOT/p) for p in sorted(OLDER|{TEST,PROBE,RUNNER})},
                lock_sha256=p4.file_hash(ROOT/"poetry.lock") if (ROOT/"poetry.lock").is_file() else None)


def extract_reference(folder):
    """Export the pinned source, not a second training module in this process."""
    folder.mkdir()
    with subprocess.Popen(["git","-C",str(ROOT),"archive","--format=tar",PIN,"utils","scripts"],
                          stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode="r|") as archive:
            archive.extractall(folder,filter="data")
        if proc.wait():
            raise RuntimeError("Pinned git archive failed")
    count=0
    for entry in git_bytes("ls-tree","-r","-z",PIN,"--","utils","scripts").split(b"\0"):
        if not entry:
            continue
        header,name=entry.split(b"\t",1)
        mode,kind,blob=header.split()
        if kind!=b"blob":
            raise RuntimeError("Unexpected non-blob source entry")
        path=folder/os.fsdecode(name)
        data=os.fsencode(os.readlink(path)) if mode==b"120000" else path.read_bytes()
        actual=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if actual!=blob.decode():
            raise RuntimeError("Reference archive blob mismatch: "+str(path))
        count+=1
    # The approved P4 measurement helper and this harness are deliberately
    # shared; all actual production modules come from their own revision.
    for name in ("scripts/research/rsnn_p4_reference_probe.py",PROBE):
        shutil.copyfile(ROOT/name,folder/name)
    return count


def stable_environment(env):
    return {k:v for k,v in env.items() if k!="gpu_status"}


def scientific_source(source):
    # Documentation-only closure/assessment commits may follow the screen.
    return {k:v for k,v in source.items() if k not in ("candidate","changed_paths")}


def junit_counts(path):
    root=ET.parse(path).getroot()
    suites=[root] if root.tag=="testsuite" else root.findall("testsuite")
    return {k:sum(int(s.get(k,0)) for s in suites) for k in ("tests","failures","errors","skipped")}


def require_junit(path,expected):
    counts=junit_counts(path)
    if counts!={"tests":expected,"failures":0,"errors":0,"skipped":0}:
        raise AssertionError("Unexpected regression counts: "+str(counts))
    return counts


def worker(args):
    p4.load_modules()
    p4.configure()
    torch=p4.torch
    device=torch.device(args.device)
    if device.type=="cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required; no fallback")
        torch.cuda.set_device(device)
    imported={}
    for name,module in tuple(sys.modules.items()):
        if not (name=="utils" or name.startswith(("utils.","scripts.","rsnn_"))):
            continue
        file=getattr(module,"__file__",None)
        if file:
            path=Path(file).resolve()
            if not path.is_relative_to(ROOT):
                raise RuntimeError("Cross-checkout import: "+str(path))
            imported[name]=str(path.relative_to(ROOT))
    if Path(sys.modules["utils.neuron_models"].__file__).resolve()!=ROOT/PRODUCTION:
        raise RuntimeError("Wrong neuron implementation imported")
    data=None
    if args.data:
        data=tuple(torch.load(args.data,map_location="cpu",weights_only=True))
        if p4.sha(data[0])!=p4.INPUT_HASH or p4.sha(data[1])!=p4.LABEL_HASH:
            raise RuntimeError("Worker audited input identity mismatch")
    p4.save(args.ready,dict(environment=p4.environment(),root=str(ROOT),
                            imports=imported,production_sha256=p4.file_hash(ROOT/PRODUCTION),
                            measurement_sha256=p4.file_hash(ROOT/"scripts/research/rsnn_p4_reference_probe.py")))
    for line in sys.stdin:
        job=json.loads(line)
        path=Path(job["output"])
        if path.exists():
            raise FileExistsError(path)
        row=dict(status="RUNNING",config=job["config"],capture=job["capture"],
                 role=args.role,device=args.device)
        try:
            values=data if job["real"] else p4.synthetic(job["config"])
            if values is None:
                raise RuntimeError("Missing real fixture")
            row.update(input_sha256=p4.sha(values[0]),labels_sha256=p4.sha(values[1]))
            row["result"]=p4.train_arm(job["config"],device,values,capture=job["capture"])
            row["status"]="COMPLETE"
        except BaseException:
            row["status"]="FAILED"
            row["error"]=traceback.format_exc()
            p4.save(path,row)
            raise
        # Idle resident worker must release unused cached GPU allocations.
        # No allocator cleanup is part of the measured training boundary.
        if device.type=="cuda":
            p4.sync(device)
            torch.cuda.empty_cache()
        p4.save(path,row)


class Worker:
    def __init__(self,root,role,device,folder,data,expected):
        self.role=role
        self.folder=folder
        self.folder.mkdir(parents=True,exist_ok=False)
        self.ready=folder/"environment.json"
        self.log=(folder/"console.log").open("x")
        cmd=[sys.executable,str(root/PROBE),"--worker","--role",role,
             "--device",device,"--ready",str(self.ready)]
        if data is not None:
            cmd+=["--data",str(data)]
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH",None)
        try:
            self.process=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.PIPE,
                                          stdout=self.log,stderr=subprocess.STDOUT,text=True)
        except BaseException:
            self.log.close()
            raise
        try:
            self.info=self.wait(self.ready)
            if self.info["root"]!=str(root) or self.info["production_sha256"]!=expected:
                raise RuntimeError("Worker source identity mismatch")
            if self.info["measurement_sha256"]!=p4.file_hash(ROOT/"scripts/research/rsnn_p4_reference_probe.py"):
                raise RuntimeError("Worker measurement implementation differs")
        except BaseException:
            self.close()
            raise

    def wait(self,path):
        while not path.is_file():
            if self.process.poll() is not None:
                raise RuntimeError(f"{self.role} worker failed; see {self.folder/'console.log'}")
            time.sleep(.1)
        result=json.loads(path.read_text())
        if result.get("status")=="FAILED":
            raise RuntimeError(f"{self.role} job failed; retained {path}")
        return result

    def run(self,key,config,*,capture,real):
        print(self.role,key,flush=True)
        path=self.folder/(key+".json")
        self.process.stdin.write(json.dumps(dict(output=str(path),config=config,
                                                 capture=capture,real=real))+"\n")
        self.process.stdin.flush()
        return self.wait(path)

    def close(self):
        try:
            if self.process.stdin:
                try:
                    self.process.stdin.close()
                except BrokenPipeError:
                    pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            self.log.close()


@contextmanager
def pair_workers(ref,device,folder,data,source):
    with ExitStack() as stack:
        workers={}
        for role,root,expected in (("r1",ref,source["reference_production_sha256"]),
                                   ("candidate",ROOT,source["candidate_production_sha256"])):
            w=Worker(root,role,device,folder/role,data,expected)
            stack.callback(w.close)
            workers[role]=w
        p4.require_exact(stable_environment(workers["r1"].info["environment"]),
                         stable_environment(workers["candidate"].info["environment"]))
        yield workers


def exact(a,b,*,capture):
    for k in ("input_sha256","labels_sha256","config"):
        p4.require_exact(a[k],b[k])
    p4.require_exact(a["result"]["scientific"],b["result"]["scientific"])
    if capture:
        p4.require_exact(a["result"]["capture"],b["result"]["capture"])


def w1_cases(stage):
    all_cases=p4.cases_w1()
    stress=("linear_binary_filtered","exponential_unquantized_filtered",
            "bellec_autaptic","frenkel_autaptic_frozen")
    screen={k:c for k,c in all_cases.items() if k.endswith("_float32") or k in stress}
    screen.update(ref_zero=p4.case("bptt_exponential",refractory=0),
                  ref_none=p4.case("frenkel",refractory=None),
                  ref_one=p4.case("bellec",refractory=1))
    return screen if stage=="screen" else {k:c for k,c in all_cases.items() if k not in screen}


def w1(args,report,ref,source):
    cases=w1_cases(args.stage)
    report["W1"]={}
    for device in ("cpu","cuda:0"):
        tag=device.replace(":","")
        folder=args.output.parent/"correctness"/tag
        report["W1"][device]={}
        with pair_workers(ref,device,folder,None,source) as workers:
            for name,c in cases.items():
                row=dict(config=c,status="RUNNING")
                report["W1"][device][name]=row
                p4.save(args.output,report)
                a=workers["r1"].run(name,c,capture=True,real=False)
                b=workers["candidate"].run(name,c,capture=True,real=False)
                exact(a,b,capture=True)
                row.update(status="COMPLETE",exact=True,updates=a["result"]["updates_expected"],
                           input_sha256=a["input_sha256"],labels_sha256=a["labels_sha256"])
                p4.save(args.output,report)


def stats(pairs):
    a=[p["r1"]["seconds"] for p in pairs]
    b=[p["candidate"]["seconds"] for p in pairs]
    ratios=[y/x for x,y in zip(a,b)]
    med=statistics.median(ratios)
    spread=lambda v:(max(v)-min(v))/statistics.median(v)
    faster=sum(y<x for x,y in zip(a,b))
    return dict(n=len(pairs),r1_median=statistics.median(a),candidate_median=statistics.median(b),
                r1_min=min(a),r1_max=max(a),candidate_min=min(b),candidate_max=max(b),
                r1_q1=float(p4.np.percentile(a,25)),r1_q3=float(p4.np.percentile(a,75)),
                candidate_q1=float(p4.np.percentile(b,25)),candidate_q3=float(p4.np.percentile(b,75)),
                median_paired_ratio=med,reduction=1-med,faster_pairs=faster,
                r1_relative_range=spread(a),candidate_relative_range=spread(b),
                noisy=max(spread(a),spread(b))>.10,
                qualifies=(1-med>=.05 and faster>=math.ceil(2*len(pairs)/3)),
                material_runtime_regression=med>1.05,
                peak_allocated={role:max(p[role]["memory"].get("peak_allocated",0) for p in pairs)
                                if "peak_allocated" in pairs[0][role]["memory"] else None
                                for role in ("r1","candidate")},
                peak_reserved={role:max(p[role]["memory"].get("peak_reserved",0) for p in pairs)
                                if "peak_reserved" in pairs[0][role]["memory"] else None
                                for role in ("r1","candidate")})


def w2(args,report,ref,source,data):
    device="cuda:0" if args.stage=="screen" else "cpu"
    folder=args.output.parent/"timings"/device.replace(":","")
    report["W2"]={}
    with pair_workers(ref,device,folder,data,source) as workers:
        # Keep the two worker processes resident, but never execute two
        # training arms concurrently. Each keeps only its own CUDA context
        # and releases unused allocator cache between jobs.
        for mode in args.modes:
            c=p4.cases_w2()[mode]
            row=dict(config=c,status="RUNNING",pairs=[],device=device)
            report["W2"][mode]=row
            p4.save(args.output,report)
            diagnostic={role:w.run(mode+"_diagnostic",c,capture=True,real=True)
                        for role,w in workers.items()}
            exact(diagnostic["r1"],diagnostic["candidate"],capture=True)
            row["exact_captured"]=True
            for role,w in workers.items():
                warm=w.run(mode+"_warmup",c,capture=False,real=True)
                exact(diagnostic[role],warm,capture=False)
            row["exact_warmup"]=True
            p4.save(args.output,report)
            for i in range(args.repeats):
                order=("r1","candidate") if i%2==0 else ("candidate","r1")
                pair=dict(index=i+1,order=list(order))
                for role in order:
                    result=workers[role].run(f"{mode}_pair{i+1}",c,capture=False,real=True)
                    exact(diagnostic[role],result,capture=False)
                    r=result["result"]
                    pair[role]=dict(seconds=r["wall_seconds"],memory=r["memory_after"],
                                    exact_final=True)
                row["pairs"].append(pair)
                p4.save(args.output,report)
            row["summary"]=stats(row["pairs"])
            row["status"]="COMPLETE"
            p4.save(args.output,report)


def report_markdown(folder):
    path=folder/"comparison.json"
    lines=["# P5a — R1 refractory counter comparison","",
           "Frozen R1: "+PIN,"No reference promotion or automatic candidate acceptance.",""]
    for name in ("targeted","full"):
        junit=folder/(name+".xml")
        if junit.exists():
            lines.append(name+" JUnit: "+str(junit_counts(junit)))
    if path.exists():
        d=json.loads(path.read_text())
        lines += ["Status: "+d["status"],"Stage: "+d["stage"],
                  "Candidate: "+d["source"]["candidate"],
                  "Disposition: "+d.get("disposition","INCOMPLETE"),"",
                  "## Scientific replay"]
        for dev,cases in d.get("W1",{}).items():
            lines.append(f"- {dev}: {sum(r['status']=='COMPLETE' for r in cases.values())}/{len(cases)} complete exact W1 cases")
        lines+=["","## Paired performance",
                "| Mode | Device | R1 median s | Candidate median s | Paired reduction | Faster pairs | Noise flag |",
                "|---|---|---:|---:|---:|---:|---|"]
        for mode,row in d.get("W2",{}).items():
            if "summary" not in row:
                continue
            s=row["summary"]
            lines.append(f"| {mode} | {row['device']} | {s['r1_median']:.4f} | {s['candidate_median']:.4f} | {s['reduction']:.1%} | {s['faster_pairs']}/{s['n']} | {s['noisy']} |")
        if "error" in d:
            lines+=["","Failure:","","    "+d["error"].replace("\n","\n    ")]
    else:
        lines.append("No comparison JSON; inspect targeted test and preflight logs.")
    lines+=["","Three paired repetitions are a screening baseline, not a significance test.",
            "Raw measured samples, peak allocated/reserved memory, environment, exact captures and failures are retained.",
            "The two independent workers are resident but execute serially; idle CUDA context memory can affect free memory.",
            "No held-out evaluation, P5b implementation or automatic acceptance."]
    (folder/"report.md").write_text("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("screen","confirm"),default="screen")
    parser.add_argument("--trusted-encoded",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--repeats",type=int,choices=(3,5),default=3)
    parser.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    parser.add_argument("--screen-report",type=Path)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--role")
    parser.add_argument("--device")
    parser.add_argument("--ready",type=Path)
    parser.add_argument("--data",type=Path)
    args=parser.parse_args()
    if args.worker:
        worker(args)
        return
    if args.report:
        report_markdown(args.report)
        return
    if not args.output or not args.trusted_encoded:
        parser.error("--output and --trusted-encoded required")
    args.output=args.output.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    if len(set(args.modes))!=len(args.modes):
        parser.error("Duplicate timing modes")
    source=identity()
    p4.load_modules()
    p4.configure()
    if not p4.torch.cuda.is_available():
        raise RuntimeError("P5a requires CUDA and CPU; no fallback")
    report=dict(status="RUNNING",stage=args.stage,source=source,
                environment=p4.environment(),repeats=args.repeats)
    p4.save(args.output,report)
    try:
        if args.stage=="screen":
            report["targeted_tests"]=require_junit(args.output.parent/"targeted.xml",76)
        if args.stage=="confirm":
            if not args.screen_report:
                raise ValueError("Confirm requires the retained promising screen report")
            previous=json.loads(args.screen_report.read_text())
            if previous.get("status")!="COMPLETE" or previous.get("disposition")!="PROMISING":
                raise ValueError("Screen must be promising before confirmation")
            p4.require_exact(scientific_source(source),scientific_source(previous["source"]))
            p4.require_exact(previous["targeted_tests"],require_junit(args.screen_report.parent/"targeted.xml",76))
            if set(previous["W1"])!={"cpu","cuda:0"} or any(
                    set(cases)!=set(w1_cases("screen")) or any(not r.get("exact") for r in cases.values())
                    for cases in previous["W1"].values()):
                raise ValueError("Screen W1 evidence incomplete")
            p4.require_exact(stable_environment(report["environment"]),
                             stable_environment(previous["environment"]))
            args.modes=[max((k for k,r in previous["W2"].items() if r["summary"]["qualifies"]),
                            key=lambda k:previous["W2"][k]["summary"]["reduction"])]
            report["screen_report_sha256"]=p4.file_hash(args.screen_report)
        with tempfile.TemporaryDirectory(prefix="rsnn_p5a_disposable_") as temporary:
            tmp=Path(temporary)
            ref=tmp/"R1"
            report["verified_reference_blobs"]=extract_reference(ref)
            p4.save(args.output,report)
            w1(args,report,ref,source)
            data,report["data"]=p4.real_batch(args.trusted_encoded)
            # Disposable audited tensor fixture, never in the evidence ZIP.
            fixture=tmp/"training_batch.pt"
            p4.torch.save(data,fixture)
            del data
            p4.save(args.output,report)
            w2(args,report,ref,source,fixture)
        summaries=[r["summary"] for r in report["W2"].values()]
        if any(s["noisy"] for s in summaries):
            report["disposition"]="INCONCLUSIVE_EXTEND_TARGETED"
        elif any(s["material_runtime_regression"] for s in summaries):
            report["disposition"]="REVIEW_REGRESSION"
        elif args.stage=="confirm":
            report["disposition"]="CONFIRMATION_READY_FOR_REVIEW"
        elif any(s["qualifies"] for s in summaries):
            report["disposition"]="PROMISING"
        else:
            report["disposition"]="NO_CLEAR_BENEFIT"
        report["source_end"]=identity()
        report["environment_end"]=p4.environment()
        p4.require_exact(source,report["source_end"])
        p4.require_exact(stable_environment(report["environment"]),
                         stable_environment(report["environment_end"]))
        report["status"]="COMPLETE"
    except BaseException:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output,report)


if __name__=="__main__":
    main()
