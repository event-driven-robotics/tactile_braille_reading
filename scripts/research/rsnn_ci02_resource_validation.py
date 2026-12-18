#!/usr/bin/env python3
"""CI02g: bounded clean-arm runtime/allocator screen, no new capture campaign."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

import rsnn_research_integration_validation as ri
from rsnn_ci02_matched_validation import BASE, CANDIDATE, TREES, sha

p4, a, ROOT = ri.p4, ri.a, ri.ROOT
require = ri.require
PREDECESSOR = "f7f4387cc3554bbf455108ec702d5be59faeea5b"
PREDECESSOR_TREE = "995c25c966b6b2794ea5b53d192e1d917409e727"
MATCHED_SHA = "b9f8c708b0fc932fce03ce1c7370fa609139b038de1c5e6f039634b63f9b129a"
PROBE = "scripts/research/rsnn_ci02_resource_validation.py"
NEURON = "utils/neuron_models.py"
BRANCH = "research/rsnn-ci02-clamp-contract"
MODES = {"cpu": ("bptt_linear", "bptt_exponential"),
         "cuda:0": ("bptt_linear", "bptt_exponential", "bellec", "frenkel")}
REPEATS = 3
MIN_RAM_MIB = 1536
MIN_GPU_MIB = 3072
WAIT_SECONDS = 1800


def workload(mode):
    # Same representative dimensions as P4 W2, but synthetic and clamped.
    # No real dataset, validation or held-out evaluation.
    return p4.case(mode, dtype="float32", batch=128, samples=128, steps=3700,
                   hidden=12, epochs=1, lower=-0.5, bits=8, workers=0,
                   extended=False, seed=42, metric="expected_accuracy")


def headroom(device):
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, val = line.split(":", 1)
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            mem[key+"_KiB"] = int(val.split()[0])
    row = dict(memory=mem, unix_time=time.time())
    require(mem.get("MemAvailable_KiB", 0) >= MIN_RAM_MIB*1024,
            "Insufficient system RAM headroom: "+repr(mem))
    if device == "cuda:0":
        # CUDA_VISIBLE_DEVICES must be unset; this is physical GPU 0.
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", "0",
             "--query-gpu=index,name,memory.free,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], text=True, timeout=15).strip()
        fields = [v.strip() for v in raw.split(",")]
        require(len(fields)==8 and fields[0]=="0", "Unexpected GPU status: "+raw)
        row["gpu_status"] = raw
        row["gpu_free_MiB"] = int(fields[2])
        require(row["gpu_free_MiB"] >= MIN_GPU_MIB,
                "Insufficient GPU headroom: "+raw)
    return row


class BoundedWorker(a.Worker):
    """Reuse the immutable native worker; add a finite wait for each job."""
    def wait(self, path):
        deadline = time.monotonic()+WAIT_SECONDS
        while not path.is_file():
            if self.process.poll() is not None:
                raise RuntimeError(f"{self.role} worker exited; inspect {self.folder}")
            if time.monotonic() >= deadline:
                raise RuntimeError(f"{self.role} worker wait exceeded guard; inspect {self.folder}")
            time.sleep(.1)
        result = json.loads(path.read_text())
        require(result.get("status") != "FAILED", "Worker failure: "+str(path))
        return result


def compare(left,right):
    require(left["status"]==right["status"]=="COMPLETE","Incomplete arm")
    require(left["capture"] is right["capture"] is False,"Unexpected capture arm")
    a.exact(left,right,capture=False)
    for row in (left,right):
        result=row["result"]
        require(result["updates_expected"]==1,"Unexpected update count")
        require(result["native_timing"]["timing_batch_count"]==[1],"Unexpected batch count")
        require(math.isfinite(result["wall_seconds"]) and result["wall_seconds"]>0,
                "Invalid wall time")
        if row["device"]=="cuda:0":
            for key in ("peak_allocated","peak_reserved"):
                require(result["memory_after"].get(key,0)>0,"Missing CUDA peak")


def summary(pairs):
    def times(role,key="wall_seconds"):
        return [p[role]["result"][key] for p in pairs]
    old,new=times("base"),times("candidate")
    ratios=[b/a for a,b in zip(old,new)]
    spread=lambda x:(max(x)-min(x))/statistics.median(x)
    s=dict(base_seconds=old,candidate_seconds=new,paired_ratios=ratios,
           base_median_seconds=statistics.median(old),candidate_median_seconds=statistics.median(new),
           median_paired_ratio=statistics.median(ratios),
           paired_change_percent=100*(statistics.median(ratios)-1),
           relative_range={"base":spread(old),"candidate":spread(new)},
           slower_pairs=sum(b>a for a,b in zip(old,new)),
           noise_flag=max(spread(old),spread(new))>.10,
           material_runtime_regression=statistics.median(ratios)>1.05)
    if pairs[0]["base"]["device"]=="cuda:0":
        for key in ("peak_allocated","peak_reserved"):
            values={role:[p[role]["result"]["memory_after"][key] for p in pairs]
                    for role in ("base","candidate")}
            changes=[100*(b/a-1) for a,b in zip(values["base"],values["candidate"])]
            s[key]=dict(bytes=values,paired_change_percent=changes,
                        median_paired_change_percent=statistics.median(changes),
                        maximum_bytes={r:max(v) for r,v in values.items()},
                        material_increase=statistics.median(changes)>5)
    return s


def controller(args):
    out=args.output.resolve()
    require(not out.is_relative_to(ROOT),"Evidence must be outside CI02 worktree")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="FAILED",budget=dict(configurations=6,warmup_pairs=6,
                   measured_pairs=18,executions=48,updates=48),
                executed=dict(warmup_pairs=0,measured_pairs=0,executions=0,updates=0),
                cases={},headroom=[],thresholds=dict(min_ram_MiB=MIN_RAM_MIB,
                    min_gpu_MiB=MIN_GPU_MIB,wait_seconds=WAIT_SECONDS,
                    material_increase_percent=5,noise_relative_range=.10))
    def save():
        p4.save(out/"resource_report.json",report)
    try:
        require(p4.git("branch","--show-current")==BRANCH,"Wrong branch")
        require(not p4.git("status","--porcelain","--untracked-files=all"),"Dirty checkout")
        require(p4.git("rev-parse","HEAD")==args.expected_head,"Wrong runner HEAD")
        require(p4.git("rev-parse",PREDECESSOR+"^{tree}")==PREDECESSOR_TREE,"Review pin differs")
        require(set(p4.git("diff","--name-status",PREDECESSOR,"HEAD").splitlines())==
                {"A\t"+PROBE,"M\tdocs/rsnn_ci02_clamp_contract.md"},"Unexpected delta")
        require(sha(args.matched_archive)==MATCHED_SHA,"Accepted matched archive differs")
        for rev,tree in TREES.items():
            require(p4.git("rev-parse",rev+"^{tree}")==tree,"Pinned tree differs")
        envdir=Path.home()/".local/share/rsnn-envs/integration-ri-qualified"
        require(Path(sys.executable).absolute()==envdir/".venv/bin/python","Wrong interpreter")
        require(platform.python_version()=="3.11.15","Wrong Python")
        require({n:sha(envdir/n) for n in ri.HOME_ENV_HASHES}==ri.HOME_ENV_HASHES,
                "Manifest differs")
        freeze=subprocess.check_output([sys.executable,"-m","pip","freeze","--all"])
        (out/"live_freeze.txt").write_bytes(freeze)
        require(freeze==(envdir/"environment.txt").read_bytes(),"Live freeze differs")
        with (out/"pip_check.txt").open("x") as f:
            subprocess.run([sys.executable,"-m","pip","check"],stdout=f,stderr=subprocess.STDOUT,check=True)
        require("CUDA_VISIBLE_DEVICES" not in os.environ,"Unset CUDA_VISIBLE_DEVICES for GPU 0")
        for name,val in dict(PYTHONHASHSEED="0",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                             MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1").items():
            require(os.environ.get(name)==val,"Unexpected environment variable "+name)
        require("PYTHONPATH" not in os.environ,"Unset PYTHONPATH")
        with (out/"native_control.log").open("x") as f:
            subprocess.run([sys.executable,".github/scripts/check_clamp_boundary.py",
                            "--version","2.13.0","--require-accepted"],cwd=ROOT,
                           stdout=f,stderr=subprocess.STDOUT,check=True)
        report.update(head=args.expected_head,trees=TREES,matched_sha=MATCHED_SHA,
                      probe_sha=sha(Path(__file__)),manifest_hashes=ri.HOME_ENV_HASHES)
        save()
        with tempfile.TemporaryDirectory(prefix="ci02_resource_") as tmp:
            roots={role:Path(tmp)/role for role in ("base","candidate")}
            report["verified_blobs"]={role:ri.export(rev,roots[role]) for role,rev
                                     in (("base",BASE),("candidate",CANDIDATE))}
            old,new=report["verified_blobs"]["base"],report["verified_blobs"]["candidate"]
            require({p for p in old if old[p]!=new.get(p)}=={NEURON},
                    "Existing source delta differs")
            save()
            index=0
            for device,modes in MODES.items():
                folder=out/device.replace(":","")
                folder.mkdir()
                # Two isolated resident workers, only one training at a time.
                # Historical workers empty unused GPU cache between jobs.
                report["headroom"].append(dict(stage="before_workers",device=device,
                                                **headroom(device)))
                save()
                with ExitStack() as stack:
                    workers={}
                    for role,root in roots.items():
                        w=BoundedWorker(root,role,device,folder/role,None,
                                        report["verified_blobs"][role][NEURON])
                        stack.callback(w.close)
                        workers[role]=w
                        require(w.info["environment"]["torch"]=="2.13.0+cu130" and
                                w.info["environment"]["cuda_build"]=="13.0" and
                                w.info["environment"]["cuda_available"] and
                                w.info["environment"]["torch_threads"]==2 and
                                w.info["environment"]["tf32"] is False and
                                w.info["environment"]["matmul_precision"]=="highest",
                                "Worker environment differs")
                    p4.require_exact(a.stable_environment(workers["base"].info["environment"]),
                                     a.stable_environment(workers["candidate"].info["environment"]))
                    for mode in modes:
                        c=workload(mode)
                        key=device+"/"+mode
                        row=dict(config=c,pairs=[],status="RUNNING")
                        report["cases"][key]=row
                        save()
                        first=("base","candidate") if index%2==0 else ("candidate","base")
                        index+=1
                        for i in range(REPEATS+1):
                            tag="warmup" if i==0 else "pair"+str(i)
                            # Warmup uses reversed first measured order.
                            order=first if i%2==1 else first[::-1]
                            pair=dict(order=list(order),tag=tag)
                            if i==0:
                                row["warmup"]=pair
                            else:
                                row["pairs"].append(pair)
                            save()
                            for role in order:
                                print(key,tag,role,flush=True)
                                report["headroom"].append(dict(stage="before_arm",case=key,tag=tag,
                                                                role=role,**headroom(device)))
                                save()
                                result=workers[role].run(mode+"_"+tag,c,capture=False,real=False)
                                pair[role]=result
                                report["executed"]["executions"]+=1
                                report["executed"]["updates"]+=result["result"]["updates_expected"]
                                save()
                            compare(pair["base"],pair["candidate"])
                            if i==0:
                                report["executed"]["warmup_pairs"]+=1
                            else:
                                for role in roots:
                                    compare(row["warmup"][role],pair[role])
                                report["executed"]["measured_pairs"]+=1
                            pair["exact"]=True
                            save()
                        row["summary"]=summary(row["pairs"])
                        row["status"]="COMPLETE"
                        print(key,json.dumps(row["summary"]),flush=True)
                        save()
                for role,rev in (("base",BASE),("candidate",CANDIDATE)):
                    require(ri.verify_tree(roots[role],ri.tracked(rev))==report["verified_blobs"][role],
                            "Export changed")
        require(report["executed"]==dict(warmup_pairs=6,measured_pairs=18,executions=48,updates=48),
                "Budget differs")
        require(p4.git("rev-parse","HEAD")==args.expected_head and
                not p4.git("status","--porcelain","--untracked-files=all"),"Source changed")
        report["status"]="COMPLETE_READY_FOR_REVIEW"
    except BaseException:
        report["failure"]=traceback.format_exc()
        raise
    finally:
        save()
        print("RESOURCE STATUS:",report["status"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-head",required=True)
    parser.add_argument("--matched-archive",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    controller(parser.parse_args())


if __name__=="__main__":
    main()
