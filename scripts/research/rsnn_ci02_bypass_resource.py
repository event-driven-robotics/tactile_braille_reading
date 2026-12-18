#!/usr/bin/env python3
"""CI02g.1b: compare accepted custom clamp with temporary source-only bypass."""
import argparse
from contextlib import ExitStack
import difflib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import traceback

import rsnn_ci02_resource_validation as resource

p4, a, ri, ROOT = resource.p4, resource.a, resource.ri, resource.ROOT
require, sha = ri.require, resource.sha
BASE = "bf81766cc6ad135a0cb6d7a87beb53c8c0261657"
TREE = "21eabccb71d19894447292f864e237667ae514c5"
NEURON = "utils/neuron_models.py"
BLOB = "eb69f863221ff937ca9bcbb70b5c350ee37df642"
PROBE = "scripts/research/rsnn_ci02_bypass_resource.py"
SCIENCE_SHA = "00cfb7fc5e0c6a49b6351135d0103e5924eaf8702e774d0dbf02d8c3bd593d9c"
DEVICE = "cuda:0"
MODES = ("bellec", "frenkel")
HELPER = """def _clamp_membrane_min(membrane_drive, lower_bound):
    if not torch.is_grad_enabled() or not membrane_drive.requires_grad:
        return torch.clamp_min(membrane_drive, lower_bound)
    return _MembraneClampMin.apply(membrane_drive, lower_bound)


"""
ANCHOR = "def _saturating_linear_leak("
OLD = "membrane_drive = _MembraneClampMin.apply("
NEW = "membrane_drive = _clamp_membrane_min("


def transform(root, out):
    path = root / NEURON
    original = path.read_bytes()
    source = original.decode("utf-8")
    require(source.count(ANCHOR)==1 and source.count(OLD)==2 and
            "_clamp_membrane_min" not in source, "Source anchors differ")
    changed = source.replace(ANCHOR, HELPER+ANCHOR).replace(OLD, NEW)
    require(changed.replace(HELPER, "").replace(NEW, OLD)==source, "Inverse source mismatch")
    compile(changed, str(path), "exec")
    path.write_bytes(changed.encode("utf-8"))
    (out/"experimental_source.diff").write_text("".join(difflib.unified_diff(
        source.splitlines(keepends=True), changed.splitlines(keepends=True),
        fromfile="custom/"+NEURON,tofile="bypass/"+NEURON)))
    return original,sha(path)


def preflight(args,out):
    require(p4.git("branch","--show-current")==resource.BRANCH,"Wrong branch")
    require(p4.git("rev-parse","HEAD")==args.expected_head,"Wrong head")
    require(not p4.git("status","--porcelain","--untracked-files=all"),"Dirty checkout")
    require(p4.git("rev-parse",BASE+"^{tree}")==TREE and
            p4.git("rev-parse","HEAD:"+NEURON)==BLOB,"Source identity differs")
    require(set(p4.git("diff","--name-status",BASE,"HEAD").splitlines())==
            {"A\t"+PROBE,"M\tdocs/rsnn_ci02_clamp_contract.md"},"Unexpected delta")
    require(sha(args.science_archive)==SCIENCE_SHA,"Bypass science archive differs")
    envdir=Path.home()/".local/share/rsnn-envs/integration-ri-qualified"
    require(Path(sys.executable).absolute()==envdir/".venv/bin/python" and
            platform.python_version()=="3.11.15","Wrong interpreter")
    require({n:sha(envdir/n) for n in ri.HOME_ENV_HASHES}==ri.HOME_ENV_HASHES,
            "Manifest differs")
    freeze=subprocess.check_output([sys.executable,"-m","pip","freeze","--all"])
    (out/"live_freeze.txt").write_bytes(freeze)
    require(freeze==(envdir/"environment.txt").read_bytes(),"Live freeze differs")
    with (out/"pip_check.txt").open("x") as f:
        subprocess.run([sys.executable,"-m","pip","check"],stdout=f,stderr=subprocess.STDOUT,check=True)
    for name,val in dict(PYTHONHASHSEED="0",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                         MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1").items():
        require(os.environ.get(name)==val,"Unexpected environment variable "+name)
    require("CUDA_VISIBLE_DEVICES" not in os.environ and "PYTHONPATH" not in os.environ,
            "Unset CUDA_VISIBLE_DEVICES and PYTHONPATH")
    with (out/"native_control.log").open("x") as f:
        subprocess.run([sys.executable,".github/scripts/check_clamp_boundary.py",
                        "--version","2.13.0","--require-accepted"],cwd=ROOT,
                       stdout=f,stderr=subprocess.STDOUT,check=True)
    return dict(head=args.expected_head,base=BASE,tree=TREE,production_blob=BLOB,
                science_sha=SCIENCE_SHA,probe_sha=sha(Path(__file__)),
                manifests=ri.HOME_ENV_HASHES)


def controller(args):
    out=args.output.resolve()
    require(not out.is_relative_to(ROOT),"Evidence outside worktree")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="FAILED",budget=dict(configurations=2,warmup_pairs=2,
                   measured_pairs=6,executions=16,updates=16),
                executed=dict(warmup_pairs=0,measured_pairs=0,executions=0,updates=0),
                roles={"base":"accepted custom","candidate":"temporary source bypass"},
                cases={},headroom=[],thresholds=dict(benefit_percent=5,
                    noise_relative_range=.10,material_increase_percent=5))
    def save():
        p4.save(out/"report.json",report)
    try:
        report["provenance"]=preflight(args,out)
        save()
        with tempfile.TemporaryDirectory(prefix="ci02_bypass_resource_") as tmp:
            roots={role:Path(tmp)/role for role in ("base","candidate")}
            verified={role:ri.export(BASE,root) for role,root in roots.items()}
            require(verified["base"]==verified["candidate"],"Initial exports differ")
            original,experimental_hash=transform(roots["candidate"],out)
            report["verified_blobs"]=verified
            report["experimental_neuron_sha256"]=experimental_hash
            report["experimental_diff_sha256"]=sha(out/"experimental_source.diff")
            expected={role:dict(v) for role,v in verified.items()}
            expected["candidate"][NEURON]=experimental_hash
            for role,root in roots.items():
                actual={name:sha(root/name) for name in expected[role]
                        if not (root/name).is_symlink()}
                require(all(actual[name]==expected[role][name] for name in actual),
                        "Export content differs")
            report["headroom"].append(dict(stage="before_workers",**resource.headroom(DEVICE)))
            save()
            with ExitStack() as stack:
                workers={}
                for role,root in roots.items():
                    w=resource.BoundedWorker(root,role,DEVICE,out/role,None,expected[role][NEURON])
                    stack.callback(w.close)
                    workers[role]=w
                    env=w.info["environment"]
                    require(env["torch"]=="2.13.0+cu130" and env["cuda_build"]=="13.0"
                            and env["cuda_available"] and env["torch_threads"]==2
                            and env["tf32"] is False and env["matmul_precision"]=="highest",
                            "Worker environment differs")
                p4.require_exact(a.stable_environment(workers["base"].info["environment"]),
                                 a.stable_environment(workers["candidate"].info["environment"]))
                for idx,mode in enumerate(MODES):
                    c=resource.workload(mode)
                    row=dict(config=c,pairs=[],status="RUNNING")
                    report["cases"][mode]=row
                    first=("base","candidate") if idx==0 else ("candidate","base")
                    for i in range(4):
                        tag="warmup" if i==0 else "pair"+str(i)
                        order=first if i%2==1 else first[::-1]
                        pair=dict(tag=tag,order=list(order))
                        if i==0:
                            row["warmup"]=pair
                        else:
                            row["pairs"].append(pair)
                        save()
                        for role in order:
                            print(mode,tag,role,flush=True)
                            report["headroom"].append(dict(stage="before_arm",mode=mode,
                                               tag=tag,role=role,**resource.headroom(DEVICE)))
                            save()
                            result=workers[role].run(mode+"_"+tag,c,capture=False,real=False)
                            pair[role]=result
                            report["executed"]["executions"]+=1
                            report["executed"]["updates"]+=result["result"]["updates_expected"]
                            save()
                        resource.compare(pair["base"],pair["candidate"])
                        if i==0:
                            report["executed"]["warmup_pairs"]+=1
                        else:
                            for role in roots:
                                resource.compare(row["warmup"][role],pair[role])
                            report["executed"]["measured_pairs"]+=1
                        pair["exact"]=True
                        save()
                    s=resource.summary(row["pairs"])
                    s["faster_pairs"]=sum(x<1 for x in s["paired_ratios"])
                    s["benefit_screen"]=(s["median_paired_ratio"]<=.95 and
                          s["faster_pairs"]>=2 and not s["noise_flag"] and
                          not any(s[k]["material_increase"] for k in ("peak_allocated","peak_reserved")))
                    row.update(summary=s,status="COMPLETE")
                    print(mode,json.dumps(s),flush=True)
                    save()
            require(sha(roots["candidate"]/NEURON)==experimental_hash,"Experimental source changed")
            (roots["candidate"]/NEURON).write_bytes(original)
            for role,root in roots.items():
                require(ri.verify_tree(root,ri.tracked(BASE))==verified[role],"Export changed")
        require(report["executed"]==dict(warmup_pairs=2,measured_pairs=6,executions=16,updates=16),
                "Budget differs")
        require(p4.git("rev-parse","HEAD")==args.expected_head and
                not p4.git("status","--porcelain","--untracked-files=all"),"Source changed")
        report["status"]="COMPLETE_READY_FOR_REVIEW"
    except BaseException:
        report["failure"]=traceback.format_exc()
        raise
    finally:
        save()
        print("BYPASS RESOURCE STATUS:",report["status"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-head",required=True)
    parser.add_argument("--science-archive",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    controller(parser.parse_args())


if __name__=="__main__":
    main()
