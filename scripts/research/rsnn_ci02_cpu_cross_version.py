#!/usr/bin/env python3
"""CI02h CPU-only gate; never initialize CUDA, never run CUDA tests."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import traceback
from unittest.mock import patch
import xml.etree.ElementTree as ET

# This must precede torch import in every controller/test process.
if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("CPU-only gate requires CUDA_VISIBLE_DEVICES=''")
import torch

COUNTS = {"availability_queries": 0, "device_count_queries": 0, "blocked_calls": []}
GUARDS = []


def unavailable(*args, **kwargs):
    COUNTS["availability_queries"] += 1
    return False


def zero_devices(*args, **kwargs):
    COUNTS["device_count_queries"] += 1
    return 0


def blocked(name):
    def reject(*args, **kwargs):
        COUNTS["blocked_calls"].append(name)
        raise RuntimeError("CI02h CPU-only CUDA guard: " + name)
    return reject


def install_guard():
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized before guard")
    torch.cuda.is_available = unavailable
    torch.cuda.device_count = zero_devices
    for owner, prefix, names in (
        (torch.cuda, "torch.cuda.", ("_lazy_init", "init", "current_device",
            "set_device", "get_device_properties", "synchronize", "mem_get_info")),
        (torch._C, "torch._C.", ("_cuda_init", "_cuda_getDeviceCount",
            "_cuda_getDevice", "_cuda_setDevice", "_cuda_getDeviceProperties",
            "_cuda_synchronize")),
    ):
        for name in names:
            if hasattr(owner, name):
                guard = blocked(prefix+name)
                setattr(owner, name, guard)
                GUARDS.append((owner,name,guard,prefix+name))


install_guard()

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import rsnn_ci02_cross_version as cross
import rsnn_ci02_primitive_probe as primitive

require, git, sha = cross.require, cross.git, cross.sha
numeric_equal, member, KEYS = cross.numeric_equal, cross.member, cross.KEYS
PRIMITIVE_REPORT_SHA = cross.PRIMITIVE_REPORT_SHA
BASE = "3a4b021767054507b184d364573fcc93c6916bea"
TREE = "d300e5405df599ff093108c24499783c52c347fc"
PROBE = "scripts/research/rsnn_ci02_cpu_cross_version.py"
EXPERIMENTAL_SHA = "9b8252a978f9dd17883b54b79f12abb8a0aaea910658b6761286949cac80e047"
DRIVER_SHA = "23ba3900b53501b5ce5573b1b316cf05f446e47728fa4524962a97ca605cf0f8"
CPU_IDS_SHA = "fcc8a042231537c0b46339c4513f85123643ea6c3ac56a5487b2f7e63df496d4"
PRODUCTION_IDS_SHA = "7ff739db16b342eb8811f2f4795655718ff3a479061c2251063ac36ae329073f"
BOUNDARY_IDS_SHA = "11998288791772bb580baa2a147badeab2aa7a70166cbf8d213310bacf70108d"
ENV = cross.Q.parent / "ci02h-torch216-nLac4shk"


def guard_state():
    return dict(**COUNTS, initialized=torch.cuda.is_initialized(),
                visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                availability_guard_intact=torch.cuda.is_available is unavailable,
                count_guard_intact=torch.cuda.device_count is zero_devices,
                guarded_entrypoints=[full for _,_,_,full in GUARDS],
                changed_guards=[full for owner,name,guard,full in GUARDS
                                if getattr(owner,name,None) is not guard])


def assert_guard():
    state=guard_state()
    require(not state["initialized"] and not state["blocked_calls"] and
            state["visible_devices"]=="" and state["availability_guard_intact"] and
            state["count_guard_intact"] and not state["changed_guards"],
            "CUDA guard violated: "+repr(state))


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def preflight(args,out):
    require(git("branch","--show-current")==cross.focused.BRANCH,"Wrong branch")
    require(git("rev-parse","HEAD")==args.expected_head and
            not git("status","--porcelain","--untracked-files=all"),"Wrong or dirty checkout")
    require(git("rev-parse",BASE+"^{tree}")==TREE,"Predecessor tree differs")
    require(set(git("diff","--name-status","--no-renames",BASE,"HEAD").splitlines())==
            {"A\t"+PROBE,"M\tdocs/rsnn_ci02_clamp_contract.md"},"Unexpected delta")
    for path,blob in cross.PROTECTED.items():
        require(git("rev-parse","HEAD:"+path)==blob,"Protected blob differs: "+path)
    for path,digest in ((args.primitive_archive,cross.PRIMITIVE_SHA),
                        (args.focused_archive,cross.FOCUSED_SHA),
                        (args.driver_archive,DRIVER_SHA)):
        require(sha(path)==digest,"Evidence digest differs: "+str(path))
    require(Path(sys.executable).absolute()==ENV/".venv/bin/python" and
            Path(sys.prefix).resolve()==(ENV/".venv").resolve() and
            sys.prefix!=sys.base_prefix,"Wrong existing experimental interpreter")
    require("include-system-site-packages = false" in
            (ENV/".venv/pyvenv.cfg").read_text().lower(),"System packages enabled")
    require(platform.python_version()=="3.11.15" and
            str(torch.__version__)=="2.16.0+cu132" and torch.version.cuda=="13.2",
            "Wrong Python/PyTorch build")
    for name,val in dict(PYTHONHASHSEED="0",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                         MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1").items():
        require(os.environ.get(name)==val,"Unexpected environment variable "+name)
    require("PYTHONPATH" not in os.environ and "PYTHONHOME" not in os.environ,
            "Unexpected import override")
    old=cross.qualified_state()
    new=cross.freeze(sys.executable)
    require(hashlib.sha256(new).hexdigest()==EXPERIMENTAL_SHA and
            new==(ENV/"environment.txt").read_bytes(),"Experimental inventory differs")
    (out/"qualified_freeze_before.txt").write_bytes(old)
    (out/"experimental_freeze_before.txt").write_bytes(new)
    require(cross.focused.command([sys.executable,"-m","pip","check"],
            out/"pip_check.txt")==0,"Experimental pip check failed")
    assert_guard()
    return dict(head=args.expected_head,tree=git("rev-parse","HEAD^{tree}"),
                source_blobs=cross.PROTECTED,python=sys.executable,
                python_version=platform.python_version(),torch=str(torch.__version__),
                cuda_build=torch.version.cuda,qualified_freeze_sha=hashlib.sha256(old).hexdigest(),
                experimental_freeze_sha=EXPERIMENTAL_SHA,probe_sha=sha(Path(__file__)),
                scope="CPU_ONLY",cuda="BLOCKED_RUNTIME_INITIALIZATION")


def ids_from_archive(args,out):
    raw=member(args.focused_archive,"/existing_oracles/nodeids.txt")
    require(hashlib.sha256(raw).hexdigest()==cross.ORACLE_IDS_SHA,"Historical oracle IDs differ")
    ids=raw.decode().splitlines()
    require(len(ids)==len(set(ids))==608,"Unexpected historical oracle identities")
    cpu=[i for i in ids if "cuda:0" not in i]
    raw_cpu=("\n".join(cpu)+"\n").encode()
    require(len(cpu)==306 and hashlib.sha256(raw_cpu).hexdigest()==CPU_IDS_SHA,
            "Historical CPU oracle identities differ")
    production=member(args.focused_archive,"/production_primitive/nodeids.txt")
    require(hashlib.sha256(production).hexdigest()==PRODUCTION_IDS_SHA,"Historical production IDs differ")
    boundary=[i for i in production.decode().splitlines()
              if "::test_independent_inclusive_backward[" in i and i.endswith("-cpu]")]
    raw_boundary=("\n".join(boundary)+"\n").encode()
    require(len(boundary)==2 and hashlib.sha256(raw_boundary).hexdigest()==BOUNDARY_IDS_SHA,
            "Historical independent boundary identities differ")
    for name,data in (("existing_oracles",raw_cpu),("independent_boundary",raw_boundary)):
        folder=out/name
        folder.mkdir()
        (folder/"expected_nodeids.txt").write_bytes(data)
    return {"independent_boundary":2,"existing_oracles":306}


def matrix(args,out):
    from utils.neuron_models import _MembraneClampMin
    raw=member(args.primitive_archive,"/primitive/report.json")
    require(hashlib.sha256(raw).hexdigest()==PRIMITIVE_REPORT_SHA,"Historical primitive report differs")
    old=json.loads(raw)
    require(old["status"]=="COMPLETE_READY_FOR_REVIEW","Historical probe incomplete")
    ref={tuple(row[k] for k in KEYS):row for row in old["cases"]}
    require(len(ref)==len(old["cases"])==432,"Historical case identity differs")
    ref={key:row for key,row in ref.items() if key[0]=="cpu"}
    require(len(ref)==216,"Historical CPU case identity differs")
    rows,failures,diagnostic_differences=[],[],[]
    seen=set()
    with patch.object(primitive,"OPS",{"native":primitive.native,
                                        "explicit":_MembraneClampMin.apply}):
        for device in ("cpu",):
            for dtype in (torch.float32,torch.float64):
                for bound in (-.5,.5,0.,-0.,-.1,.1):
                    for kind,x,h in primitive.fixtures(dtype,device,bound):
                        for layout in ("contiguous","noncontiguous"):
                            a,g=(x,h) if layout=="contiguous" else (x.T,h.T)
                            for mode in ("grad","no_grad","no_requires_grad","inference"):
                                if kind=="invalid_upstream" and mode!="grad":
                                    continue
                                key=(device,str(dtype),repr(bound),kind,layout,mode)
                                require(key in ref and key not in seen,"Unexpected primitive identity")
                                seen.add(key)
                                oracle,results=primitive.run_case(a,g,bound,mode)
                                previous=ref[key]
                                row=dict(zip(KEYS,key),upstream=primitive.snapshot(g),
                                         oracle=oracle,results=results)
                                errors=[]
                                n,e=results["native"],results["explicit"]
                                if "error" in n or "error" in e:
                                    errors.append("primitive exception")
                                else:
                                    if not n["graph_expected"] or not e["graph_expected"]:
                                        errors.append("graph mismatch")
                                    if n["input"]!=e["input"] or n["forward"]!=e["forward"]:
                                        errors.append("same-version native forward/input mismatch")
                                    for field in ("forward","gradient"):
                                        expected=oracle[field]
                                        actual=e[field]
                                        if expected is None:
                                            if actual is not None:
                                                errors.append("unexpected gradient")
                                        elif not numeric_equal(actual,expected):
                                            errors.append("independent scalar "+field+" mismatch")
                                    # Full raw historical bits/strides; no numerical tolerance.
                                    # Finite differences fail. Nonfinite diagnostic differences
                                    # are preserved as explicit review findings, not scientific passes.
                                    differences=[f for f in ("input","forward","gradient","requires_grad")
                                                 if e[f]!=previous["results"]["custom"][f]]
                                    if row["upstream"]!=previous["upstream"]:
                                        differences.append("upstream")
                                    if differences:
                                        if kind=="finite":
                                            errors.append("historical exact mismatch: "+",".join(differences))
                                        else:
                                            diagnostic_differences.append(dict(key=key,fields=differences))
                                    if kind=="finite" and mode=="grad":
                                        rounded=torch.tensor(bound,dtype=dtype).item()
                                        expected=[float(v) if float(u)>rounded else 0.
                                                  for u,v in zip(n["input"]["values"],row["upstream"]["values"])]
                                        if [float(v) for v in n["gradient"]["values"]]!=expected:
                                            errors.append("native strict convention differs")
                                row["errors"]=errors
                                rows.append(row)
                                if errors:
                                    failures.append(dict(key=key,errors=errors))
    require(seen==set(ref),"Incomplete primitive matrix")
    result=dict(cases=rows,failures=failures,diagnostic_differences=diagnostic_differences,
                counts={"total":len(rows),"finite":sum(r["kind"]=="finite" for r in rows),
                        "native_explicit_gradient_bit_differences":sum(
                            r["mode"]=="grad" and "error" not in r["results"]["explicit"] and
                            "error" not in r["results"]["native"] and
                            r["results"]["native"]["gradient"]!=r["results"]["explicit"]["gradient"]
                            for r in rows)})
    (out/"primitive_matrix.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return {k:v for k,v in result.items() if k!="cases"}



def pytest_worker(folder):
    # Both collection and execution occur within this already guarded process.
    import pytest
    ids=(folder/"expected_nodeids.txt").read_text().splitlines()
    require(ids and len(ids)==len(set(ids)) and all("cuda" not in i.lower() for i in ids),
            "Invalid CPU selection")
    class Inventory:
        def pytest_collection_finish(self,session):
            actual=sorted(item.nodeid for item in session.items)
            (folder/"collected_nodeids.txt").write_text("\n".join(actual)+"\n")
            if actual!=sorted(ids):
                pytest.exit("Historical CPU collection identity mismatch",returncode=1)
            assert_guard()
    rc=1
    try:
        rc=int(pytest.main(["-p","no:cacheprovider","-q","-o","junit_family=xunit1",
                            "--junitxml",str(folder/"junit.xml"),*ids],
                           plugins=[Inventory()]))
        assert_guard()
    finally:
        save(folder/"cuda_guard.json",guard_state())
    return rc


def run_group(name,count,out):
    folder=out/name
    with (folder/"execution.log").open("x") as log:
        proc=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),
                             "--pytest-worker",str(folder)],cwd=ROOT,
                            stdout=log,stderr=subprocess.STDOUT)
    expected=(folder/"expected_nodeids.txt").read_text().splitlines()
    guard=json.loads((folder/"cuda_guard.json").read_text()) if (folder/"cuda_guard.json").exists() else None
    result=dict(exit_code=proc.returncode,expected=count,guard=guard,passed=False)
    if (folder/"collected_nodeids.txt").exists() and (folder/"junit.xml").exists():
        collected=(folder/"collected_nodeids.txt").read_text().splitlines()
        cases=ET.parse(folder/"junit.xml").getroot().findall(".//testcase")
        executed=[c.get("file","")+"::"+c.get("name","") for c in cases]
        outcomes={k:sum(c.find(k) is not None for c in cases) for k in ("failure","error","skipped")}
        result.update(collected=len(collected),executed=len(executed),outcomes=outcomes,
                      exact_nodeids=sorted(expected)==sorted(collected)==sorted(executed),
                      collection_sha256=sha(folder/"collected_nodeids.txt"),
                      junit_sha256=sha(folder/"junit.xml"))
        result["passed"]=(proc.returncode==0 and len(cases)==count and
                           result["exact_nodeids"] and not any(outcomes.values()) and
                           guard is not None and not guard["initialized"] and
                           not guard["blocked_calls"] and guard["visible_devices"]=="" and
                           guard["availability_guard_intact"] and guard["count_guard_intact"] and
                           not guard["changed_guards"])
    return result


def controller(args):
    out=args.output.resolve()
    require(not out.is_relative_to(ROOT),"Evidence outside worktree")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="FAILED",scope="CPU_ONLY",cuda="BLOCKED_RUNTIME_INITIALIZATION",
                groups={})
    try:
        report["provenance"]=preflight(args,out)
        groups=ids_from_archive(args,out)
        report["selection"]=dict(existing_oracles=306,independent_boundary=2,
            cuda_oracles_deferred=302,cuda_independent_boundary_deferred=2,
            cpu_primitive_cases=216,cuda_primitive_cases_deferred=216,
            existing_oracle_ids_sha=CPU_IDS_SHA,boundary_ids_sha=BOUNDARY_IDS_SHA)
        save(out/"report.json",report)
        torch.set_num_threads(2)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        # Run original diagnostic in this guarded process, not unguarded subprocess.
        with (out/"native_cpu_control.log").open("x") as log:
            from contextlib import redirect_stdout, redirect_stderr
            with redirect_stdout(log),redirect_stderr(log),patch.object(
                    sys,"argv",["check_clamp_boundary.py","--version","2.16.0"]):
                runpy.run_path(str(ROOT/".github/scripts/check_clamp_boundary.py"),run_name="__main__")
        with patch.object(cross,"DEVICES",("cpu",)):
            report["controls"]=cross.controls()
        save(out/"controls.json",report["controls"])
        require(len(report["controls"])==2 and all(
                    r["native"]==dict(forward=[-.5,-.5,-.25],gradient=[0.,0.,1.]) and
                    r["explicit"]==dict(forward=[-.5,-.5,-.25],gradient=[0.,1.,1.])
                    for r in report["controls"]),"CPU boundary control differs; review")
        report["primitive"]=matrix(args,out)
        require(not report["primitive"]["failures"],"CPU primitive gate failed")
        assert_guard()
        for name,count in groups.items():
            print("CPU-only group:",name,flush=True)
            result=run_group(name,count,out)
            report["groups"][name]=result
            print(json.dumps(result,indent=2),flush=True)
            require(result["passed"],"CPU oracle group failed: "+name)
        after=cross.qualified_state()
        new=cross.freeze(sys.executable)
        (out/"qualified_freeze_after.txt").write_bytes(after)
        (out/"experimental_freeze_after.txt").write_bytes(new)
        require(after==(out/"qualified_freeze_before.txt").read_bytes() and
                new==(out/"experimental_freeze_before.txt").read_bytes(),"Environment changed")
        require(git("rev-parse","HEAD")==args.expected_head and
                not git("status","--porcelain","--untracked-files=all"),"Source changed")
        assert_guard()
        report["status"]=("CPU_ONLY_COMPLETE_WITH_DIAGNOSTIC_DIFFERENCES" if
                          report["primitive"]["diagnostic_differences"] else
                          "CPU_ONLY_COMPLETE_READY_FOR_REVIEW")
    except BaseException:
        report["failure"]=traceback.format_exc()
        raise
    finally:
        report["cuda_guard"]=guard_state()
        save(out/"report.json",report)
        print("CPU CROSS-VERSION STATUS:",report["status"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytest-worker",type=Path)
    parser.add_argument("--expected-head")
    for name in ("primitive-archive","focused-archive","driver-archive","output"):
        parser.add_argument("--"+name,type=Path)
    args=parser.parse_args()
    if args.pytest_worker:
        sys.exit(pytest_worker(args.pytest_worker))
    require(all((args.expected_head,args.primitive_archive,args.focused_archive,
                 args.driver_archive,args.output)),"Missing controller arguments")
    controller(args)


if __name__=="__main__":
    main()
