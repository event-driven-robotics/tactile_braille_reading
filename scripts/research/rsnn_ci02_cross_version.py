#!/usr/bin/env python3
"""CI02h: targeted cross-version science gate, not environment qualification."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
from unittest.mock import patch
import zipfile

import torch

import rsnn_ci02_primitive_probe as primitive
import rsnn_ci02_focused_validation as focused

ROOT = primitive.ROOT
sys.path.insert(0, str(ROOT))
BASE = "1a6708f2ae884b0889585fb9690f9cef7b9e1482"
TREE = "d5c810f7b5424ebf76ca6d9d910bad85b881f6ee"
PROBE = "scripts/research/rsnn_ci02_cross_version.py"
PRIMITIVE_SHA = "1b7ac7bfdbc214883eb3727b9ab74f374ee9a54e23c3e83c35e98781ed80959f"
PRIMITIVE_REPORT_SHA = "661990df93b52cb1bcd4b5cd0b4c5a54b8dd6ef12fef9dc6f258c9fd1913ff8e"
FOCUSED_SHA = "1a3da1de1e582be80cb0759cbe62ebede1a109c3d983b73762af7d850549c752"
ORACLE_IDS_SHA = "a4276bd18d5b48e98dd7284fed3f4fe69ff7c98344efc75eba84db3482f5d8f7"
BYPASS_RESOURCE_SHA = "52e56c81aac04a303a883f50bcc3e8d73403872b2ad1b598963705063023004e"
PROTECTED = dict(focused.PROTECTED, **{
    ".github/workflows/health-check.yml": "d0bdd2e3b289476a58c782a039b5c599a8d1178b",
    ".github/scripts/check_clamp_boundary.py": "8db5083eb3b944b4920e0a613228f5daf8211127",
})
require, git, sha = focused.require, focused.git, focused.sha
Q = Path.home()/".local/share/rsnn-envs/integration-ri-qualified"
DEVICES = ("cpu", "cuda:0")
KEYS = ("device", "dtype", "bound", "kind", "layout", "mode")


def freeze(python):
    return subprocess.check_output([str(python), "-m", "pip", "freeze", "--all"])


def pins(raw):
    result = {}
    for line in raw.decode().splitlines():
        name, sep, version = line.partition("==")
        require(bool(sep and name and version), "Non-version package entry: "+line)
        key = name.lower().replace("_", "-")
        require(key not in result, "Duplicate package: "+key)
        result[key] = version
    return result


def stack(name):
    return name in ("torch", "triton") or name.startswith(("cuda-", "nvidia-"))


def qualified_state():
    hashes = {n:sha(Q/n) for n in primitive.ENV_HASHES}
    require(hashes==primitive.ENV_HASHES,"Qualified manifest differs")
    raw = freeze(Q/".venv/bin/python")
    require(raw==(Q/"environment.txt").read_bytes(),"Qualified live freeze differs")
    return raw


def member(archive, suffix):
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None,"Archive CRC failed: "+str(archive))
        names=[n for n in z.namelist() if n.endswith(suffix)]
        require(len(names)==1,"Ambiguous archive member: "+suffix)
        return z.read(names[0])


def preflight(args,out):
    require(git("branch","--show-current")==focused.BRANCH,"Wrong branch")
    require(git("rev-parse","HEAD")==args.expected_head and
            not git("status","--porcelain","--untracked-files=all"),"Wrong or dirty checkout")
    require(git("rev-parse",BASE+"^{tree}")==TREE,"Predecessor tree differs")
    require(set(git("diff","--name-status","--no-renames",BASE,"HEAD").splitlines())==
            {"A\t"+PROBE,"M\tdocs/rsnn_ci02_clamp_contract.md"},"Unexpected delta")
    for path,blob in PROTECTED.items():
        require(git("rev-parse","HEAD:"+path)==blob,"Protected blob differs: "+path)
    for path,digest in ((args.primitive_archive,PRIMITIVE_SHA),
                        (args.focused_archive,FOCUSED_SHA),
                        (args.bypass_resource_archive,BYPASS_RESOURCE_SHA)):
        require(sha(path)==digest,"Evidence digest differs: "+str(path))
    envdir=args.env_dir.resolve()
    require(envdir.parent==(Q.parent).resolve() and envdir.name.startswith("ci02h-torch216-"),
            "Unexpected separate environment location")
    require(Path(sys.prefix).resolve()==(envdir/".venv").resolve() and
            Path(sys.executable).absolute()==envdir/".venv/bin/python" and
            sys.prefix!=sys.base_prefix,"Wrong isolated interpreter")
    require("include-system-site-packages = false" in (envdir/".venv/pyvenv.cfg").read_text().lower(),
            "System site packages must be disabled")
    require(platform.python_version()=="3.11.15","Python version changed")
    require(str(torch.__version__)=="2.16.0+cu132" and torch.version.cuda=="13.2",
            "Wrong PyTorch/CUDA build")
    require(torch.cuda.is_available(),"CUDA required; no fallback")
    require("PYTHONPATH" not in os.environ and "CUDA_VISIBLE_DEVICES" not in os.environ,
            "Unexpected import/device override")
    for name,val in dict(PYTHONHASHSEED="0",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                         MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1").items():
        require(os.environ.get(name)==val,"Unexpected environment variable "+name)
    old=qualified_state()
    new=freeze(sys.executable)
    (out/"qualified_freeze_before.txt").write_bytes(old)
    (out/"experimental_freeze_before.txt").write_bytes(new)
    oldpins,newpins=pins(old),pins(new)
    changed={k:{"qualified":oldpins.get(k),"experimental":newpins.get(k)}
             for k in sorted(oldpins.keys()|newpins.keys()) if oldpins.get(k)!=newpins.get(k)}
    (out/"package_delta.json").write_text(json.dumps(changed,indent=2)+"\n")
    require(all(newpins.get(k)==v for k,v in oldpins.items() if not stack(k)),
            "Existing non-stack package version changed")
    require(focused.command([sys.executable,"-m","pip","check"],out/"pip_check.txt")==0,
            "Experimental pip check failed")
    # Keep historical CI01 check unmodified; no --require-accepted here.
    rc=focused.command([sys.executable,".github/scripts/check_clamp_boundary.py",
                        "--version","2.16.0"],out/"native_cpu_control.log")
    require(rc==0,"Native CPU diagnostic failed")
    return dict(head=args.expected_head,tree=git("rev-parse","HEAD^{tree}"),
                source_blobs=PROTECTED,python=sys.executable,python_version=platform.python_version(),
                torch=str(torch.__version__),cuda_build=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0),gpu_capability=list(torch.cuda.get_device_capability(0)),
                torch_config=torch.__config__.show(),probe_sha=sha(Path(__file__)),
                package_delta=changed,qualified_freeze_sha=hashlib.sha256(old).hexdigest(),
                experimental_freeze_sha=hashlib.sha256(new).hexdigest())


def controls():
    from utils.neuron_models import _MembraneClampMin
    rows=[]
    for device in DEVICES:
        for dtype in (torch.float32,torch.float64):
            row=dict(device=device,dtype=str(dtype))
            for name,op in (("native",torch.clamp_min),("explicit",_MembraneClampMin.apply)):
                x=torch.tensor([-.75,-.5,-.25],device=device,dtype=dtype,requires_grad=True)
                y=op(x,-.5)
                y.sum().backward()
                row[name]=dict(forward=y.tolist(),gradient=x.grad.tolist())
            rows.append(row)
    return rows


def numeric_equal(a,b):
    if any(a[k]!=b[k] for k in ("shape","dtype","device")):
        return False
    return len(a["values"])==len(b["values"]) and all(
        float(x)==float(y) or (math.isnan(float(x)) and math.isnan(float(y)))
        for x,y in zip(a["values"],b["values"]))


def matrix(args,out):
    from utils.neuron_models import _MembraneClampMin
    raw=member(args.primitive_archive,"/primitive/report.json")
    require(hashlib.sha256(raw).hexdigest()==PRIMITIVE_REPORT_SHA,"Historical primitive report differs")
    old=json.loads(raw)
    require(old["status"]=="COMPLETE_READY_FOR_REVIEW","Historical probe incomplete")
    ref={tuple(row[k] for k in KEYS):row for row in old["cases"]}
    require(len(ref)==len(old["cases"])==432,"Historical case identity differs")
    rows,failures,diagnostic_differences=[],[],[]
    seen=set()
    with patch.object(primitive,"OPS",{"native":primitive.native,
                                        "explicit":_MembraneClampMin.apply}):
        for device in DEVICES:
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-head",required=True)
    for name in ("env-dir","primitive-archive","focused-archive","bypass-resource-archive","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    require(not out.is_relative_to(ROOT),"Evidence outside worktree")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="FAILED",groups={})
    try:
        report["provenance"]=preflight(args,out)
        torch.set_num_threads(2)
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32=False
        report["controls"]=controls()
        (out/"controls.json").write_text(json.dumps(report["controls"],indent=2)+"\n")
        report["primitive"]=matrix(args,out)
        require(all(r["native"]==dict(forward=[-.5,-.5,-.25],gradient=[0.,0.,1.]) and
                    r["explicit"]==dict(forward=[-.5,-.5,-.25],gradient=[0.,1.,1.])
                    for r in report["controls"]),"Boundary control differs; review")
        require(not report["primitive"]["failures"],"Primitive scientific gate failed")
        old_ids=member(args.focused_archive,"/existing_oracles/nodeids.txt")
        require(hashlib.sha256(old_ids).hexdigest()==ORACLE_IDS_SHA,"Historical nodeids differ")
        groups={
            "independent_boundary":(4,["scripts/tests/test_rsnn_ci02_clamp.py::test_independent_inclusive_backward"]),
            "existing_oracles":focused.GROUPS["existing_oracles"],
        }
        env=dict(os.environ,PYTHONHASHSEED="0",MPLBACKEND="Agg",OMP_NUM_THREADS="2",
                 MKL_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH",None)
        env.pop("PYTEST_ADDOPTS",None)
        with patch.object(focused,"GROUPS",groups):
            for name in groups:
                print("Cross-version group:",name,flush=True)
                result=focused.run_group(name,out,env)
                report["groups"][name]=result
                require(result["passed"],"Oracle group failed: "+name)
                if name=="existing_oracles":
                    require((out/name/"nodeids.txt").read_bytes()==old_ids,
                            "Historical oracle identities differ")
        after=qualified_state()
        (out/"qualified_freeze_after.txt").write_bytes(after)
        new=freeze(sys.executable)
        (out/"experimental_freeze_after.txt").write_bytes(new)
        require(after==(out/"qualified_freeze_before.txt").read_bytes() and
                new==(out/"experimental_freeze_before.txt").read_bytes(),"Environment changed")
        require(git("rev-parse","HEAD")==args.expected_head and
                not git("status","--porcelain","--untracked-files=all"),"Source changed")
        report["status"]=("COMPLETE_WITH_DIAGNOSTIC_DIFFERENCES" if
                          report["primitive"]["diagnostic_differences"] else
                          "COMPLETE_READY_FOR_REVIEW")
    except BaseException:
        report["failure"]=traceback.format_exc()
        raise
    finally:
        (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print("CROSS-VERSION STATUS:",report["status"],flush=True)


if __name__=="__main__":
    main()
