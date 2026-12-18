#!/usr/bin/env python3
"""CI02i: one full regression, exact historical identities, qualified environment only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
MAIN = "8625e93571400c11997c74fce067e4779760f0e3"
MAIN_TREE = "022b0e09e2c47ba34f37f0233175fdbef4c36f52"
PREDECESSOR = "bc3b876dde11da833cc93cd95776ada03bb3742d"
PREDECESSOR_TREE = "79dc8a488db0925a85b17c81dc110c3a88f82cb3"
BRANCH = "research/rsnn-ci02-clamp-contract"
PROBE = "scripts/research/rsnn_ci02_final_regression.py"
DOC = "docs/rsnn_ci02_clamp_contract.md"
Q = Path.home()/".local/share/rsnn-envs/integration-ri-qualified"
E = Q.parent/"ci02h-torch216-nLac4shk"
Q_HASHES = {
    "pyproject.toml": "4a82d5d6157c9f1887676e61a3491f0d9b8034eae3c6298802ce80358f774ffc",
    "poetry.lock": "c218f70f0589378f769c8d401ec74822c843e652c8bef595c4226741e6041328",
    "environment.txt": "a916eb51a49d72e96d79791bb0ea73249e56ed0ecb0daee17cf744097f22b26d",
}
E_SHA = "9b8252a978f9dd17883b54b79f12abb8a0aaea910658b6761286949cac80e047"
RI_SHA = "0b46c7a55b1f0745d4abffd85dbe6eed9a35bf8f27709e47eda4e96e38c21418"
RI_RECORD_SHA = "536804a2066e46a901e5723ad2433e77d8cc9ac63b35fcafb3d86001530df033"
FOCUSED_SHA = "1a3da1de1e582be80cb0759cbe62ebede1a109c3d983b73762af7d850549c752"
CPU_SHA = "dcc0e9d0bec638b3c45e9ae70fcee221047bbabc8828b3917e9c2ef2312c7ed4"
PROTECTED = {
    "utils/neuron_models.py": "eb69f863221ff937ca9bcbb70b5c350ee37df642",
    "scripts/tests/test_rsnn_ci02_clamp.py": "674e897b845fc25cc312c29f2593f8d6d1273f41",
    ".github/workflows/health-check.yml": "d0bdd2e3b289476a58c782a039b5c599a8d1178b",
    ".github/scripts/check_clamp_boundary.py": "8db5083eb3b944b4920e0a613228f5daf8211127",
    "scripts/research/rsnn_ci02_primitive_probe.py": "f40eaaa260e38467b8bd5f53a7ba3c0b0adb51a4",
}
PASS = {"setup":"passed","call":"passed","teardown":"passed"}


def require(condition,message):
    if not condition:
        raise RuntimeError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def member(path,suffix):
    with zipfile.ZipFile(path) as z:
        names=[n for n in z.namelist() if n==suffix or n.endswith("/"+suffix)]
        require(len(names)==1,"Ambiguous or missing evidence member: "+suffix)
        return z.read(names[0])


def checked_archive(path,expected):
    require(sha(path)==expected,"Archive digest differs: "+str(path))
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        require(len(names)==len(set(names)) and z.testzip() is None,
                "Archive identity/CRC failure: "+str(path))


def environments(out,tag):
    require({n:sha(Q/n) for n in Q_HASHES}==Q_HASHES,"Qualified manifest differs")
    require(sha(E/"environment.txt")==E_SHA,"Experimental manifest differs")
    for name,env,expected in (("qualified",Q,Q_HASHES["environment.txt"]),
                              ("experimental",E,E_SHA)):
        # pip freeze does not import torch or probe CUDA in experimental env.
        raw=subprocess.check_output([str(env/".venv/bin/python"),"-m","pip","freeze","--all"])
        (out/(name+"_freeze_"+tag+".txt")).write_bytes(raw)
        require(digest(raw)==expected and raw==(env/"environment.txt").read_bytes(),
                name+" live inventory differs")


def sources(expected_head):
    require(git("branch","--show-current")==BRANCH and
            git("rev-parse","HEAD")==expected_head and
            not git("status","--porcelain","--untracked-files=all"),"Wrong or dirty checkout")
    require(git("rev-parse",MAIN+"^{tree}")==MAIN_TREE and
            git("rev-parse",PREDECESSOR+"^{tree}")==PREDECESSOR_TREE,"Pinned tree differs")
    require(set(git("diff","--name-status","--no-renames",PREDECESSOR,"HEAD").splitlines())==
            {"A\t"+PROBE,"M\t"+DOC},"Unexpected final-gate delta")
    for path,blob in PROTECTED.items():
        require(git("rev-parse","HEAD:"+path)==blob,"Protected blob differs: "+path)
    return dict(head=expected_head,tree=git("rev-parse","HEAD^{tree}"),
                main=MAIN,main_tree=MAIN_TREE,predecessor=PREDECESSOR,
                protected=PROTECTED,probe_sha=sha(Path(__file__)))


def junit_identity(nodeid):
    # Match pytest xunit1 addresses, preserving class-qualified identities
    # and parameter strings (including any :: inside parameters).
    address,sep,parameters=nodeid.partition("[")
    parts=address.split("::")
    require(len(parts)>=2 and parts[0].endswith(".py"),"Invalid pytest nodeid: "+nodeid)
    file=parts[0]
    classname=".".join([file[:-3].replace("/","."),*parts[1:-1]])
    return (file,classname,parts[-1]+sep+parameters)


def junit_case_identity(case):
    return (case.get("file",""),case.get("classname",""),case.get("name",""))


def expected_inventory(args,out):
    for path,expected in ((args.integration_archive,RI_SHA),(args.focused_archive,FOCUSED_SHA),
                          (args.cpu_archive,CPU_SHA)):
        checked_archive(path,expected)
    raw=member(args.integration_archive,"regression/test_identities.json")
    require(digest(raw)==RI_RECORD_SHA,"Historical full regression record differs")
    old=json.loads(raw)
    ids=old["nodeids"]
    require(old["returncode"]==0 and len(ids)==len(set(ids))==2051 and
            set(old["results"])==set(ids) and all(v==PASS for v in old["results"].values()),
            "Historical regression record incomplete")
    candidate=json.loads(member(args.integration_archive,"collection/candidate/test_identities.json"))
    require(candidate["returncode"]==0 and len(candidate["nodeids"])==2051 and
            set(candidate["nodeids"])==set(ids),"Historical collection/execute mismatch")
    groups={"historical":ids}
    for group,count in (("production_primitive",28),("experimental_bypass",24)):
        data=member(args.focused_archive,group+"/nodeids.txt")
        if group=="production_primitive":
            require(digest(data)=="7ff739db16b342eb8811f2f4795655718ff3a479061c2251063ac36ae329073f",
                    "Historical CI02 production IDs differ")
        group_ids=data.decode().splitlines()
        require(len(group_ids)==len(set(group_ids))==count and
                all(i.startswith("scripts/tests/test_rsnn_ci02_clamp.py::") for i in group_ids),
                "CI02 focused identities differ")
        junit=ET.fromstring(member(args.focused_archive,group+"/junit.xml"))
        cases=junit.findall(".//testcase")
        executed=[junit_case_identity(c) for c in cases]
        require(len(cases)==count and sorted(executed)==sorted(map(junit_identity,group_ids)) and
                all(c.find(k) is None for c in cases for k in ("failure","error","skipped")),
                "CI02 historical focused outcomes differ")
        groups[group]=group_ids
    all_ids=[i for group in groups.values() for i in group]
    require(len(all_ids)==len(set(all_ids))==2103,"Overlapping or missing test identities")
    identities={}
    for name,values in (*groups.items(),("expected",all_ids)):
        path=out/(name+"_nodeids.txt")
        path.write_text("\n".join(sorted(values))+"\n")
        identities[name]=dict(count=len(values),sha256=sha(path))
    return identities


def worker(out):
    import torch
    import pytest
    require(platform.python_version()=="3.11.15" and
            str(torch.__version__)=="2.13.0+cu130" and torch.version.cuda=="13.0",
            "Wrong qualified framework")
    require(torch.cuda.is_available(),"CUDA required, no fallback")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    save(out/"worker_environment.json",dict(python=sys.executable,torch=str(torch.__version__),
         cuda_build=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
         gpu_capability=list(torch.cuda.get_device_capability(0)),
         threads=torch.get_num_threads(),tf32=torch.backends.cuda.matmul.allow_tf32,
         matmul_precision=torch.get_float32_matmul_precision()))
    expected=(out/"expected_nodeids.txt").read_text().splitlines()
    require(len(expected)==len(set(expected))==2103,"Invalid expected inventory")
    state=dict(nodeids=[],results={},duplicates=[],collection_passed=False,returncode=1)

    class Records:
        def pytest_collection_finish(self,session):
            actual=sorted(item.nodeid for item in session.items)
            state["nodeids"]=actual
            (out/"collected_nodeids.txt").write_text("\n".join(actual)+"\n")
            state["missing"]=sorted(set(expected)-set(actual))
            state["unexpected"]=sorted(set(actual)-set(expected))
            state["collection_passed"]=(actual==expected and session.testsfailed==0)
            save(out/"test_identities.json",state)
            if not state["collection_passed"]:
                pytest.exit("Exact collection gate failed; no regression execution",returncode=1)
            print("Exact collection gate: 2103/2103; commencing sole full regression",flush=True)

        def pytest_runtest_logreport(self,report):
            phase=state["results"].setdefault(report.nodeid,{})
            if report.when in phase:
                state["duplicates"].append([report.nodeid,report.when])
            phase[report.when]=report.outcome

    try:
        # Single full invocation. The collection hook fails closed before
        # any test execution when inventory differs.
        state["returncode"]=int(pytest.main(
            ["scripts/tests","-q","-p","no:cacheprovider","-o","junit_family=xunit1",
             "--junitxml",str(out/"full.xml")],plugins=[Records()]))
    finally:
        save(out/"test_identities.json",state)
    return state["returncode"]


def controller(args):
    out=args.output.resolve()
    require(not out.is_relative_to(ROOT),"Evidence outside worktree")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="FAILED",expected=2103,full_invocations=0,
                cuda_cross_version="BLOCKED_RUNTIME_INITIALIZATION")
    def write():
        save(out/"report.json",report)
    try:
        require(Path(sys.executable).absolute()==Q/".venv/bin/python" and
                Path(sys.prefix).resolve()==(Q/".venv").resolve() and
                platform.python_version()=="3.11.15","Wrong qualified interpreter")
        for key,val in dict(PYTHONHASHSEED="0",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",
                            MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1").items():
            require(os.environ.get(key)==val,"Unexpected environment variable "+key)
        require(not any(k in os.environ for k in ("CUDA_VISIBLE_DEVICES","PYTHONPATH",
                                                   "PYTHONHOME","PYTEST_ADDOPTS")),
                "Unexpected device/import/test override")
        report["source"]=sources(args.expected_head)
        environments(out,"before")
        with (out/"pip_check.txt").open("x") as log:
            subprocess.run([sys.executable,"-m","pip","check"],stdout=log,
                           stderr=subprocess.STDOUT,check=True)
        with (out/"native_control.log").open("x") as log:
            subprocess.run([sys.executable,".github/scripts/check_clamp_boundary.py",
                            "--version","2.13.0","--require-accepted"],cwd=ROOT,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        report["inventory"]=expected_inventory(args,out)
        report["historical_archives"]=dict(integration=RI_SHA,focused=FOCUSED_SHA,cpu=CPU_SHA)
        write()
        report["full_invocations"]=1
        write()
        proc=subprocess.run([sys.executable,"-u",str(Path(__file__).resolve()),
                             "--worker",str(out)],cwd=ROOT)
        state=json.loads((out/"test_identities.json").read_text())
        expected=(out/"expected_nodeids.txt").read_text().splitlines()
        require(state["collection_passed"] and state["nodeids"]==expected,
                "Exact collection gate failed")
        require(proc.returncode==state["returncode"]==0,"Full regression exit failed")
        require(not state["duplicates"] and set(state["results"])==set(expected) and
                all(v==PASS for v in state["results"].values()),"Non-passing/missing/duplicate test phase")
        junit=ET.parse(out/"full.xml").getroot()
        suites=[junit] if junit.tag=="testsuite" else junit.findall("testsuite")
        counts={k:sum(int(s.get(k,0)) for s in suites)
                for k in ("tests","failures","errors","skipped")}
        cases=junit.findall(".//testcase")
        executed=sorted(map(junit_case_identity,cases))
        expected_junit=sorted(map(junit_identity,expected))
        require(len(set(expected_junit))==2103,"Ambiguous expected JUnit identities")
        require(counts==dict(tests=2103,failures=0,errors=0,skipped=0) and
                executed==expected_junit and all(c.find(k) is None for c in cases
                                          for k in ("failure","error","skipped")),
                "JUnit outcomes or identities differ")
        report["regression"]=dict(counts=counts,exact_nodeids=True,all_phases_passed=True,
                                    junit_sha256=sha(out/"full.xml"),
                                    identity_record_sha256=sha(out/"test_identities.json"))
        environments(out,"after")
        require(sources(args.expected_head)==report["source"],"Source changed")
        report["status"]="COMPLETE_READY_FOR_REVIEW"
    except BaseException:
        report["failure"]=traceback.format_exc()
        raise
    finally:
        write()
        print("FINAL REGRESSION STATUS:",report["status"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",type=Path)
    parser.add_argument("--expected-head")
    for name in ("integration-archive","focused-archive","cpu-archive","output"):
        parser.add_argument("--"+name,type=Path)
    args=parser.parse_args()
    if args.worker:
        sys.exit(worker(args.worker))
    require(all((args.expected_head,args.integration_archive,args.focused_archive,
                 args.cpu_archive,args.output)),"Missing controller arguments")
    controller(args)


if __name__=="__main__":
    main()
