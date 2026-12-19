"""M5c.2 continuation: exact accepted candidate, fresh-process sharded regression."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from scripts.research import run_rsnn_memory_m5c2_validation as original
from scripts.research import rsnn_memory_m5c2_summary as summary
from scripts.research import rsnn_memory_m5c2_static as static
from scripts.research.run_rsnn_memory_m2c_feasibility import PY, command, environment, package, git

PIN="a7646ddb0695c1a45bf8ac384d44ae9458779f51"
TREE="e5e5b117bf84d43dea1dc411f8232a18835c193f"
G_BLOB="5d4d0a948b54be3052bfbd0925fd76531e1d5c7d"
ARCHIVE="validation_2x43zs6b.zip"
ARCHIVE_SHA="edf2b1183521b28d92a613a956cce451d43328fb70d85d0291d04ef0925b8bfa"
MANIFEST_SHA="4f5cb44d18efefd31ed2c3907cf1ac81cc3e8f0f82121d4fe803fc510a60ae60"
FOCUSED_SHA="d7793ce134c062f4a8dbfad69179eeb5158c2c4379b98802d14f9a885a2a6ddd"
INTERRUPTED_SHA="3aee832ccdcdd2ccac75b8e1d413ac2a2a56ee193da7616437ec2dc2a6fd8c9f"
ADDED={"docs/rsnn_memory_m5c2_continuation.md",
       "scripts/research/rsnn_memory_m5c2_shard_plugin.py",
       "scripts/research/run_rsnn_memory_m5c2_continuation.py"}
PLUGIN="scripts.research.rsnn_memory_m5c2_shard_plugin"
MODULE="scripts.research.run_rsnn_memory_m5c2_continuation"
MAX_CASES=128
PROPERTY="m5c2_nodeid"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def dump(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+"\n")

def load(path):
    return json.loads(path.read_text())

def scope(out):
    assert git("status","--porcelain","--untracked-files=all")==""
    assert git("rev-parse",PIN+"^{tree}")==TREE
    assert git("show","-s","--format=%P","HEAD")==PIN
    def entries(ref):
        return {v.split("\t",1)[1]:v.split("\t",1)[0] for v in git("ls-tree","-r",ref).splitlines()}
    before,after=entries(PIN),entries("HEAD")
    assert len(before)==421 and len(after)==424
    assert all(after.get(p)==v for p,v in before.items())
    assert set(after)-set(before)==ADDED
    assert git("rev-parse","HEAD:utils/train_snn.py")==G_BLOB
    assert git("hash-object","utils/train_snn.py")==G_BLOB
    (out/"original_execution_identity.txt").write_text(git("show","-s","--format=%H%n%T%n%s",PIN)+"\n")
    (out/"continuation_identity.txt").write_text(git("show","-s","--format=%H%n%T%n%s","HEAD")+"\n")
    (out/"continuation_delta.txt").write_text(git("diff","--name-status",PIN,"HEAD")+"\n")
    for p in ADDED:
        if p.endswith(".py"):
            compile(Path(p).read_bytes(),p,"exec")
    print("PASS 421 original paths/blobs/modes unchanged; three additions",flush=True)

def preserve(out,archive):
    assert archive.name==ARCHIVE
    sidecar=archive.with_suffix(".zip.sha256")
    raw=archive.read_bytes()
    assert sha(raw)==ARCHIVE_SHA
    side=sidecar.read_bytes()
    fields=side.decode().strip().split(maxsplit=1)
    assert len(fields)==2 and fields[0]==ARCHIVE_SHA and Path(fields[1]).name==ARCHIVE
    # Retain exact original archive and sidecar, even if a later check fails.
    (out/ARCHIVE).write_bytes(raw)
    (out/(ARCHIVE+".sha256")).write_bytes(side)
    assert (out/ARCHIVE).read_bytes()==raw and (out/(ARCHIVE+".sha256")).read_bytes()==side
    with zipfile.ZipFile(out/ARCHIVE) as z:
        names=z.namelist()
        assert len(names)==len(set(names))==31 and z.testzip() is None
        assert all(Path(n).name==n for n in names)
        manifest=z.read("SHA256SUMS")
        assert sha(manifest)==MANIFEST_SHA
        seen=set()
        for line in manifest.decode().splitlines():
            h,n=line.split("  ./",1)
            assert n not in seen and sha(z.read(n))==h
            seen.add(n)
        assert seen==set(names)-{"SHA256SUMS"} and len(seen)==30
        assert z.read("candidate_identity.txt").decode().splitlines()[:2]==[PIN,TREE]
        assert z.read("baseline_identity.txt").decode().splitlines()[:2]==[original.BASE,original.TREE]
        assert json.loads(z.read("source_blobs.json"))==dict(R=static.BASE_BLOB,G=G_BLOB)
        assert z.read("exit_status.txt").strip()==b"1"
        assert b"SIGKILL: 9" in z.read("failure.log") and b"full_regression.xml" in z.read("failure.log")
        assert "full_regression.xml" not in names and "execution_order.txt" not in names
        assert sha(z.read("focused.xml"))==FOCUSED_SHA
        assert sha(z.read("full_regression.log"))==INTERRUPTED_SHA
        for n in ("focused.xml","focused.log","check_focused.log","full_regression.log","failure.log","SHA256SUMS"):
            target=n if n=="focused.xml" else "original_"+n
            (out/target).write_bytes(z.read(n))
    summary.junit(out/"focused.xml",summary.FOCUSED)
    print("PASS accepted focused report and immutable interrupted archive",flush=True)

def preflight(out):
    # Runs in a fresh child so the controller never retains torch/import memory.
    scope(out)
    environment(out)
    for path,h in original.BLOBS.items():
        dest=original.export(out,original.BASE,path,h,"base_"+Path(path).name)
        if path!=static.PRODUCTION:
            assert dest.read_bytes()==Path(path).read_bytes()
    ref=out/"base_train_snn.py"
    actual=out/"candidate_train_snn.py"
    actual.write_bytes(Path(static.PRODUCTION).read_bytes())
    assert git("hash-object",str(actual))==G_BLOB
    dump(out/"source_blobs.json",dict(R=static.BASE_BLOB,G=G_BLOB))
    for path,edits in static.ADAPTER_EDITS.items():
        old=subprocess.check_output(["git","show",original.BASE+":"+path]).decode("utf-8")
        new=Path(path).read_text()
        assert static.transform(old,edits)==new and static.transform(new,edits,True)==old
    for p in original.ADDITIONS|original.MODIFIED|ADDED:
        if p.endswith(".py"):
            compile(Path(p).read_bytes(),p,"exec")
    static.verify(ref)
    for var,commit,tree,path,h,name in original.HISTORICAL:
        assert git("rev-parse",commit+"^{tree}")==tree
        original.export(out,commit,path,h,name)
    assert git("rev-parse","fdc220c75520903a9e489fbe4778bb3a6b0b1efd^{tree}")=="e7699924b1e61f5e21f768dc8f139de1318ea0b7"
    from scripts.research.rsnn_memory_m4b_static import restore_train, BASE_BLOB as M4B_BASE
    from scripts.research.rsnn_memory_m3b_static import restore, BLOBS as M3B_BLOBS
    m4=restore_train(static.restore_if_candidate(actual.read_text()))
    assert static.blob(m4)==M4B_BASE
    assert static.blob(restore(static.PRODUCTION,m4))==M3B_BLOBS[static.PRODUCTION]
    # Compare all fresh source exports and environment fingerprints with the
    # previously accepted archive, not merely the same file names.
    with zipfile.ZipFile(out/ARCHIVE) as z:
        names=["base_"+Path(p).name for p in original.BLOBS]
        names+=["candidate_train_snn.py",*[v[-1] for v in original.HISTORICAL],"environment.txt","runtime.txt"]
        assert len(names)==18 and len(set(names))==18
        for n in names:
            assert (out/n).read_bytes()==z.read(n),n
    from scripts.research import rsnn_memory_m4b_probe as probe
    for path in (ref,actual):
        for diagnostics,raw_batches in ((True,False),(False,True),(True,True)):
            probe.instrumented_source(path.read_text(),"candidate",diagnostics=diagnostics,raw_batches=raw_batches)
    assert callable(static.reference_namespace(ref)["grads_batch"])
    assert len(summary.ORDER)==20 and len(set(summary.ORDER))==20
    print("PASS unchanged source, environment, historical reconstruction and native observers",flush=True)

def host(out,label,phase):
    fields={}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k,v=line.split(":",1)
        if k in ("MemTotal","MemAvailable","MemFree","SwapTotal","SwapFree","Cached","Shmem"):
            fields[k+"_KiB"]=int(v.split()[0])
    assert {"MemAvailable_KiB","MemTotal_KiB","SwapTotal_KiB","SwapFree_KiB"}<=fields.keys()
    events={}
    path=Path("/sys/fs/cgroup/memory.events")
    if path.exists():
        events=dict((k,int(v)) for k,v in (line.split() for line in path.read_text().splitlines()))
    vmstat=dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    row=dict(label=label,phase=phase,utc=datetime.now(timezone.utc).isoformat(),
             meminfo=fields,cgroup_events=events,global_oom_kill=int(vmstat["oom_kill"]) if "oom_kill" in vmstat else None)
    with (out/"host_memory.jsonl").open("a") as f:
        f.write(json.dumps(row)+"\n")
    print("HOST",label,phase,fields,flush=True)
    return row

def bounded(out,label,*args):
    before=host(out,label,"before")
    try:
        command(out,label,*args)
    finally:
        after=host(out,label,"after")
    for key in ("oom_kill","oom_group_kill"):
        if key in before["cgroup_events"] and key in after["cgroup_events"]:
            assert before["cgroup_events"][key]==after["cgroup_events"][key],(label,key)
    if before["global_oom_kill"] is not None and after["global_oom_kill"] is not None:
        assert before["global_oom_kill"]==after["global_oom_kill"],(label,"new host OOM kill")

def plan(out):
    ids=load(out/"collected.json")
    assert len(ids)==len(set(ids))==summary.FULL==3405
    assert all(isinstance(n,str) and n.startswith("scripts/tests/") and "::" in n for n in ids)
    focus=[n for n in ids if n.startswith("scripts/tests/test_rsnn_memory_m5c2.py::")]
    assert len(focus)==summary.FOCUSED==400
    shards=[ids[i:i+MAX_CASES] for i in range(0,len(ids),MAX_CASES)]
    assert len(shards)==27 and [len(s) for s in shards]==[128]*26+[77]
    assert [n for s in shards for n in s]==ids
    dump(out/"shard_plan.json",dict(inventory_sha256=sha((out/"collected.json").read_bytes()),
                                    max_cases=MAX_CASES,shards=shards))
    for i,ids in enumerate(shards,1):
        dump(out/(f"shard_{i:02d}_expected.json"),ids)
    return shards

def cases(path):
    return ET.parse(path).getroot().findall(".//testcase")

def check_shard(out,i,expected):
    stem=f"shard_{i:02d}"
    assert load(out/(stem+"_expected.json"))==expected
    assert load(out/(stem+"_collected.json"))==expected
    cs=cases(out/(stem+".xml"))
    assert len(cs)==len(expected)
    seen={}
    for c in cs:
        assert not any(c.find(t) is not None for t in ("failure","error","skipped"))
        values=[p.attrib["value"] for p in c.findall("./properties/property") if p.attrib["name"]==PROPERTY]
        assert len(values)==1 and values[0] not in seen
        key=(c.attrib["classname"],c.attrib["name"])
        seen[values[0]]=(key,c)
    assert set(seen)==set(expected)
    reports=[json.loads(line) for line in (out/(stem+"_reports.jsonl")).read_text().splitlines()]
    assert len(reports)==3*len(expected)
    assert [(r["nodeid"],r["when"]) for r in reports]==[(n,k) for n in expected for k in ("setup","call","teardown")]
    assert all(r["outcome"]=="passed" and r["wasxfail"] is None for r in reports)
    assert len({key for key,_ in seen.values()})==len(expected)
    print("PASS",stem,len(expected),"exact test identities and successful phases",flush=True)
    return seen

def verify_union(out):
    # Separate saved-evidence verification, independent of the shard plugin.
    ids=load(out/"collected.json")
    p=load(out/"shard_plan.json")
    assert p["inventory_sha256"]==sha((out/"collected.json").read_bytes())
    assert p["max_cases"]==MAX_CASES and len(ids)==len(set(ids))==summary.FULL
    shards=p["shards"]
    assert [len(s) for s in shards]==[128]*26+[77]
    assert [n for s in shards for n in s]==ids
    assert (out/"regression_order.txt").read_text().splitlines()==[f"shard_{i:02d}" for i in range(1,28)]
    actual={}
    for i,expected in enumerate(shards,1):
        got=check_shard(out,i,expected)
        assert not actual.keys()&got.keys()
        actual.update(got)
    assert set(actual)==set(ids)
    assert len({key for key,_ in actual.values()})==summary.FULL
    focused_keys={(c.attrib["classname"],c.attrib["name"]) for c in cases(out/"focused.xml")}
    shard_focus={actual[n][0] for n in ids if n.startswith("scripts/tests/test_rsnn_memory_m5c2.py::")}
    assert len(focused_keys)==400 and shard_focus==focused_keys
    root=ET.Element("testsuites")
    suite=ET.SubElement(root,"testsuite",name="M5c.2 fresh-process regression aggregate",
                        tests=str(summary.FULL),errors="0",failures="0",skipped="0")
    for n in ids:
        suite.append(actual[n][1])
    ET.ElementTree(root).write(out/"full_regression.xml",encoding="utf-8",xml_declaration=True)
    summary.junit(out/"full_regression.xml",summary.FULL)
    dump(out/"regression_coverage.json",dict(inventory_sha256=p["inventory_sha256"],unique_tests=len(actual),
        shard_sizes=[len(s) for s in shards],focus_identity_match=True,omissions=0,duplicates=0,
        failures=0,errors=0,skips=0,aggregate="derived from 27 fresh-process JUnit reports"))
    print("PASS complete exact collected inventory coverage",flush=True)

def run(out,archive,execute):
    scope(out)
    preserve(out,archive)
    assert Path(sys.executable)==PY and sys.version_info[:3]==(3,11,15)
    assert not os.environ.get("PYTEST_ADDOPTS") and not os.environ.get("PYTEST_PLUGINS")
    bounded(out,"preflight",str(PY),"-m",MODULE,"--internal-preflight",str(out))
    for var,*_,name in original.HISTORICAL:
        os.environ[var]=str(out/name)
    reference=out/"base_train_snn.py"
    os.environ["RSNN_M5C2_BASELINE"]=str(reference)
    if not execute:
        (out/"disposition.txt").write_text("Preparation only; no collection, regression or measurements.\n")
        return
    bounded(out,"collection",str(PY),"-m","pytest","-q","--collect-only","-p",PLUGIN,
            "--m5c2-collected",str(out/"collected.json"),"scripts/tests")
    shards=plan(out)
    for i,expected in enumerate(shards,1):
        stem=f"shard_{i:02d}"
        with (out/"regression_order.txt").open("a") as f:
            f.write(stem+"\n")
        bounded(out,stem,str(PY),"-m","pytest","-q","-x","-p",PLUGIN,
                "-o","junit_family=xunit1","--m5c2-collected",str(out/(stem+"_collected.json")),
                "--m5c2-expected",str(out/(stem+"_expected.json")),
                "--m5c2-reports",str(out/(stem+"_reports.jsonl")),
                "--junitxml="+str(out/(stem+".xml")),*expected)
        check_shard(out,i,expected)
    command(out,"check_full_regression",str(PY),"-m",MODULE,"--internal-verify-union",str(out))
    # Original benchmark, checkers, ordering, workload, and thresholds unchanged.
    for p,m,a,r in summary.ORDER:
        key=summary.name(p,m,a,r)
        with (out/"execution_order.txt").open("a") as f:
            f.write(f"{p} {m} {a} {r}\n")
        argv=("--protocol",p,"--mode",m,"--arm",a,"--round",str(r))
        bounded(out,key,str(PY),"-m","scripts.research.rsnn_memory_m5c2_bench",
                "--reference",str(reference),"--out",str(out/(key+".json")),*argv)
        command(out,"check_"+key,str(PY),"-m","scripts.research.rsnn_memory_m5c2_summary",
                "--out",str(out),*argv)
    command(out,"summary",str(PY),"-m","scripts.research.rsnn_memory_m5c2_summary","--out",str(out),"--final")
    assert git("status","--porcelain","--untracked-files=all")==""
    assert sha((out/ARCHIVE).read_bytes())==ARCHIVE_SHA
    assert sha((out/"focused.xml").read_bytes())==FOCUSED_SHA
    (out/"disposition.txt").write_text("Completed sharded validation; stop for review. No automatic adoption.\n")

def main():
    if sys.flags.optimize:
        raise RuntimeError("Assertions must remain enabled")
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only",action="store_true")
    mode.add_argument("--execute-approved",action="store_true")
    mode.add_argument("--internal-preflight",type=Path,help=argparse.SUPPRESS)
    mode.add_argument("--internal-verify-union",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--original-archive",type=Path)
    a=p.parse_args()
    if a.internal_preflight:
        preflight(a.internal_preflight)
        return
    if a.internal_verify_union:
        verify_union(a.internal_verify_union)
        return
    assert a.original_archive is not None
    archive=a.original_archive.resolve()
    os.chdir(git("rev-parse","--show-toplevel"))
    os.environ.update(LC_ALL="C",MPLBACKEND="Agg")
    os.environ.pop("PYTHONOPTIMIZE",None)
    os.umask(0o077)
    root=Path.cwd()/"results/rsnn_memory_m5c2"
    subprocess.run(["git","check-ignore","-q",str(root/"probe")],check=True)
    root.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="continuation_" if a.execute_approved else "static_continuation_",dir=root))
    rc=1
    try:
        run(out,archive,a.execute_approved)
        rc=0
    except BaseException:
        import traceback
        (out/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        package(out,rc)

if __name__=="__main__":
    main()
