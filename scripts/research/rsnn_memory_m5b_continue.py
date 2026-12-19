"""Continue only the three outstanding M5b profile arms; no scientific rerun."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

from scripts.research import rsnn_memory_m5b_summary as summary

OLD="f04a1d4105da7aa96b94f5c3f0e239c2eb0e1c8d"
TREE="8651ca42165384c06d2c198b0c288de3162750d0"
ARCHIVE="feasibility_20261219T100816Z_KhIjlQ.zip"
ARCHIVE_SHA="a279054e7508778a05fb6f09893e7590291f6ca11e79ef95dbc32ebc503bc586"
MANIFEST_SHA="1d81a83391497709549bbde5a8168562c10f19554ae7be39ebca54b447f24754"
TEST_SHA="418f778772ad6a6ff44dff7b0fa62a6498aaea1fd71743a6c871f54e4fd04233"
PY=Path.home()/".local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
CHANGES={
    ("M","scripts/research/rsnn_memory_m5b_bench.py"),
    ("M","scripts/research/rsnn_memory_m5b_summary.py"),
    ("A","scripts/research/rsnn_memory_m5b_continue.py"),
    ("A","docs/rsnn_memory_m5b_partial_evidence.md"),
}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def git(*args):
    return subprocess.check_output(["git",*args],text=True).rstrip("\n")

def command(out,name,*args):
    with (out/(name+".log")).open("xb") as f:
        subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
    print("PASS",name,flush=True)

def validate_archive(archive,sidecar,out):
    original=out/"original"
    original.mkdir()
    assert archive.name==ARCHIVE
    fields=sidecar.read_text().split(maxsplit=1)
    assert len(fields)==2 and fields[0]==ARCHIVE_SHA
    assert Path(fields[1].strip()).name==ARCHIVE
    assert sha(archive)==ARCHIVE_SHA
    shutil.copyfile(archive,original/ARCHIVE)
    shutil.copyfile(sidecar,original/(ARCHIVE+".sha256"))
    assert sha(original/ARCHIVE)==ARCHIVE_SHA
    with zipfile.ZipFile(original/ARCHIVE) as z:
        names=z.namelist()
        assert len(names)==len(set(names))==64 and z.testzip() is None
        assert all(Path(n).name==n and n not in (".","..") for n in names)
        assert all(not stat.S_ISLNK(v.external_attr>>16) for v in z.infolist())
        manifest=z.read("SHA256SUMS")
        assert hashlib.sha256(manifest).hexdigest()==MANIFEST_SHA
        entries={}
        for line in manifest.decode().splitlines():
            h,n=line.split("  ",1)
            assert n.startswith("./")
            n=n[2:]
            assert n not in entries and Path(n).name==n
            entries[n]=h
        assert set(entries)==set(names)-{"SHA256SUMS"} and len(entries)==63
        for n,h in entries.items():
            raw=z.read(n)
            assert hashlib.sha256(raw).hexdigest()==h,n
            # Keep original failed profile and original order in the immutable
            # nested archive. The combined view uses fresh filenames for new arms.
            if not (n.startswith("profile_") or n in ("execution_order.txt","exit_status.txt")):
                (out/n).write_bytes(raw)
        (original/"SHA256SUMS").write_bytes(manifest)
        assert z.read("exit_status.txt").strip()==b"1"
        assert z.read("execution_order.txt").decode().splitlines()==[
            f"{p} {a} {r}" for p,a,r in summary.ORDER[:10]]
        assert b"KeyError: 'M5b::raw'" in z.read("profile_R.log")
    assert (out/"candidate_identity.txt").read_text().splitlines()[:2]==[OLD,TREE]
    assert git("rev-parse",OLD+"^{tree}")==TREE
    paths=[line.split("\t",1)[1] for line in (out/"research_blobs.txt").read_text().splitlines()]
    assert len(paths)==7 and len(set(paths))==7
    assert git("ls-tree","-r",OLD,"--",*paths)+"\n"==(out/"research_blobs.txt").read_text()
    assert sha(out/"correctness.jsonl")==TEST_SHA
    for p in ("neuron_models","train_snn","snn","rsnn_integrity"):
        name=f"{p}.py"
        assert (out/name).read_bytes()==subprocess.check_output(["git","show",f"{OLD}:utils/{name}"])
        assert (out/name).read_bytes()==Path("utils",name).read_bytes()
    # These are read-only validations of saved records, not re-executions.
    summary.check_tests(out)
    for p,a,r in summary.ORDER[:9]:
        summary.check_arm(out,p,a,r)
    (out/"execution_order.txt").write_text("".join(f"{p} {a} {r}\n" for p,a,r in summary.ORDER[:9]))
    print("PASS original archive, 63 internal identities, 409 saved cases and nine saved arms",flush=True)

def run(archive,sidecar,out):
    assert git("status","--porcelain","--untracked-files=all")==""
    subprocess.run(["git","merge-base","--is-ancestor",OLD,"HEAD"],check=True)
    delta={tuple(x.split("\t")) for x in git("diff","--name-status",OLD,"HEAD").splitlines()}
    assert delta==CHANGES,delta
    (out/"continuation_identity.txt").write_text(git("show","-s","--format=%H%n%T%n%s","HEAD")+"\n")
    (out/"continuation_delta.txt").write_text(git("diff","--name-status",OLD,"HEAD")+"\n")
    (out/"continuation_research_blobs.txt").write_text(
        git("ls-tree","-r","HEAD","--",*sorted(p for _,p in CHANGES))+"\n")
    validate_archive(archive,sidecar,out)
    assert Path(sys.executable)==PY and sys.version_info[:3]==(3,11,15)
    environment=str(PY)+"\n"+subprocess.check_output([str(PY),"-m","pip","freeze"],text=True)
    (out/"continuation_environment.txt").write_text(environment)
    assert environment==(out/"environment.txt").read_text()
    command(out,"continuation_pip_check",str(PY),"-m","pip","check")
    # Same GPU and software identity; no additional profiling or timing warmup.
    import torch
    assert torch.__version__=="2.13.0+cu130" and torch.version.cuda=="13.0"
    assert torch.cuda.is_available()
    runtime=f"{sys.version}\n{torch.__version__} {torch.version.cuda}\n{torch.cuda.get_device_properties(0)}\n"
    (out/"continuation_runtime.txt").write_text(runtime)
    assert runtime==(out/"runtime.log").read_text()
    assert {torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA}<=torch.profiler.supported_activities()
    from scripts.research import rsnn_memory_m5b_core as core
    import textwrap
    ref=out/"neuron_models.py"
    core.static(ref)
    for a in summary.ARMS:
        assert (out/f"native_{a}.py").read_text()==textwrap.dedent(core.native_source(ref,a))
        for p in ("test","memory","lightweight","profile"):
            assert (out/f"isolated_{a}_{p}.py").read_text()==core.local_source(a,p)
    for p in Path("scripts/research").glob("rsnn_memory_m5b_*.py"):
        compile(p.read_bytes(),str(p),"exec")
    for a in summary.ARMS:
        name=f"profile_{a}"
        with (out/"execution_order.txt").open("a") as f:
            f.write(f"profile {a} 0\n")
        command(out,name,str(PY),"-m","scripts.research.rsnn_memory_m5b_bench",
                "--reference",str(ref),"--protocol","profile","--arm",a,"--round","0",
                "--out",str(out/(name+".json")))
        command(out,"check_"+name,str(PY),"-m","scripts.research.rsnn_memory_m5b_summary",
                "--out",str(out),"--protocol","profile","--arm",a,"--round","0")
    command(out,"summary",str(PY),"-m","scripts.research.rsnn_memory_m5b_summary","--out",str(out),"--final")
    # Recheck immutable archive and original evidence retained in the combined view.
    original=out/"original"
    assert sha(archive)==sha(original/ARCHIVE)==ARCHIVE_SHA
    assert sha(original/"SHA256SUMS")==MANIFEST_SHA
    for line in (original/"SHA256SUMS").read_text().splitlines():
        h,n=line.split("  ",1)
        n=n[2:]
        if not (n.startswith("profile_") or n in ("execution_order.txt","exit_status.txt")):
            assert sha(out/n)==h,n
    assert git("status","--porcelain","--untracked-files=all")==""

def package(out,rc):
    (out/"exit_status.txt").write_text(str(rc)+"\n")
    files=sorted(p for p in out.rglob("*") if p.is_file())
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  ./{p.relative_to(out)}\n" for p in files))
    archive=out.with_suffix(".zip")
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p in files+[out/"SHA256SUMS"]:
            z.write(p,p.relative_to(out))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    archive.with_suffix(".zip.sha256").write_text(f"{sha(archive)}  {archive}\n")
    print("Continuation evidence:",archive,flush=True)

def main():
    if sys.flags.optimize:
        raise RuntimeError("Assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--sidecar",required=True,type=Path)
    a=p.parse_args()
    archive,sidecar=a.archive.resolve(strict=True),a.sidecar.resolve(strict=True)
    os.chdir(git("rev-parse","--show-toplevel"))
    os.environ.update(LC_ALL="C",MPLBACKEND="Agg")
    os.environ.pop("PYTHONOPTIMIZE",None)
    os.umask(0o077)
    root=Path.cwd()/"results/rsnn_memory_m5b"
    subprocess.run(["git","check-ignore","-q",str(root/"probe")],check=True)
    root.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="continuation_",dir=root))
    rc=1
    try:
        run(archive,sidecar,out)
        rc=0
    except BaseException:
        import traceback
        (out/"continuation_failure.log").write_text(traceback.format_exc())
        raise
    finally:
        package(out,rc)

if __name__=="__main__":
    main()
