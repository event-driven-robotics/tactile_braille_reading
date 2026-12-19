"""Fail-fast qualified-workstation M2c runner. Explicit execution authorization required."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

BASE="fa8f37fa2c6276ba4232b2eda0a1423b5ccd41f7"
TREE="5ccb6f3bab8cd68ef4126df7d56f6d7b9a9f240d"
FILES={
    "docs/rsnn_memory_m2c_feasibility.md",
    "scripts/research/rsnn_memory_m2c_core.py",
    "scripts/research/rsnn_memory_m2c_correctness.py",
    "scripts/research/rsnn_memory_m2c_bench.py",
    "scripts/research/rsnn_memory_m2c_summary.py",
    "scripts/research/run_rsnn_memory_m2c_feasibility.py",
}
BLOBS={
    "neuron_models.py":"be5c748572667f05556f48416232e8c7a7354b9c",
    "snn.py":"e1440d40243cff8b8679a67ff3ee573203cebd68",
    "train_snn.py":"77291cea62f5529f720bc767f6ec2428217d67c7",
    "rsnn_integrity.py":"600aed2f03fa5a0aad5cd772268a26ac7b6d837d",
}
PY=Path.home()/".local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
ORDER=([("memory",a,0) for a in ("R","F","C")]+
       [("lightweight",a,1) for a in ("R","F","C")]+
       [("lightweight",a,2) for a in ("C","F","R")]+
       [("profile",a,0) for a in ("R","F","C")])

def git(*a):
    return subprocess.check_output(["git",*a],text=True).rstrip("\n")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def command(out,name,*a):
    print("START",name,flush=True)
    with (out/(name+".log")).open("xb") as f:
        subprocess.run(a,stdout=f,stderr=subprocess.STDOUT,check=True)
    print("PASS",name,flush=True)

def validate_scope(out):
    assert git("status","--porcelain","--untracked-files=all")==""
    assert git("rev-parse",BASE+"^{tree}")==TREE
    subprocess.run(["git","merge-base","--is-ancestor",BASE,"HEAD"],check=True)
    delta={tuple(x.split("\t")) for x in git("diff","--name-status",BASE,"HEAD").splitlines()}
    assert delta=={("A",p) for p in FILES},delta
    def entries(ref):
        return {v.split("\t",1)[1]:v.split("\t",1)[0]
                for v in git("ls-tree","-r",ref).splitlines()}
    before,after=entries(BASE),entries("HEAD")
    assert len(before)==403 and len(after)==409
    assert all(after.get(p)==v for p,v in before.items())
    assert set(after)-set(before)==FILES
    (out/"baseline_identity.txt").write_text(git("show","-s","--format=%H%n%T%n%s",BASE)+"\n")
    (out/"candidate_identity.txt").write_text(git("show","-s","--format=%H%n%T%n%s","HEAD")+"\n")
    (out/"delta.txt").write_text(git("diff","--name-status",BASE,"HEAD")+"\n")
    (out/"research_blobs.txt").write_text(git("ls-tree","-r","HEAD","--",*sorted(FILES))+"\n")
    for p,h in BLOBS.items():
        raw=subprocess.check_output(["git","show",f"{BASE}:utils/{p}"])
        (out/p).write_bytes(raw)
        assert git("hash-object",str(out/p))==h
        assert raw==Path("utils",p).read_bytes()
    for p in FILES:
        if p.endswith(".py"):
            compile(Path(p).read_bytes(),p,"exec")
    print("PASS 403 existing files unchanged; exactly six research/documentation additions")

def environment(out):
    assert Path(sys.executable)==PY and sys.version_info[:3]==(3,11,15)
    (out/"environment.txt").write_text(str(PY)+"\n"+subprocess.check_output([str(PY),"-m","pip","freeze"],text=True))
    assert sha(out/"environment.txt")=="ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067", "Qualified M5b environment changed"
    command(out,"pip_check",str(PY),"-m","pip","check")
    import torch
    assert torch.__version__=="2.13.0+cu130" and torch.version.cuda=="13.0"
    assert torch.cuda.is_available()
    p=torch.cuda.get_device_properties(0)
    assert "RTX 3070" in p.name
    assert {torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA}<=torch.profiler.supported_activities()
    (out/"runtime.txt").write_text(f"{sys.version}\n{torch.__version__} {torch.version.cuda}\n{p}\n")
    assert sha(out/"runtime.txt")=="178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42", "Qualified M5b runtime/GPU identity changed"

def run(out,execute):
    validate_scope(out)
    environment(out)
    from scripts.research import rsnn_memory_m2c_core as core
    from scripts.research import rsnn_memory_m2c_summary as summary
    assert summary.ORDER==ORDER
    ref=out/"neuron_models.py"
    core.static(ref,out)
    if not execute:
        (out/"disposition.txt").write_text("Static preparation only; zero correctness/performance arms executed.\n")
        return
    command(out,"correctness",str(PY),"-m","scripts.research.rsnn_memory_m2c_correctness",
            "--reference",str(ref),"--out",str(out/"correctness.jsonl"))
    command(out,"check_correctness",str(PY),"-m","scripts.research.rsnn_memory_m2c_summary",
            "--out",str(out),"--tests-only")
    for p,a,r in ORDER:
        name=summary.arm_name(p,a,r)
        with (out/"execution_order.txt").open("a") as f:
            f.write(f"{p} {a} {r}\n")
        command(out,name,str(PY),"-m","scripts.research.rsnn_memory_m2c_bench",
                "--reference",str(ref),"--protocol",p,"--arm",a,"--round",str(r),
                "--out",str(out/(name+".json")))
        command(out,"check_"+name,str(PY),"-m","scripts.research.rsnn_memory_m2c_summary",
                "--out",str(out),"--protocol",p,"--arm",a,"--round",str(r))
    command(out,"summary",str(PY),"-m","scripts.research.rsnn_memory_m2c_summary",
            "--out",str(out),"--final")
    assert git("status","--porcelain","--untracked-files=all")==""
    (out/"disposition.txt").write_text("Completed research evidence; no automatic adoption.\n")

def package(out,rc):
    (out/"exit_status.txt").write_text(str(rc)+"\n")
    files=sorted(p for p in out.iterdir() if p.is_file())
    manifest=out/"SHA256SUMS"
    manifest.write_text("".join(f"{sha(p)}  ./{p.name}\n" for p in files))
    archive=out.with_suffix(".zip")
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p in files+[manifest]:
            z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    archive.with_suffix(".zip.sha256").write_text(f"{sha(archive)}  {archive}\n")
    print("Evidence archive:",archive,flush=True)

def main():
    if sys.flags.optimize:
        raise RuntimeError("Assertions must remain enabled")
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only",action="store_true")
    mode.add_argument("--execute-approved",action="store_true",
                      help="Only after separate executable protocol approval")
    a=p.parse_args()
    os.chdir(git("rev-parse","--show-toplevel"))
    os.environ.update(LC_ALL="C",MPLBACKEND="Agg")
    os.environ.pop("PYTHONOPTIMIZE",None)
    os.umask(0o077)
    root=Path.cwd()/"results/rsnn_memory_m2c"
    subprocess.run(["git","check-ignore","-q",str(root/"probe")],check=True)
    root.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="feasibility_" if a.execute_approved else "static_",dir=root))
    rc=1
    try:
        run(out,a.execute_approved)
        rc=0
    except BaseException:
        import traceback
        (out/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        package(out,rc)

if __name__=="__main__":
    main()
