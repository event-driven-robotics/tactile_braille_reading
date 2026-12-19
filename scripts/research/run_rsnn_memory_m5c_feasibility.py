"""Pinned M5c research runner. No execution before separate explicit approval."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from scripts.research.run_rsnn_memory_m2c_feasibility import PY, command, environment, package, git

BASE="119188a15f8e7207940805d23fba62b81cc59877"
TREE="5894d68bd2ec0b548f6a0d5f66bc7ac2d2aee604"
FILES={
    "docs/rsnn_memory_m5c_feasibility.md",
    "scripts/research/rsnn_memory_m5c_core.py",
    "scripts/research/rsnn_memory_m5c_correctness.py",
    "scripts/research/rsnn_memory_m5c_bench.py",
    "scripts/research/rsnn_memory_m5c_summary.py",
    "scripts/research/run_rsnn_memory_m5c_feasibility.py",
}
BLOBS={
    "utils/neuron_models.py":"be5c748572667f05556f48416232e8c7a7354b9c",
    "utils/snn.py":"e1440d40243cff8b8679a67ff3ee573203cebd68",
    "utils/train_snn.py":"77291cea62f5529f720bc767f6ec2428217d67c7",
    "utils/rsnn_integrity.py":"600aed2f03fa5a0aad5cd772268a26ac7b6d837d",
}
ORACLES=("scripts/tests/test_rsnn_streaming_s1.py","scripts/tests/test_corrected_eprop.py")
ARMS=("R","L","G","V")
MODES=("bellec","frenkel")
ORDER=([("memory",m,a,0) for m in MODES for a in ARMS]+
       [("lightweight",m,a,r) for m in MODES for r in (1,2)
        for a in (ARMS if r==1 else tuple(reversed(ARMS)))]+
       [("profile",m,a,0) for m in MODES for a in ARMS])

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
    assert len(before)==409 and len(after)==415
    assert all(after.get(p)==v for p,v in before.items())
    assert set(after)-set(before)==FILES
    (out/"baseline_identity.txt").write_text(git("show","-s","--format=%H%n%T%n%s",BASE)+"\n")
    (out/"candidate_identity.txt").write_text(git("show","-s","--format=%H%n%T%n%s","HEAD")+"\n")
    (out/"delta.txt").write_text(git("diff","--name-status",BASE,"HEAD")+"\n")
    (out/"research_blobs.txt").write_text(git("ls-tree","-r","HEAD","--",*sorted(FILES))+"\n")
    (out/"oracle_blobs.txt").write_text(git("ls-tree","-r",BASE,"--",*ORACLES)+"\n")
    for p,h in list(BLOBS.items())+[(p,git("rev-parse",BASE+":"+p)) for p in ORACLES]:
        raw=subprocess.check_output(["git","show",f"{BASE}:{p}"])
        target=out/Path(p).name
        target.write_bytes(raw)
        assert git("hash-object",str(target))==h
        assert raw==Path(p).read_bytes()
    for p in FILES:
        if p.endswith(".py"):
            compile(Path(p).read_bytes(),p,"exec")
    print("PASS 409 existing files unchanged; exactly six research/documentation additions",flush=True)

def run(out,execute):
    validate_scope(out)
    # Reuse the accepted M2c exact environment/GPU pin, pip check and capability gate.
    environment(out)
    from scripts.research import rsnn_memory_m5c_core as core
    from scripts.research import rsnn_memory_m5c_summary as summary
    assert core.BASE==BASE and core.TREE==TREE and core.ARMS==ARMS and core.MODES==MODES
    assert summary.ORDER==ORDER and len(ORDER)==32
    ref=out/"train_snn.py"
    core.static(ref,out)
    if not execute:
        (out/"disposition.txt").write_text("Static preparation only; zero correctness/performance arms executed.\n")
        return
    command(out,"correctness",str(PY),"-m","scripts.research.rsnn_memory_m5c_correctness",
            "--reference",str(ref),"--out",str(out/"correctness.jsonl"))
    command(out,"check_correctness",str(PY),"-m","scripts.research.rsnn_memory_m5c_summary",
            "--out",str(out),"--tests-only")
    for p,m,a,r in ORDER:
        name=summary.arm_name(p,m,a,r)
        with (out/"execution_order.txt").open("a") as f:
            f.write(f"{p} {m} {a} {r}\n")
        common=("--out",str(out),"--protocol",p,"--mode",m,"--arm",a,"--round",str(r))
        command(out,name,str(PY),"-m","scripts.research.rsnn_memory_m5c_bench",
                "--reference",str(ref),"--out",str(out/(name+".json")),
                "--protocol",p,"--mode",m,"--arm",a,"--round",str(r))
        command(out,"check_"+name,str(PY),"-m","scripts.research.rsnn_memory_m5c_summary",*common)
    command(out,"summary",str(PY),"-m","scripts.research.rsnn_memory_m5c_summary","--out",str(out),"--final")
    assert git("status","--porcelain","--untracked-files=all")==""
    (out/"disposition.txt").write_text("Completed research evidence; no automatic adoption.\n")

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
    root=Path.cwd()/"results/rsnn_memory_m5c"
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
