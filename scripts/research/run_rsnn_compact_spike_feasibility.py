"""Explicitly gated compact staging feasibility; no production changes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from scripts.research.run_rsnn_memory_m2c_feasibility import PY,git,environment,command,package
from scripts.research import rsnn_compact_spike_summary as summary

BASE="cd8f2cdd8f7d04699faa92842ec7f024f7b68abd"
BASE_TREE="a9c999bb532bde31a094e06b26199be689ee4445"
PARENT="b244a1bf82dde0a1c4fa5f7c11e886c4c53f8451"
PARENT_TREE="5783ff05d346aedec54b750dc6747afb4edabe80"
PREFIX="scripts/research/"
FILES={PREFIX+p for p in ("rsnn_compact_spike_core.py","rsnn_compact_spike_correctness.py","rsnn_compact_spike_bench.py","rsnn_compact_spike_summary.py","run_rsnn_compact_spike_feasibility.py")}
FILES.add("docs/rsnn_compact_spike_executable_protocol.md")
BLOBS={"neuron_models.py":"be5c748572667f05556f48416232e8c7a7354b9c",
       "snn.py":"e1440d40243cff8b8679a67ff3ee573203cebd68",
       "train_snn.py":"77291cea62f5529f720bc767f6ec2428217d67c7",
       "rsnn_integrity.py":"600aed2f03fa5a0aad5cd772268a26ac7b6d837d"}
def entries(ref):
    return {v.split("\t",1)[1]:v.split("\t",1)[0] for v in git("ls-tree","-r",ref).splitlines()}
def scope(out,pin):
    assert git("status","--porcelain","--untracked-files=all")==""
    assert git("rev-parse","HEAD")==pin and len(pin)==40
    assert git("rev-parse",BASE+"^{tree}")==BASE_TREE
    assert git("rev-parse",PARENT+"^{tree}")==PARENT_TREE
    assert git("show","-s","--format=%P","HEAD")==PARENT
    base,parent,head=map(entries,(BASE,PARENT,"HEAD"))
    assert len(base)==416 and len(parent)==419 and len(head)==425
    assert all(head.get(p)==v for p,v in parent.items()) and all(head.get(p)==v for p,v in base.items())
    assert set(head)-set(parent)==FILES
    assert git("rev-parse","HEAD:scripts/tests/test_rsnn_memory_m2a.py")=="8be124ba0c4c9e32d00a2f6e7d11b13a6ab66924"
    assert git("rev-parse","290e69e2764e4dc60462ae753cf43026c596924b^{tree}")=="a965619b7c8e4be75f20512b91f37e2182e8fca9"
    for label,ref in (("baseline",BASE),("design",PARENT),("candidate",pin)):
        (out/(label+"_identity.txt")).write_text(git("show","-s","--format=%H%n%T%n%s",ref)+"\n")
    (out/"delta.txt").write_text(git("diff","--name-status",PARENT,"HEAD")+"\n")
    (out/"research_blobs.txt").write_text(git("ls-tree","-r","HEAD","--",*sorted(FILES))+"\n")
    for p,h in BLOBS.items():
        raw=subprocess.check_output(["git","show",BASE+":utils/"+p])
        dest=out/p; dest.write_bytes(raw)
        assert git("hash-object",str(dest))==h and raw==Path("utils",p).read_bytes()
    for p in FILES:
        if p.endswith(".py"): compile(Path(p).read_bytes(),p,"exec")
    assert len(summary.ORDER)==len(set(summary.ORDER))==16
    print("PASS unchanged 419 parent paths; six additive research/doc files",flush=True)
def run(out,a):
    scope(out,a.approved_commit)
    environment(out)
    from scripts.research import rsnn_compact_spike_core as core
    from scripts.research import rsnn_compact_spike_correctness as correctness
    core.static(out/"neuron_models.py",out)
    assert correctness.inventory()==summary.keys() and len(summary.keys())==210
    if not a.execute_approved:
        (out/"disposition.txt").write_text("Static preparation only; zero correctness or measurement arms.\n")
        return
    command(out,"correctness",str(PY),"-m","scripts.research.rsnn_compact_spike_correctness","--reference",str(out/"neuron_models.py"),"--out",str(out/"correctness.jsonl"))
    command(out,"check_correctness",str(PY),"-m","scripts.research.rsnn_compact_spike_summary","--out",str(out),"--correctness")
    def arm(p,m,k,r):
        key=summary.name(p,m,k,r)
        with (out/"execution_order.txt").open("a") as f: f.write(f"{p} {m} {k} {r}\n")
        args=("--protocol",p,"--mode",m,"--arm",k,"--round",str(r))
        command(out,key,str(PY),"-m","scripts.research.rsnn_compact_spike_bench","--reference",str(out/"neuron_models.py"),"--out",str(out/(key+".json")),*args)
        command(out,"check_"+key,str(PY),"-m","scripts.research.rsnn_compact_spike_summary","--out",str(out),*args)
    for v in summary.ORDER[:4]: arm(*v)
    command(out,"allocation_gate",str(PY),"-m","scripts.research.rsnn_compact_spike_summary","--out",str(out),"--allocation")
    gate=json.loads((out/"allocation_gate.json").read_text())
    if gate["practical_memory_screen_pass"]:
        for v in summary.ORDER[4:]: arm(*v)
    command(out,"summary",str(PY),"-m","scripts.research.rsnn_compact_spike_summary","--out",str(out),"--final")
    assert git("status","--porcelain","--untracked-files=all")==""
    (out/"disposition.txt").write_text(("Completed bounded feasibility; review required." if gate["practical_memory_screen_pass"] else "Stopped after four allocation arms: practical memory screen not met; no timing/profile arms.")+"\n")
def main():
    if sys.flags.optimize: raise RuntimeError("Assertions must remain enabled")
    p=argparse.ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only",action="store_true")
    mode.add_argument("--execute-approved",action="store_true")
    p.add_argument("--approved-commit",required=True)
    a=p.parse_args()
    os.chdir(git("rev-parse","--show-toplevel"))
    os.environ.update(LC_ALL="C",MPLBACKEND="Agg")
    os.environ.pop("PYTHONOPTIMIZE",None)
    os.umask(0o077)
    root=Path.cwd()/"results/rsnn_compact_spike"
    subprocess.run(["git","check-ignore","-q",str(root/"probe")],check=True)
    root.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="feasibility_" if a.execute_approved else "static_",dir=root))
    rc=1
    try:
        run(out,a); rc=0
    except BaseException:
        import traceback
        (out/"failure.log").write_text(traceback.format_exc()); raise
    finally:
        package(out,rc)
if __name__=="__main__": main()
