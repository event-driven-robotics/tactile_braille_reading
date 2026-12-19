"""Gated E2 feasibility controller. Never execute without separate approval."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from scripts.research.run_rsnn_memory_m2c_feasibility import PY,git,environment,command,package
from scripts.research import rsnn_compact_spike_e2_summary as summary
from scripts.research.run_rsnn_compact_spike_feasibility import BLOBS,entries

BASE="cd8f2cdd8f7d04699faa92842ec7f024f7b68abd"
BASE_TREE="a9c999bb532bde31a094e06b26199be689ee4445"
COMPACT="94e877b084d718d20e260ba64fafbb6ea40ff60e"
COMPACT_TREE="ce5311a2148839971838f997eb3c0dc50a4996ad"
PARENT="6fb5d5fbed845f8c0531765463446662f036bcc7"
PARENT_TREE="c4fd2ca214a93872ddf8426134cb7269f15dd9e7"
PREFIX="scripts/research/"
FILES={PREFIX+p for p in ("rsnn_compact_spike_e2_core.py","rsnn_compact_spike_e2_primitive.py",
    "rsnn_compact_spike_e2_adapters.py","rsnn_compact_spike_e2_correctness.py","rsnn_compact_spike_e2_bench.py",
    "rsnn_compact_spike_e2_summary.py","run_rsnn_compact_spike_e2_feasibility.py")}
FILES.add("docs/rsnn_compact_spike_e2_executable_protocol.md")
CONTROL={"rsnn_compact_spike_core.py":"e721292cf1bda662a2f3778ca6526e66ad5a569e",
         "rsnn_compact_spike_correctness.py":"f6d25520be51d4f482ce788b2cf02d3b52ea81a7",
         "rsnn_compact_spike_bench.py":"4d9fd94746854416943bb8d964a1ad812c68be88",
         "rsnn_compact_spike_summary.py":"db2a1ba0255d58c165f7739405b75d64340d8a61",
         "run_rsnn_compact_spike_feasibility.py":"d69897e76e2cc2bb587affb4bf81d0de6dbbe138"}
def scope(out,pin):
    assert git("status","--porcelain","--untracked-files=all")==""
    assert git("rev-parse","HEAD")==pin and len(pin)==40
    assert git("rev-parse",BASE+"^{tree}")==BASE_TREE
    assert git("rev-parse",COMPACT+"^{tree}")==COMPACT_TREE
    assert git("rev-parse",PARENT+"^{tree}")==PARENT_TREE
    assert git("show","-s","--format=%P","HEAD")==PARENT
    base,parent,head=map(entries,(BASE,PARENT,"HEAD"))
    assert len(base)==416 and len(parent)==428 and len(head)==436
    assert all(head.get(p)==v for p,v in parent.items()) and all(head.get(p)==v for p,v in base.items())
    assert set(head)-set(parent)==FILES
    assert git("rev-parse","HEAD:scripts/tests/test_rsnn_memory_m2a.py")=="8be124ba0c4c9e32d00a2f6e7d11b13a6ab66924"
    assert git("rev-parse","290e69e2764e4dc60462ae753cf43026c596924b^{tree}")=="a965619b7c8e4be75f20512b91f37e2182e8fca9"
    for p,h in CONTROL.items():
        assert git("rev-parse",COMPACT+":"+PREFIX+p)==h
        assert git("hash-object",PREFIX+p)==h
        (out/("control_"+p)).write_bytes(Path(PREFIX+p).read_bytes())
    for label,ref in (("baseline",BASE),("compact",COMPACT),("design",PARENT),("candidate",pin)):
        (out/(label+"_identity.txt")).write_text(git("show","-s","--format=%H%n%T%n%s",ref)+"\n")
    (out/"delta.txt").write_text(git("diff","--name-status",PARENT,"HEAD")+"\n")
    (out/"research_blobs.txt").write_text(git("ls-tree","-r","HEAD","--",*sorted(FILES))+"\n")
    for p,h in BLOBS.items():
        raw=subprocess.check_output(["git","show",BASE+":utils/"+p])
        dest=out/p; dest.write_bytes(raw)
        assert git("hash-object",str(dest))==h and raw==Path("utils",p).read_bytes()
    for p in FILES:
        if p.endswith(".py"): compile(Path(p).read_bytes(),p,"exec")
    assert len(summary.ORDER)==len(set(summary.ORDER))==24
    print("PASS unchanged 428 parent paths; eight additive research/doc files",flush=True)

def run(out,a):
    scope(out,a.approved_commit)
    environment(out)
    from scripts.research import rsnn_compact_spike_e2_core as core
    from scripts.research import rsnn_compact_spike_e2_adapters as adapters
    from scripts.research import rsnn_compact_spike_e2_correctness as correctness
    from scripts.research import rsnn_compact_spike_e2_primitive as primitive
    core.static(out/"neuron_models.py",out)
    for label,builder in (("correctness",adapters.correctness),("bench",adapters.bench)):
        ns,src=builder()
        (out/("adapter_"+label+".py")).write_text(src)
    assert primitive.keys()==summary.primitive_keys() and len(primitive.keys())==68
    assert correctness.keys()==summary.correctness_keys() and len(correctness.keys())==216
    if not a.execute_approved:
        (out/"disposition.txt").write_text("Static preparation only; zero primitive, replay or measurement arms.\n")
        return
    prefix="scripts.research.rsnn_compact_spike_e2_"
    # Separate child processes; parent retains no experiment tensors.
    command(out,"primitive",str(PY),"-m",prefix+"primitive","--out",str(out))
    command(out,"check_primitive",str(PY),"-m",prefix+"summary","--out",str(out),"--primitive")
    assert json.loads((out/"primitive_verified.json").read_text())["pass_gate"] is True
    command(out,"correctness",str(PY),"-m",prefix+"correctness","--reference",str(out/"neuron_models.py"),"--out",str(out/"correctness.jsonl"))
    command(out,"check_correctness",str(PY),"-m",prefix+"summary","--out",str(out),"--correctness")
    assert json.loads((out/"correctness_verified.json").read_text())["pass_gate"] is True
    def arm(p,m,k,r):
        key=summary.name(p,m,k,r)
        with (out/"execution_order.txt").open("a") as f: f.write(f"{p} {m} {k} {r}\n")
        args=("--protocol",p,"--mode",m,"--arm",k,"--round",str(r))
        command(out,key,str(PY),"-m",prefix+"bench","--reference",str(out/"neuron_models.py"),"--out",str(out/(key+".json")),*args)
        command(out,"check_"+key,str(PY),"-m",prefix+"summary","--out",str(out),*args)
    for v in summary.ORDER[:6]: arm(*v)
    command(out,"allocation_gate",str(PY),"-m",prefix+"summary","--out",str(out),"--allocation")
    gate=json.loads((out/"allocation_gate.json").read_text())
    if gate["practical_memory_screen_pass"]:
        for v in summary.ORDER[6:]: arm(*v)
    command(out,"summary",str(PY),"-m",prefix+"summary","--out",str(out),"--final")
    assert git("status","--porcelain","--untracked-files=all")==""
    (out/"disposition.txt").write_text(("Completed bounded feasibility; review required." if gate["practical_memory_screen_pass"] else "Stopped after six allocation arms: practical memory screen not met; zero timing/profile arms.")+"\n")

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
    root=Path.cwd()/"results/rsnn_compact_spike_e2"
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
