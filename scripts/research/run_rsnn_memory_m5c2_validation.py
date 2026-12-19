"""Pinned M5c.2 candidate validation runner. Explicit execution approval required."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from scripts.research.run_rsnn_memory_m2c_feasibility import PY, command, environment, package, git
from scripts.research import rsnn_memory_m5c2_static as static
from scripts.research import rsnn_memory_m5c2_summary as summary

BASE=static.BASE
TREE=static.TREE
ADDITIONS={
    "docs/rsnn_memory_m5c2_validation.md",
    "scripts/research/rsnn_memory_m5c2_static.py",
    "scripts/research/rsnn_memory_m5c2_bench.py",
    "scripts/research/rsnn_memory_m5c2_summary.py",
    "scripts/research/run_rsnn_memory_m5c2_validation.py",
    "scripts/tests/test_rsnn_memory_m5c2.py",
}
MODIFIED={static.PRODUCTION,*static.ADAPTER_EDITS}
BLOBS={
    "utils/neuron_models.py":"be5c748572667f05556f48416232e8c7a7354b9c",
    "utils/snn.py":"e1440d40243cff8b8679a67ff3ee573203cebd68",
    "utils/rsnn_integrity.py":"600aed2f03fa5a0aad5cd772268a26ac7b6d837d",
    "utils/train_snn.py":static.BASE_BLOB,
}
# All accepted historical source references from the qualified M4b runner.
HISTORICAL=(
    ("RSNN_S1_BASELINE","8399ade0d3d003c6725fddbf8401756081274f1d","20e2c9d2831f580f8df43f53b3bbaa5e3a94ecf9","utils/train_snn.py","c7ce2319108529041aff9affa52ce57083c924f0","baseline_train_snn.py"),
    ("RSNN_S2_BASELINE_NEURON","3d744700818b87180de984a0be6a34cc0b9c9c57","fb22e17ae9cb3a870499fb766a99c8dac47758d1","utils/neuron_models.py","eb69f863221ff937ca9bcbb70b5c350ee37df642","baseline_neuron_models.py"),
    ("RSNN_S2_BASELINE_SNN","3d744700818b87180de984a0be6a34cc0b9c9c57","fb22e17ae9cb3a870499fb766a99c8dac47758d1","utils/snn.py","8743141870e4cc4dcf7d7314f04dab7455161ab1","baseline_snn.py"),
    ("RSNN_M1_BASELINE","4b4b7f822baebb7f4de40c3204d72927a40bb72e","aa66488aa907ed12a09a8b654f034ebc1195f23a","utils/train_snn.py","c3f126333a94f0992c3bd8934a02c485f3784ae0","baseline_m1_train_snn.py"),
    ("RSNN_M2A_BASELINE_NEURON","99ee952b299eef1e6d49642a4a6b1a32a3661ee8","88f9faf3aa506305b75c457f52c8ca5b3228643d","utils/neuron_models.py","a390ba10ea0a60e4c9fdcf77c729c76165598033","baseline_m2a_neuron_models.py"),
    ("RSNN_M2A_BASELINE_SNN","99ee952b299eef1e6d49642a4a6b1a32a3661ee8","88f9faf3aa506305b75c457f52c8ca5b3228643d","utils/snn.py","380f4d1b212a80457226cbcefe226643bae92ee3","baseline_m2a_snn.py"),
    ("RSNN_M1B_BASELINE_SNN","89a6016a1388763a5d0e529775fc9e83cbf36ce6","1b211284346f9d65f30290719d660c30ce3fa0ba","utils/snn.py","1e299a066cd811f267b681fddfd257783e53ed8a","baseline_m1b_snn.py"),
    ("RSNN_M3B_BASELINE_SNN","c8c9ec16d8d8b3a3521c116b2f4d35afd7b48637","36d27326b70fc0dd620f1cd870ba76aa38f9e4e5","utils/snn.py","dd11e3473a7c865ad58023500b90de16835f818a","baseline_m3b_snn.py"),
    ("RSNN_M3B_BASELINE_TRAIN_SNN","c8c9ec16d8d8b3a3521c116b2f4d35afd7b48637","36d27326b70fc0dd620f1cd870ba76aa38f9e4e5","utils/train_snn.py","b65cda49ef117c167b5a78b27a8fe27cd56c934d","baseline_m3b_train_snn.py"),
    ("RSNN_M3B_BASELINE_RSNN_INTEGRITY","c8c9ec16d8d8b3a3521c116b2f4d35afd7b48637","36d27326b70fc0dd620f1cd870ba76aa38f9e4e5","utils/rsnn_integrity.py","113c2b1566501abab919f841c3e8a606e26c3ba6","baseline_m3b_rsnn_integrity.py"),
    ("RSNN_M4B_BASELINE_TRAIN_SNN","914338dd5909836ffc747d62aff59e14c50e2e60","b228a475ed6263c6b2cbcbc267a241dc056b27ac","utils/train_snn.py","d45488ee265915cdbcfc3d9f29d50f4a66419163","baseline_m4b_train_snn.py"),
)

def export(out,ref,path,expected,name):
    target=out/name
    target.write_bytes(subprocess.check_output(["git","show",f"{ref}:{path}"]))
    assert git("hash-object",str(target))==expected
    compile(target.read_bytes(),str(target),"exec")
    return target

def validate_scope(out):
    assert git("status","--porcelain","--untracked-files=all")==""
    assert git("rev-parse",BASE+"^{tree}")==TREE
    subprocess.run(["git","merge-base","--is-ancestor",BASE,"HEAD"],check=True)
    delta={tuple(x.split("\t")) for x in git("diff","--name-status",BASE,"HEAD").splitlines()}
    assert delta=={("A",p) for p in ADDITIONS}|{("M",p) for p in MODIFIED},delta
    def entries(ref):
        return {v.split("\t",1)[1]:v.split("\t",1)[0] for v in git("ls-tree","-r",ref).splitlines()}
    before,after=entries(BASE),entries("HEAD")
    assert len(before)==415 and len(after)==421
    assert set(after)-set(before)==ADDITIONS and set(before)<=set(after)
    assert {p for p,v in before.items() if after[p]!=v}==MODIFIED
    assert all(before[p].split()[:2]==after[p].split()[:2] for p in MODIFIED)
    (out/"baseline_identity.txt").write_text(git("show","-s","--format=%H%n%T%n%s",BASE)+"\n")
    (out/"candidate_identity.txt").write_text(git("show","-s","--format=%H%n%T%n%s","HEAD")+"\n")
    (out/"delta.txt").write_text(git("diff","--name-status",BASE,"HEAD")+"\n")
    (out/"changed_blobs.txt").write_text(git("ls-tree","-r","HEAD","--",*sorted(ADDITIONS|MODIFIED))+"\n")
    for path,h in BLOBS.items():
        dest=export(out,BASE,path,h,"base_"+Path(path).name)
        if path!=static.PRODUCTION:
            assert dest.read_bytes()==Path(path).read_bytes()
    reference=out/"base_train_snn.py"
    actual=out/"candidate_train_snn.py"
    actual.write_bytes(Path(static.PRODUCTION).read_bytes())
    assert git("hash-object",str(actual))==git("rev-parse","HEAD:"+static.PRODUCTION)
    (out/"source_blobs.json").write_text(json.dumps(dict(R=static.BASE_BLOB,G=git("hash-object",str(actual))),indent=2)+"\n")
    for path,edits in static.ADAPTER_EDITS.items():
        old=subprocess.check_output(["git","show",BASE+":"+path]).decode("utf-8")
        new=Path(path).read_text()
        assert static.transform(old,edits)==new and static.transform(new,edits,True)==old
    for p in ADDITIONS|MODIFIED:
        if p.endswith(".py"):
            compile(Path(p).read_bytes(),p,"exec")
    static.verify(reference)
    for var,ref,tree,path,h,name in HISTORICAL:
        assert git("rev-parse",ref+"^{tree}")==tree
        dest=export(out,ref,path,h,name)
        os.environ[var]=str(dest)
    os.environ["RSNN_M5C2_BASELINE"]=str(reference)
    # Verify both historical fallback chains without using exported overrides.
    from scripts.research.rsnn_memory_m4b_static import restore_train, BASE_BLOB as M4B_BASE
    from scripts.research.rsnn_memory_m3b_static import restore, BLOBS as M3B_BLOBS
    original=static.restore_if_candidate(actual.read_text())
    m4=restore_train(original)
    assert static.blob(m4)==M4B_BASE
    assert static.blob(restore(static.PRODUCTION,m4))==M3B_BLOBS[static.PRODUCTION]
    # Historical M3a tree remains pinned even though it has no extra export.
    assert git("rev-parse","fdc220c75520903a9e489fbe4778bb3a6b0b1efd^{tree}")=="e7699924b1e61f5e21f768dc8f139de1318ea0b7"
    print("PASS exact scope, all 11 historical exports and reversible reconstruction chains",flush=True)
    return reference

def run(out,execute):
    reference=validate_scope(out)
    environment(out)
    from scripts.research import rsnn_memory_m4b_probe as probe
    for path in (reference,out/"candidate_train_snn.py"):
        raw=path.read_text()
        for diagnostics,raw_batches in ((True,False),(False,True),(True,True)):
            probe.instrumented_source(raw,"candidate",diagnostics=diagnostics,raw_batches=raw_batches)
    ns=static.reference_namespace(reference)
    assert callable(ns["grads_batch"])
    assert len(summary.ORDER)==20 and len(set(summary.ORDER))==20
    if not execute:
        (out/"disposition.txt").write_text("Preparation only; no numerical validation or measurement.\n")
        return
    command(out,"focused",str(PY),"-m","pytest","-q","scripts/tests/test_rsnn_memory_m5c2.py",
            "--junitxml="+str(out/"focused.xml"))
    command(out,"check_focused",str(PY),"-m","scripts.research.rsnn_memory_m5c2_summary","--out",str(out),"--junit","focused")
    command(out,"full_regression",str(PY),"-m","pytest","-q","scripts/tests",
            "--junitxml="+str(out/"full_regression.xml"))
    command(out,"check_full_regression",str(PY),"-m","scripts.research.rsnn_memory_m5c2_summary","--out",str(out),"--junit","full_regression")
    for p,m,a,r in summary.ORDER:
        key=summary.name(p,m,a,r)
        with (out/"execution_order.txt").open("a") as f:
            f.write(f"{p} {m} {a} {r}\n")
        argv=("--protocol",p,"--mode",m,"--arm",a,"--round",str(r))
        command(out,key,str(PY),"-m","scripts.research.rsnn_memory_m5c2_bench",
                "--reference",str(reference),"--out",str(out/(key+".json")),*argv)
        command(out,"check_"+key,str(PY),"-m","scripts.research.rsnn_memory_m5c2_summary",
                "--out",str(out),*argv)
    command(out,"summary",str(PY),"-m","scripts.research.rsnn_memory_m5c2_summary","--out",str(out),"--final")
    assert git("status","--porcelain","--untracked-files=all")==""
    (out/"disposition.txt").write_text("Completed validation; stop for review. No automatic adoption.\n")

def main():
    if sys.flags.optimize:
        raise RuntimeError("Assertions must remain enabled")
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only",action="store_true")
    mode.add_argument("--execute-approved",action="store_true")
    a=p.parse_args()
    os.chdir(git("rev-parse","--show-toplevel"))
    os.environ.update(LC_ALL="C",MPLBACKEND="Agg")
    os.environ.pop("PYTHONOPTIMIZE",None)
    os.umask(0o077)
    root=Path.cwd()/"results/rsnn_memory_m5c2"
    subprocess.run(["git","check-ignore","-q",str(root/"probe")],check=True)
    root.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="validation_" if a.execute_approved else "static_",dir=root))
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
