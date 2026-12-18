"""M1 source-only verification; no numerical execution."""
import ast
from pathlib import Path
import subprocess

BASE="4b4b7f822baebb7f4de40c3204d72927a40bb72e"
TREE="aa66488aa907ed12a09a8b654f034ebc1195f23a"
ALLOWED={"utils/train_snn.py","scripts/tests/test_rsnn_memory_m1.py",
         "scripts/research/rsnn_memory_m1_probe.py","scripts/research/rsnn_memory_m1_static.py",
         "scripts/research/run_rsnn_memory_m1_validation.sh","docs/rsnn_memory_m1_validation.md"}

def git(*a):
    return subprocess.check_output(["git",*a],text=True).strip()

def require(ok,label):
    if not ok:
        raise RuntimeError(label)
    print("PASS",label)

def main():
    require(git("rev-parse",BASE+"^{tree}")==TREE,"baseline tree")
    require(not git("status","--porcelain","--untracked-files=all"),"clean candidate")
    require(set(git("diff","--name-only",BASE,"HEAD").splitlines())==ALLOWED,"exact file allowlist")
    path="utils/train_snn.py"
    old=subprocess.check_output(["git","show",BASE+":"+path],text=True)
    new=Path(path).read_text(encoding="utf-8")
    former="""            # Free up memory by deleting large intermediate tensors
            # del readout_activity, recs, hidden_spike_history, m, am
            # if not params["eprop"]:
            # del class_log_probabilities, regularization_loss"""
    replacement="""            # Ordinary manual training has consumed all returned histories.
            # Drop every local alias before the next forward or epoch evaluation.
            # Layer-owned recordings, masters and the eager diagnostic paths stay intact.
            if (params["eprop"] and not params.get("debug", False)
                    and not params.get("return_extended_recs", False)):
                del readout_activity, recs, hidden_spike_history
                del hidden_pre_reset_membrane_history, _readout_membrane_history
                del readout_probabilities, hidden_refractory_mask"""
    require(new.count(replacement)==1 and new.replace(replacement,former)==old,
            "only exact guarded cleanup replacement; all other source unchanged")
    a,b=ast.parse(old),ast.parse(new)
    train=next(n for n in b.body if isinstance(n,ast.FunctionDef) and n.name=="train")
    loop=next(n for n in ast.walk(train) if isinstance(n,ast.For) and
              isinstance(n.target,ast.Tuple) and ast.unparse(n.target).startswith("(batch_index,"))
    guard=loop.body[-1]
    require(isinstance(guard,ast.If) and all(isinstance(n,ast.Delete) for n in guard.body),
            "cleanup is last statement of successful batch")
    require(not guard.orelse and [ast.unparse(t) for n in guard.body for t in n.targets]==
            ["readout_activity","recs","hidden_spike_history","hidden_pre_reset_membrane_history",
             "_readout_membrane_history","readout_probabilities","hidden_refractory_mask"],
            "only approved local references")
    loop.body.pop()
    require(ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False),
            "exact baseline AST after removing cleanup")
    for p in sorted(ALLOWED):
        if p.endswith(".py"):
            compile(Path(p).read_bytes(),p,"exec")
            print("PASS compile",p)
    print("STATIC M1 PASS")
if __name__=="__main__":
    main()
