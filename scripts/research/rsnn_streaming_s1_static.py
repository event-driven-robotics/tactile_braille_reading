"""Static-only S1 structural audit; no imports of repository production modules."""
import ast
import subprocess
import sys
from pathlib import Path

BASE = "8399ade0d3d003c6725fddbf8401756081274f1d"
TREE = "20e2c9d2831f580f8df43f53b3bbaa5e3a94ecf9"
ALLOWED = {"utils/train_snn.py", "scripts/tests/test_rsnn_streaming_s1.py",
           "scripts/research/rsnn_streaming_s1_static.py",
           "scripts/research/run_rsnn_streaming_s1_validation.sh",
           "docs/rsnn_streaming_s1_validation.md"}

def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

def dump(nodes):
    return [ast.dump(n, include_attributes=False) for n in nodes]

def require(ok, label):
    if not ok:
        raise RuntimeError(label)
    print("PASS", label)

def main():
    require(git("rev-parse", BASE+"^{tree}") == TREE, "baseline tree")
    require(not git("status", "--porcelain", "--untracked-files=all"), "clean candidate worktree")
    changed = set(git("diff", "--name-only", BASE, "HEAD").splitlines())
    require(changed == ALLOWED, "exact changed-file allowlist")
    old = subprocess.check_output(["git", "show", BASE+":utils/train_snn.py"], text=True)
    new = Path("utils/train_snn.py").read_text(encoding="utf-8")
    a, b = ast.parse(old), ast.parse(new)
    old_defs = {n.name:n for n in a.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    new_defs = {n.name:n for n in b.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    added = {"_EpropBatchState", "_init_eprop_state", "_step_eprop", "_finalize_eprop"}
    require(new_defs.keys() == old_defs.keys() | added, "only approved definitions added")
    require(dump([n for n in a.body if getattr(n, "name", None) != "grads_batch"]) ==
            dump([n for n in b.body if getattr(n, "name", None) not in added | {"grads_batch"}]),
            "all other top-level statements unchanged")
    o, c = old_defs["grads_batch"], new_defs["grads_batch"]
    require(ast.dump(o.args) == ast.dump(c.args) and dump(o.decorator_list) == dump(c.decorator_list)
            and ast.dump(o.returns) == ast.dump(c.returns), "public signature and decorator")
    loop = next(i for i,n in enumerate(o.body) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "t")
    allocation = next(i for i,n in enumerate(o.body) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "allow_autapses and (trainable_families[0] or trainable_families[1])")
    require(dump(o.body[:allocation]) == dump(c.body[:-3]), "validation and grad preparation")
    init = new_defs["_init_eprop_state"]
    step = new_defs["_step_eprop"]
    finalize = new_defs["_finalize_eprop"]
    require(dump(o.body[allocation:loop]) == dump(init.body[2:-1]), "allocation AST")
    require(dump(o.body[loop].body) == dump(step.body[8:-3]), "timestep recurrence AST")
    require(dump(o.body[loop+1:]) == dump(finalize.body[1:]), "finalization AST")
    require(isinstance(c.body[-2], ast.For) and dump([o.body[loop].target,o.body[loop].iter]) ==
            dump([c.body[-2].target,c.body[-2].iter]), "chronological loop")
    require([n.value.func.id for n in (c.body[-3], c.body[-2].body[0], c.body[-1])] ==
            ["_init_eprop_state", "_step_eprop", "_finalize_eprop"], "wrapper call order")
    for path in sorted(changed):
        if path.endswith(".py"):
            compile(Path(path).read_bytes(), path, "exec")
            print("PASS compile", path)
    print("STATIC S1 PASS")

if __name__ == "__main__":
    main()
