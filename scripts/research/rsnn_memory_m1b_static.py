"""M1b reviewed source restoration; no numerical execution."""
import ast
import hashlib
from pathlib import Path
import subprocess

BASE="89a6016a1388763a5d0e529775fc9e83cbf36ce6"
TREE="1b211284346f9d65f30290719d660c30ce3fa0ba"
BASE_BLOB="1e299a066cd811f267b681fddfd257783e53ed8a"
EDITS=[
  [
    "    with _direct_hidden_history_scope(rec_layer, input_projection, enabled=(\n            _eprop_weight_sink is not None and _eprop_input_sink is not None\n            and not params.get(\"debug\", False) and not return_syn\n            and forward_diagnostics is None)):\n",
    "    release_forward_locals = (\n        _eprop_weight_sink is not None and _eprop_input_sink is not None\n        and not params.get(\"debug\", False) and not return_syn\n        and forward_diagnostics is None)\n    with _direct_hidden_history_scope(rec_layer, input_projection,\n                                      enabled=release_forward_locals):\n"
  ],
  [
    "    \n    # Readout layer",
    "    if release_forward_locals:\n        # The hidden call and its private recording scope have finished.\n        del input_projection\n\n    # Readout layer"
  ],
  [
    "            readout_membrane_steps.append(readout_membrane_state)\n\n        readout_membrane_history = torch.stack(readout_membrane_steps, dim=1)\n        # E-prop readout activity is class probabilities, not emitted spikes.\n        readout_activity = probability_softmax(readout_membrane_history)\n        readout_drive_history = readout_projection\n",
    "            readout_membrane_steps.append(readout_membrane_state)\n        if release_forward_locals:\n            # No extended drive history is requested by this route.\n            del readout_projection\n\n        readout_membrane_history = torch.stack(readout_membrane_steps, dim=1)\n        if release_forward_locals:\n            # The assembled history is independent of its timestep tensors.\n            del readout_membrane_steps, readout_membrane_state\n        # E-prop readout activity is class probabilities, not emitted spikes.\n        readout_activity = probability_softmax(readout_membrane_history)\n        if not release_forward_locals:\n            readout_drive_history = readout_projection\n"
  ]
]
ALLOWED={"utils/snn.py","scripts/tests/test_rsnn_memory_m1b.py",
         "scripts/research/rsnn_memory_m1b_probe.py","scripts/research/rsnn_memory_m1b_static.py",
         "scripts/research/run_rsnn_memory_m1b_validation.sh","docs/rsnn_memory_m1b_validation.md"}

def transform(source, reverse=False):
    for before,after in EDITS:
        if reverse:
            before,after=after,before
        assert source.count(before)==1, "nonunique M1b source anchor"
        source=source.replace(before,after,1)
    return source

def blob(source):
    data=source.encode("utf-8")
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()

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
    require(git("hash-object","utils/neuron_models.py")=="be5c748572667f05556f48416232e8c7a7354b9c","M2a hidden recording unchanged")
    require(git("hash-object","utils/train_snn.py")=="b65cda49ef117c167b5a78b27a8fe27cd56c934d","M1 cleanup and S1 unchanged")
    require(git("hash-object","utils/rsnn_integrity.py")=="113c2b1566501abab919f841c3e8a606e26c3ba6","integrity and softmax unchanged")
    old=subprocess.check_output(["git","show",BASE+":utils/snn.py"],text=True)
    new=Path("utils/snn.py").read_text(encoding="utf-8")
    require(blob(old)==BASE_BLOB,"pinned snn blob")
    require(transform(old)==new and transform(new,True)==old,"exact reviewed edits and reverse restoration")
    def fn(s,name):
        return next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name==name)
    def dump(n):
        return ast.dump(n,include_attributes=False)
    require(dump(fn(old,"run_snn").args)==dump(fn(new,"run_snn").args),"public signature unchanged")
    require(dump(fn(old,"_step_eprop_readout"))==dump(fn(new,"_step_eprop_readout")),"S2 readout transition unchanged")
    for p in sorted(ALLOWED):
        if p.endswith(".py"):
            compile(Path(p).read_bytes(),p,"exec")
            print("PASS compile",p)
    print("STATIC M1b PASS")

if __name__=="__main__":
    main()
