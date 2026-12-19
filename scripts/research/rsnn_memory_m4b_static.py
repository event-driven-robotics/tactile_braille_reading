"""M4b reviewed source restoration and scope checks (no numerical execution)."""
import ast
import hashlib
from pathlib import Path
import subprocess

BASE="914338dd5909836ffc747d62aff59e14c50e2e60"
TREE="b228a475ed6263c6b2cbcbc267a241dc056b27ac"
BASE_BLOB="d45488ee265915cdbcfc3d9f29d50f4a66419163"
EDITS=[
  [
    "            hidden_spike_history = recs[1]",
    "            release_training_locals = (params[\"eprop\"] and not params.get(\"debug\", False)\n                                       and not params.get(\"return_extended_recs\", False))\n            hidden_spike_history = recs[1]"
  ],
  [
    "                    hidden_pre_reset_membrane_history, hidden_spike_history, _readout_membrane_history = recs[:3]",
    "                    hidden_pre_reset_membrane_history, hidden_spike_history, _readout_membrane_history = recs[:3]\n                    if release_training_locals:\n                        del recs, _readout_membrane_history"
  ],
  [
    "                    del input_math_weights, recurrent_math_weights, readout_math_weights, same_forward_expanded_inputs",
    "                    del input_math_weights, recurrent_math_weights, readout_math_weights, same_forward_expanded_inputs\n                    if release_training_locals:\n                        del hidden_pre_reset_membrane_history, readout_activity, readout_probabilities\n                        del x_local"
  ],
  [
    "            # Ordinary manual training has consumed all returned histories.\n            # Drop every local alias before the next forward or epoch evaluation.\n            # Layer-owned recordings, masters and the eager diagnostic paths stay intact.\n            if (params[\"eprop\"] and not params.get(\"debug\", False)\n                    and not params.get(\"return_extended_recs\", False)):\n                del readout_activity, recs, hidden_spike_history\n                del hidden_pre_reset_membrane_history, _readout_membrane_history\n                del readout_probabilities, hidden_refractory_mask",
    "            # Ordinary manual training has consumed the remaining local histories.\n            # Layer-owned recordings, masters and the eager diagnostic paths stay intact.\n            if release_training_locals:\n                del hidden_spike_history, hidden_refractory_mask"
  ]
]
ADAPTERS={
  "scripts/tests/test_rsnn_memory_m1.py": [
    [
      "def exercise(device,dtype,mode,route,config,baseline,monkeypatch,fault=None):",
      "def exercise(device,dtype,mode,route,config,baseline,monkeypatch,fault=None,*,early_release=None):"
    ],
    [
      "    release = p[\"eprop\"] and route==\"ordinary\" and not baseline",
      "    release = p[\"eprop\"] and route==\"ordinary\" and not baseline\n    # Historical pinned train functions retain the M1 optimizer-entry contract.\n    if early_release is None:\n        early_release = release\n    assert not early_release or release"
    ],
    [
      "        assert all(ref() is not None for ref in refs[-1])",
      "        expected_alive = [False,False,True,False] if early_release else [True]*len(refs[-1])\n        assert [ref() is not None for ref in refs[-1]] == expected_alive"
    ]
  ],
  "scripts/tests/test_rsnn_memory_m3b.py": [
    [
      "        source=restore(path,Path(module.__file__).read_text(encoding=\"utf-8\"))",
      "        source=Path(module.__file__).read_text(encoding=\"utf-8\")\n        if path==\"utils/train_snn.py\":\n            from scripts.research.rsnn_memory_m4b_static import restore_train\n            source=restore_train(source)\n        source=restore(path,source)"
    ],
    [
      "        value=exercise(device,dtype,mode,route,config,False,monkeypatch,fault=fault)",
      "        value=exercise(device,dtype,mode,route,config,False,monkeypatch,fault=fault,\n                       early_release=not baseline and route==\"ordinary\" and mode in MODES)"
    ]
  ]
}
ADDITIONS={"scripts/research/rsnn_memory_m4b_static.py",
    "scripts/tests/test_rsnn_memory_m4b.py","scripts/research/rsnn_memory_m4b_probe.py",
    "scripts/research/rsnn_memory_m4b_timing.py","scripts/research/run_rsnn_memory_m4b_validation.sh",
    "docs/rsnn_memory_m4b_validation.md"}

def blob(s):
    data=s.encode("utf-8")
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()

def transform(s,edits=EDITS,reverse=False):
    for before,after in (reversed(edits) if reverse else edits):
        if reverse:
            before,after=after,before
        assert s.count(before)==1,before
        s=s.replace(before,after,1)
    return s

def restore_train(s):
    if blob(s)!=BASE_BLOB:
        s=transform(s,reverse=True)
    assert blob(s)==BASE_BLOB
    return s

def main():
    def git(*args):
        return subprocess.check_output(["git",*args],text=True)
    assert git("rev-parse",BASE+"^{tree}").strip()==TREE
    assert not git("status","--porcelain","--untracked-files=all").strip()
    delta={tuple(row.split("\t")) for row in git("diff","--name-status",BASE,"HEAD").splitlines()}
    assert delta=={("A",p) for p in ADDITIONS}|{("M",p) for p in ["utils/train_snn.py",*ADAPTERS]}
    print("PASS exact scope: one production file, two historical adapters, six additions")
    p="utils/train_snn.py"
    old=git("show",BASE+":"+p)
    new=Path(p).read_text()
    assert blob(old)==BASE_BLOB and transform(old)==new and restore_train(new)==old
    print("PASS exact forward/reverse training source")
    a,b=ast.parse(old),ast.parse(new)
    fn={n.name:n for n in b.body if isinstance(n,ast.FunctionDef)}
    for n in a.body:
        if isinstance(n,ast.FunctionDef):
            assert ast.dump(n.args)==ast.dump(fn[n.name].args)
            if n.name!="train":
                assert ast.dump(n)==ast.dump(fn[n.name])
    print("PASS public signatures and all unrelated functions")
    for p,edits in ADAPTERS.items():
        old=git("show",BASE+":"+p)
        new=Path(p).read_text()
        assert transform(old,edits)==new and transform(new,edits,True)==old
        print("PASS exact historical adapter",p)
    for p in sorted(ADDITIONS|set(ADAPTERS)|{"utils/train_snn.py"}):
        if p.endswith(".py"):
            compile(Path(p).read_bytes(),p,"exec")
            print("PASS compile",p)
    print("STATIC M4b PASS")

if __name__=="__main__":
    main()
