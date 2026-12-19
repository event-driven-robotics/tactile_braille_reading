"""M3b exact source transformations and static checks; no numerical execution."""
import ast
import hashlib
from pathlib import Path
import subprocess

BASE="c8c9ec16d8d8b3a3521c116b2f4d35afd7b48637"
TREE="36d27326b70fc0dd620f1cd870ba76aa38f9e4e5"
BLOBS={
  "utils/rsnn_integrity.py": "113c2b1566501abab919f841c3e8a606e26c3ba6",
  "utils/snn.py": "dd11e3473a7c865ad58023500b90de16835f818a",
  "utils/train_snn.py": "b65cda49ef117c167b5a78b27a8fe27cd56c934d"
}
EDITS={
  "utils/rsnn_integrity.py": [
    [
      "from pathlib import Path\n",
      "from pathlib import Path\nfrom contextlib import contextmanager\nfrom contextvars import ContextVar\n"
    ],
    [
      "def finite_tensors(named, stage):",
      "_FINITE_CHUNK_ELEMENTS = 1_048_576\n_BOUNDED_ACTIVITY = ContextVar(\"rsnn_bounded_activity\", default=False)\n\n\n@contextmanager\ndef _bounded_activity_scope(*, enabled):\n    \"\"\"Select bounded validation only for the current activity check.\"\"\"\n    token = _BOUNDED_ACTIVITY.set(enabled)\n    try:\n        yield\n    finally:\n        _BOUNDED_ACTIVITY.reset(token)\n\n\ndef _activity_finite_flag(t):\n    if not (type(t) is torch.Tensor and t.device.type == \"cuda\"\n            and t.layout == torch.strided and t.dtype in SUPPORTED\n            and t.numel() > _FINITE_CHUNK_ELEMENTS and t.is_contiguous()\n            and not t.is_conj() and not t.is_neg()):\n        return torch.isfinite(t).all()\n    flat = t.view(-1)\n    flag = torch.ones((), dtype=torch.bool, device=t.device)\n    for start in range(0, flat.numel(), _FINITE_CHUNK_ELEMENTS):\n        chunk = flat[start:start + _FINITE_CHUNK_ELEMENTS]\n        flag.logical_and_(torch.isfinite(chunk).all())\n    return flag\n\n\ndef finite_tensors(named, stage):"
    ],
    [
      "            flags = torch.stack([torch.isfinite(t).all() for _, t in group])",
      "            if stage == \"network activity\" and _BOUNDED_ACTIVITY.get():\n                flags = torch.stack([_activity_finite_flag(t) for _, t in group])\n            else:\n                flags = torch.stack([torch.isfinite(t).all() for _, t in group])"
    ]
  ],
  "utils/snn.py": [
    [
      "                             temporal_sum, probability_softmax)",
      "                             temporal_sum, probability_softmax, _bounded_activity_scope)"
    ],
    [
      "    check_activity(readout_activity, auxiliary_histories, inputs, params, layers)",
      "    with _bounded_activity_scope(enabled=release_forward_locals):\n        check_activity(readout_activity, auxiliary_histories, inputs, params, layers)"
    ]
  ],
  "utils/train_snn.py": [
    [
      "    require_accuracy)\n",
      "    require_accuracy, _bounded_activity_scope)\n"
    ],
    [
      "            check_activity(readout_activity, recs, x_local, params, layers)",
      "            # The forward no-grad context has exited; finite_tensors owns\n            # detachment and no-grad for this independent validation boundary.\n            with _bounded_activity_scope(enabled=(\n                    params[\"eprop\"] and not params.get(\"debug\", False)\n                    and not params.get(\"return_extended_recs\", False))):\n                check_activity(readout_activity, recs, x_local, params, layers)"
    ]
  ]
}
ALLOWED=set(BLOBS)|{"scripts/tests/test_rsnn_memory_m1b.py","scripts/tests/test_rsnn_memory_m3b.py",
    "scripts/research/rsnn_memory_m3b_static.py","scripts/research/rsnn_memory_m3b_probe.py",
    "scripts/research/run_rsnn_memory_m3b_validation.sh","docs/rsnn_memory_m3b_validation.md"}

def blob(s):
    data=s.encode("utf-8")
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()

def transform(path,s,reverse=False):
    for before,after in EDITS[path]:
        if reverse:
            before,after=after,before
        assert s.count(before)==1, (path,before)
        s=s.replace(before,after,1)
    return s

def restore(path,s):
    if blob(s)!=BLOBS[path]:
        s=transform(path,s,True)
    assert blob(s)==BLOBS[path],path
    return s

def git(*a):
    return subprocess.check_output(["git",*a],text=True).strip()

def require(ok,label):
    assert ok,label
    print("PASS",label)

def main():
    require(git("rev-parse",BASE+"^{tree}")==TREE,"baseline tree")
    require(not git("status","--porcelain","--untracked-files=all"),"clean candidate")
    require(set(git("diff","--name-only",BASE,"HEAD").splitlines())==ALLOWED,"exact allowlist")
    require(git("hash-object","utils/neuron_models.py")=="be5c748572667f05556f48416232e8c7a7354b9c","M2a and S2 unchanged")
    for path in BLOBS:
        old=subprocess.check_output(["git","show",BASE+":"+path],text=True)
        new=Path(path).read_text(encoding="utf-8")
        require(blob(old)==BLOBS[path] and transform(path,old)==new and restore(path,new)==old,path+" exact restoration")
        a,b=ast.parse(old),ast.parse(new)
        funcs={n.name:n for n in b.body if isinstance(n,ast.FunctionDef)}
        for n in a.body:
            if isinstance(n,ast.FunctionDef):
                assert ast.dump(n.args)==ast.dump(funcs[n.name].args)
                if n.name not in ("finite_tensors","run_snn","train"):
                    assert ast.dump(n)==ast.dump(funcs[n.name]),(path,n.name)
        print("PASS",path,"signatures and unrelated functions")
    root=ast.parse(Path("utils/rsnn_integrity.py").read_text())
    fn=next(n for n in root.body if isinstance(n,ast.FunctionDef) and n.name=="_activity_finite_flag")
    forbidden={"item","cpu","numpy","tolist","synchronize","contiguous","reshape","to"}
    require(not any(isinstance(n,ast.Attribute) and n.attr in forbidden for n in ast.walk(fn))
            and not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="bool" for n in ast.walk(fn)),
            "no full copy or explicit scalar synchronization")
    p="scripts/tests/test_rsnn_memory_m1b.py"
    old=subprocess.check_output(["git","show",BASE+":"+p],text=True)
    require(old.replace('source=transform(Path(snn.__file__).read_text(encoding="utf-8"),True)',
        'from scripts.research.rsnn_memory_m3b_static import restore\n        source=transform(restore("utils/snn.py",Path(snn.__file__).read_text(encoding="utf-8")),True)',1)==Path(p).read_text(),
        "only historical reconstruction adapter changed")
    for p in sorted(ALLOWED):
        if p.endswith(".py"):
            compile(Path(p).read_bytes(),p,"exec")
            print("PASS compile",p)
    print("STATIC M3b PASS")

if __name__=="__main__":
    main()
