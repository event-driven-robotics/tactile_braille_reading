#!/usr/bin/env bash
# M3a research only: exactness before six isolated allocation arms.
set -euo pipefail
export LC_ALL=C MPLBACKEND=Agg
umask 077
cd "$(git rev-parse --show-toplevel)"
BASE=fdc220c75520903a9e489fbe4778bb3a6b0b1efd
TREE=e7699924b1e61f5e21f768dc8f139de1318ea0b7
PY="$HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
test -x "$PY"
for cmd in git mktemp zip sha256sum; do command -v "$cmd" >/dev/null; done
test "$(git rev-parse "$BASE^{tree}")" = "$TREE"
git merge-base --is-ancestor "$BASE" HEAD
test -z "$(git status --porcelain --untracked-files=all)"
ROOT="$PWD/results/rsnn_memory_m3a"
git check-ignore -q "$ROOT/probe"
mkdir -p "$ROOT"
OUT="$(mktemp -d "$ROOT/feasibility_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
ARCHIVE="$OUT.zip"
finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    (cd "$OUT" && shopt -s nullglob && files=(./*.txt ./*.log ./*.py ./*.json ./*.jsonl) && sha256sum "${files[@]}" > SHA256SUMS && zip -q "$ARCHIVE" "${files[@]}" SHA256SUMS && zip -T "$ARCHIVE") || exit 1
    sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
    printf '\nEvidence archive: %s\n' "$ARCHIVE"
    exit "$rc"
}
trap finish EXIT
git show -s --format='%H%n%T%n%s' HEAD > "$OUT/candidate_identity.txt"
git show -s --format='%H%n%T%n%s' "$BASE" > "$OUT/baseline_identity.txt"
git diff --name-status "$BASE" HEAD > "$OUT/delta.txt"
git show "$BASE:utils/rsnn_integrity.py" > "$OUT/baseline_rsnn_integrity.py"
test "$(git hash-object "$OUT/baseline_rsnn_integrity.py")" = 113c2b1566501abab919f841c3e8a606e26c3ba6
test "$(git hash-object utils/rsnn_integrity.py)" = 113c2b1566501abab919f841c3e8a606e26c3ba6
test "$(git hash-object utils/snn.py)" = dd11e3473a7c865ad58023500b90de16835f818a
test "$(git hash-object utils/neuron_models.py)" = be5c748572667f05556f48416232e8c7a7354b9c
test "$(git hash-object utils/train_snn.py)" = b65cda49ef117c167b5a78b27a8fe27cd56c934d
printf '%s\n' "$PY" > "$OUT/environment.txt"
"$PY" -m pip freeze >> "$OUT/environment.txt"
"$PY" -m pip check 2>&1 | tee "$OUT/pip_check.log"
"$PY" -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert sys.version_info[:3] == (3,11,15); assert torch.__version__ == "2.13.0+cu130"; assert torch.version.cuda == "13.0"; assert torch.cuda.is_available(); print(torch.cuda.get_device_properties(0))' 2>&1 | tee "$OUT/runtime.log"
bash -n scripts/research/run_rsnn_memory_m3a_feasibility.sh
"$PY" - "$BASE" <<'PYCODE' 2>&1 | tee "$OUT/static.log"
import ast,subprocess,sys
from pathlib import Path
base=sys.argv[1]
def git(*a):
    return subprocess.check_output(["git",*a],text=True).strip()
allowed={"docs/rsnn_memory_m3a_feasibility.md","scripts/research/rsnn_memory_m3a_probe.py","scripts/research/run_rsnn_memory_m3a_feasibility.sh"}
rows=git("diff","--name-status",base,"HEAD").splitlines()
assert {tuple(r.split("\t")) for r in rows}=={("A",p) for p in allowed}
print("PASS exactly three research additions; all existing production/tests/docs unchanged")
for p in allowed:
    if p.endswith(".py"):
        compile(Path(p).read_bytes(),p,"exec")
        root=ast.parse(Path(p).read_text())
        fn=next(n for n in root.body if isinstance(n,ast.FunctionDef) and n.name=="bounded_flag")
        forbidden={"item","cpu","numpy","tolist","synchronize","contiguous","reshape","to"}
        assert not any(isinstance(n,ast.Attribute) and n.attr in forbidden for n in ast.walk(fn))
        assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="bool" for n in ast.walk(fn))
        print("PASS compile and no host scalar transfer/full-copy fallback in bounded predicate")
print("STATIC M3a PASS")
PYCODE
"$PY" -m scripts.research.rsnn_memory_m3a_probe --reference "$OUT/baseline_rsnn_integrity.py" --phase exactness --out "$OUT" 2>&1 | tee "$OUT/exactness.log"
"$PY" - "$OUT" <<'PYCODE' 2>&1 | tee "$OUT/exactness_count.log"
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
rows=[json.loads(l) for l in (p/"exactness.jsonl").read_text().splitlines()]
summary=json.loads((p/"exactness_summary.json").read_text())
assert len(rows)==len({(r["chunk_elements"],r["case"]) for r in rows})==250
assert all(r["exact"] and r["reference"]==r["candidate"] for r in rows)
assert summary["exact"] and summary["counts"]=={"262144":125,"1048576":125}
print("PASS 250 unique exactness comparisons; memory gate open")
PYCODE
for dtype in float32 float64; do
    for arm in whole 262144 1048576; do
        "$PY" -m scripts.research.rsnn_memory_m3a_probe --reference "$OUT/baseline_rsnn_integrity.py" --phase memory --dtype "$dtype" --arm "$arm" --out "$OUT/memory_${dtype}_${arm}.json" 2>&1 | tee "$OUT/memory_${dtype}_${arm}.log"
    done
done
"$PY" - "$OUT" <<'PYCODE' 2>&1 | tee "$OUT/memory_summary.log"
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
result={}
for dtype in ("float32","float64"):
    rows={arm:json.loads((p/f"memory_{dtype}_{arm}.json").read_text()) for arm in ("whole","262144","1048576")}
    ref=rows["whole"]
    result[dtype]={}
    for arm,v in rows.items():
        assert v["outcome"]==ref["outcome"]=={"type":"accepted","message":""}
        assert v["logical_input_bytes"]==ref["logical_input_bytes"]
        assert v["distinct_input_storage_bytes"]==ref["distinct_input_storage_bytes"]
        assert v["reference_blob"]==ref["reference_blob"]
        assert v["extra_peak_allocated"]>=0 and v["extra_peak_reserved"]>=0
        result[dtype][arm]=dict(entry=v["entry"],exit=v["exit"],
            extra_peak_allocated=v["extra_peak_allocated"],extra_peak_reserved=v["extra_peak_reserved"],
            extra_allocated_saving=ref["extra_peak_allocated"]-v["extra_peak_allocated"],
            max_logical_boolean_bytes=v["max_logical_boolean_bytes"],predicate_calls=v["predicate_calls"])
summary=dict(exactness_pass=True,allocation_arms=6,results=result,
             disposition="review required; isolated allocation only, no automatic production selection")
(p/"memory_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
PYCODE
