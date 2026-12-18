#!/usr/bin/env bash
# S3a/S3b only: exact kernel-shape feasibility, no training or production changes.
set -euo pipefail
export LC_ALL=C MPLBACKEND=Agg
umask 077
cd "$(git rev-parse --show-toplevel)"
BASE=91858600f7addf0ab1698cc34a5de5ced303b75a
TREE=1636682216bc5c0a0385d3c2665a15eb5a7ac4ce
PY="$HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
test -x "$PY"
for cmd in git mktemp zip sha256sum; do command -v "$cmd" >/dev/null; done
test "$(git rev-parse "$BASE^{tree}")" = "$TREE"
git merge-base --is-ancestor "$BASE" HEAD
test -z "$(git status --porcelain --untracked-files=all)"
expected="$(printf '%s\n' 'A	docs/rsnn_streaming_s3ab_feasibility.md' 'A	scripts/research/rsnn_streaming_s3ab_probe.py' 'A	scripts/research/run_rsnn_streaming_s3ab_feasibility.sh')"
test "$(git diff --name-status "$BASE" HEAD)" = "$expected"
test "$(git hash-object utils/neuron_models.py)" = a390ba10ea0a60e4c9fdcf77c729c76165598033
test "$(git hash-object utils/snn.py)" = 380f4d1b212a80457226cbcefe226643bae92ee3
ROOT="$PWD/results/rsnn_streaming_s3ab"
git check-ignore -q "$ROOT/probe"
mkdir -p "$ROOT"
OUT="$(mktemp -d "$ROOT/feasibility_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
ARCHIVE="$OUT.zip"
finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    (cd "$OUT" && shopt -s nullglob && files=(./*.txt ./*.log ./*.json ./*.jsonl) && sha256sum "${files[@]}" > SHA256SUMS && zip -q "$ARCHIVE" "${files[@]}" SHA256SUMS && zip -T "$ARCHIVE") || exit 1
    sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
    printf '\nEvidence archive: %s\n' "$ARCHIVE"
    exit "$rc"
}
trap finish EXIT
git show -s --format='%H%n%T%n%s' HEAD > "$OUT/candidate_identity.txt"
git show -s --format='%H%n%T%n%s' "$BASE" > "$OUT/baseline_identity.txt"
git diff --name-status "$BASE" HEAD > "$OUT/delta.txt"
printf '%s\n' "$PY" > "$OUT/environment.txt"
"$PY" -m pip freeze >> "$OUT/environment.txt"
"$PY" -m pip check 2>&1 | tee "$OUT/pip_check.log"
"$PY" -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert sys.version_info[:3] == (3,11,15); assert torch.__version__ == "2.13.0+cu130"; assert torch.version.cuda == "13.0"; assert torch.cuda.is_available(); print(torch.cuda.get_device_properties(0))' 2>&1 | tee "$OUT/runtime.log"
bash -n scripts/research/run_rsnn_streaming_s3ab_feasibility.sh
"$PY" -c 'from pathlib import Path; p=Path("scripts/research/rsnn_streaming_s3ab_probe.py"); compile(p.read_bytes(),str(p),"exec"); print("PASS static Python compile; baseline source identities and allowlist verified")' 2>&1 | tee "$OUT/static.log"
set +e
"$PY" -m scripts.research.rsnn_streaming_s3ab_probe --out "$OUT" 2>&1 | tee "$OUT/probe.log"
statuses=("${PIPESTATUS[@]}")
set -e
test "${statuses[1]}" -eq 0
rc="${statuses[0]}"
if [[ "$rc" == 0 || "$rc" == 2 ]]; then
    test -s "$OUT/summary.json"
    "$PY" - "$OUT" "$rc" <<'PYCODE'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
s=json.loads((p/"summary.json").read_text())
assert s["cases"]==36 and s["actual_forward_cases"]==28
assert s["projection_comparisons"]==128 and s["softmax_comparisons"]==64
for name,count in (("cases",36),("projection",128),("softmax",64)):
    rows=[json.loads(line) for line in (p/(name+".jsonl")).read_text().splitlines()]
    assert len(rows)==count
    keys=[(r["case"],r.get("arm"),r.get("layout")) for r in rows]
    assert len(set(keys))==count
assert s["all_exact"] == (int(sys.argv[2])==0)
print("Complete feasibility matrix; review exactness results before any implementation.")
PYCODE
fi
exit "$rc"
