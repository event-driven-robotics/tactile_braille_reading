#!/usr/bin/env bash
# Clean detached S2 worktree; qualified environment only.
set -euo pipefail
export LC_ALL=C MPLBACKEND=Agg
umask 077
cd "$(git rev-parse --show-toplevel)"
BASE=3d744700818b87180de984a0be6a34cc0b9c9c57
S1=8399ade0d3d003c6725fddbf8401756081274f1d
PY="$HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
test -x "$PY"
for cmd in git mktemp zip sha256sum; do command -v "$cmd" >/dev/null; done
test "$(git rev-parse "$BASE^{tree}")" = fb22e17ae9cb3a870499fb766a99c8dac47758d1
test "$(git rev-parse "$S1^{tree}")" = 20e2c9d2831f580f8df43f53b3bbaa5e3a94ecf9
test -z "$(git status --porcelain --untracked-files=all)"
ROOT="$PWD/results/rsnn_streaming_s2"
git check-ignore -q "$ROOT/probe"
mkdir -p "$ROOT"
OUT="$(mktemp -d "$ROOT/validation_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
ARCHIVE="$OUT.zip"
finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    (cd "$OUT" && shopt -s nullglob && files=(./*.txt ./*.log ./*.py ./*.xml) && sha256sum "${files[@]}" > SHA256SUMS && zip -q "$ARCHIVE" "${files[@]}" SHA256SUMS && zip -T "$ARCHIVE") || exit 1
    sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
    printf '\nEvidence archive: %s\n' "$ARCHIVE"
    exit "$rc"
}
trap finish EXIT
git show -s --format='%H%n%T%n%s' HEAD > "$OUT/candidate_identity.txt"
git show -s --format='%H%n%T%n%s' "$BASE" > "$OUT/baseline_identity.txt"
git show -s --format='%H%n%T%n%s' "$S1" > "$OUT/s1_baseline_identity.txt"
git show "$S1:utils/train_snn.py" > "$OUT/baseline_train_snn.py"
git show "$BASE:utils/neuron_models.py" > "$OUT/baseline_neuron_models.py"
git show "$BASE:utils/snn.py" > "$OUT/baseline_snn.py"
test "$(git hash-object "$OUT/baseline_train_snn.py")" = c7ce2319108529041aff9affa52ce57083c924f0
test "$(git hash-object "$OUT/baseline_neuron_models.py")" = eb69f863221ff937ca9bcbb70b5c350ee37df642
test "$(git hash-object "$OUT/baseline_snn.py")" = 8743141870e4cc4dcf7d7314f04dab7455161ab1
git diff --stat "$BASE" HEAD > "$OUT/delta.txt"
printf '%s\n' "$PY" > "$OUT/environment.txt"
"$PY" -m pip freeze >> "$OUT/environment.txt"
"$PY" -m pip check 2>&1 | tee "$OUT/pip_check.log"
"$PY" -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert sys.version_info[:3] == (3,11,15); assert torch.__version__ == "2.13.0+cu130"; assert torch.version.cuda == "13.0"; assert torch.cuda.is_available(); print(torch.cuda.get_device_properties(0))' 2>&1 | tee "$OUT/runtime.log"
bash -n scripts/research/run_rsnn_streaming_s2_validation.sh
"$PY" scripts/research/rsnn_streaming_s2_static.py 2>&1 | tee "$OUT/static.log"
export RSNN_S1_BASELINE="$OUT/baseline_train_snn.py"
export RSNN_S2_BASELINE_NEURON="$OUT/baseline_neuron_models.py"
export RSNN_S2_BASELINE_SNN="$OUT/baseline_snn.py"
check_junit() {
    "$PY" - "$1" "$2" <<'PYCODE'
import sys
import xml.etree.ElementTree as ET
root = ET.parse(sys.argv[1]).getroot()
cases = root.findall(".//testcase")
expected = int(sys.argv[2])
bad = [c.attrib.get("name") for c in cases
       if any(c.find(tag) is not None for tag in ("failure","error","skipped"))]
if len(cases) != expected or bad:
    raise SystemExit(f"Unexpected test count or nonpassing cases: {len(cases)}/{expected}, {bad}")
print(f"Verified {expected}/{expected} passing tests, no failures or skips")
PYCODE
}
"$PY" -m pytest -q scripts/tests/test_rsnn_streaming_s2.py --junitxml="$OUT/s2_focused.xml" 2>&1 | tee "$OUT/s2_focused.log"
check_junit "$OUT/s2_focused.xml" 128 2>&1 | tee "$OUT/s2_count.log"
"$PY" -m pytest -q scripts/tests --junitxml="$OUT/full_regression.xml" 2>&1 | tee "$OUT/full_regression.log"
check_junit "$OUT/full_regression.xml" 2531 2>&1 | tee "$OUT/full_count.log"
