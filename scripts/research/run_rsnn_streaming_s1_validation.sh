#!/usr/bin/env bash
# Execute only after explicit authorization, in the clean S1 worktree.
set -euo pipefail
export LC_ALL=C MPLBACKEND=Agg
umask 077
cd "$(git rev-parse --show-toplevel)"
BASE=8399ade0d3d003c6725fddbf8401756081274f1d
PY="$HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
test -x "$PY"
for cmd in git mktemp zip sha256sum; do command -v "$cmd" >/dev/null; done
test "$(git rev-parse "$BASE^{tree}")" = 20e2c9d2831f580f8df43f53b3bbaa5e3a94ecf9
test -z "$(git status --porcelain --untracked-files=all)"
ROOT="$PWD/results/rsnn_streaming_s1"
git check-ignore -q "$ROOT/probe"
mkdir -p "$ROOT"
OUT="$(mktemp -d "$ROOT/validation_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
ARCHIVE="$OUT.zip"
finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    (cd "$OUT" && shopt -s nullglob && files=(./*.txt ./*.log ./*.py) && sha256sum "${files[@]}" > SHA256SUMS && zip -q "$ARCHIVE" "${files[@]}" SHA256SUMS && zip -T "$ARCHIVE") || exit 1
    sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
    printf '\nEvidence archive: %s\n' "$ARCHIVE"
    exit "$rc"
}
trap finish EXIT
git show -s --format='%H%n%T%n%s' HEAD > "$OUT/candidate_identity.txt"
git show -s --format='%H%n%T%n%s' "$BASE" > "$OUT/baseline_identity.txt"
git show "$BASE:utils/train_snn.py" > "$OUT/baseline_train_snn.py"
git diff --stat "$BASE" HEAD > "$OUT/delta.txt"
printf '%s\n' "$PY" > "$OUT/environment.txt"
"$PY" -m pip freeze >> "$OUT/environment.txt"
"$PY" -m pip check 2>&1 | tee "$OUT/pip_check.log"
"$PY" -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert sys.version_info[:3] == (3,11,15); assert torch.__version__ == "2.13.0+cu130"; assert torch.version.cuda == "13.0"; assert torch.cuda.is_available(); print(torch.cuda.get_device_properties(0))' 2>&1 | tee "$OUT/runtime.log"
bash -n scripts/research/run_rsnn_streaming_s1_validation.sh
"$PY" scripts/research/rsnn_streaming_s1_static.py 2>&1 | tee "$OUT/static.log"
export RSNN_S1_BASELINE="$OUT/baseline_train_snn.py"
"$PY" -m pytest -q scripts/tests/test_rsnn_streaming_s1.py 2>&1 | tee "$OUT/s1_focused.log"
"$PY" -m pytest -q scripts/tests 2>&1 | tee "$OUT/full_regression.log"
