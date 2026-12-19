#!/usr/bin/env bash
# M5a only: six fresh-process arms; all science against accepted M4b archive.
set -euo pipefail
export LC_ALL=C MPLBACKEND=Agg
umask 077
cd "$(git rev-parse --show-toplevel)"
BASE=64ebb7a1ced1fdc20a89d13c3dd2ed28ca9d8020
AUDIT=c0d22c6787e66f711d472fea398603f9310a5cb0
PRE_M4B=914338dd5909836ffc747d62aff59e14c50e2e60
PY="$HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
ACCEPTED="${1:-$HOME/code/tactile_braille_reading_m4b/results/rsnn_memory_m4b/validation_20261219T082808Z_JfXRPk.zip}"
test "$#" -le 1
test -x "$PY"
for cmd in git mktemp zip sha256sum; do command -v "$cmd" >/dev/null; done
test "$(git rev-parse "$BASE^{tree}")" = 177a56125fbb66cef478bae6f0a34d1a1df23cf6
test "$(git rev-parse "$AUDIT^{tree}")" = 753dc3b31ee49a8e6deb6e2a4019c51f9b739509
git merge-base --is-ancestor "$AUDIT" HEAD
git merge-base --is-ancestor "$BASE" HEAD
test -z "$(git status --porcelain --untracked-files=all)"
ROOT="$PWD/results/rsnn_memory_m5a"
git check-ignore -q "$ROOT/probe"
mkdir -p "$ROOT"
OUT="$(mktemp -d "$ROOT/localization_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
ARCHIVE="$OUT.zip"
finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    (cd "$OUT" && shopt -s nullglob && files=(./*.txt ./*.log ./*.py ./*.json) && sha256sum "${files[@]}" > SHA256SUMS && zip -q "$ARCHIVE" "${files[@]}" SHA256SUMS && zip -T "$ARCHIVE") || exit 1
    sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
    printf '\nEvidence archive: %s\n' "$ARCHIVE"
    exit "$rc"
}
trap finish EXIT
git show -s --format='%H%n%T%n%s' HEAD > "$OUT/candidate_identity.txt"
git show -s --format='%H%n%T%n%s' "$BASE" > "$OUT/baseline_identity.txt"
git show -s --format='%H%n%T%n%s' "$AUDIT" > "$OUT/audit_identity.txt"
git show -s --format='%H%n%T%n%s' "$PRE_M4B" > "$OUT/pre_m4b_identity.txt"
git diff --name-status "$BASE" HEAD > "$OUT/delta.txt"
git diff --name-status "$AUDIT" HEAD > "$OUT/audit_delta.txt"
"$PY" - "$BASE" "$AUDIT" <<'PYCODE' 2>&1 | tee "$OUT/scope.log"
import subprocess,sys
def delta(base):
    return {tuple(r.split("\t")) for r in subprocess.check_output(
        ["git","diff","--name-status",base,"HEAD"],text=True).splitlines()}
files={"docs/rsnn_memory_m5a_localization.md",
       "scripts/research/rsnn_memory_m5a_insertions.json",
       "scripts/research/rsnn_memory_m5a_probe.py",
       "scripts/research/rsnn_memory_m5a_summary.py",
       "scripts/research/run_rsnn_memory_m5a_localization.sh"}
assert delta(sys.argv[2])=={("A",p) for p in files}
assert delta(sys.argv[1])=={("A",p) for p in files|{"docs/rsnn_memory_m5_performance_audit.md"}}
print("PASS research-only additions; all integrated files and accepted audit unchanged")
PYCODE
git show "$BASE:utils/neuron_models.py" > "$OUT/neuron_models.py"
git show "$BASE:utils/train_snn.py" > "$OUT/train_snn.py"
git show "$BASE:utils/snn.py" > "$OUT/snn.py"
git show "$BASE:utils/rsnn_integrity.py" > "$OUT/rsnn_integrity.py"
git show "$PRE_M4B:utils/train_snn.py" > "$OUT/baseline_m4b_train_snn.py"
test "$(git hash-object "$OUT/neuron_models.py")" = be5c748572667f05556f48416232e8c7a7354b9c
test "$(git hash-object "$OUT/train_snn.py")" = 77291cea62f5529f720bc767f6ec2428217d67c7
test "$(git hash-object "$OUT/snn.py")" = e1440d40243cff8b8679a67ff3ee573203cebd68
test "$(git hash-object "$OUT/rsnn_integrity.py")" = 600aed2f03fa5a0aad5cd772268a26ac7b6d837d
test "$(git hash-object "$OUT/baseline_m4b_train_snn.py")" = d45488ee265915cdbcfc3d9f29d50f4a66419163
for p in neuron_models train_snn snn rsnn_integrity; do
    cmp "$OUT/$p.py" "utils/$p.py"
done
test -r "$ACCEPTED"
"$PY" -m scripts.research.rsnn_memory_m5a_summary --out "$OUT" --accepted-archive "$ACCEPTED" 2>&1 | tee "$OUT/accepted_archive.log"
printf '%s\n' "$PY" > "$OUT/environment.txt"
"$PY" -m pip freeze >> "$OUT/environment.txt"
"$PY" -m pip check 2>&1 | tee "$OUT/pip_check.log"
"$PY" -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert sys.version_info[:3] == (3,11,15); assert torch.__version__ == "2.13.0+cu130"; assert torch.version.cuda == "13.0"; assert torch.cuda.is_available(); p=torch.cuda.get_device_properties(0); print(p); assert "RTX 3070" in p.name' 2>&1 | tee "$OUT/runtime.log"
bash -n scripts/research/run_rsnn_memory_m5a_localization.sh
"$PY" -c 'from pathlib import Path; [compile(Path(p).read_bytes(),p,"exec") for p in ("scripts/research/rsnn_memory_m5a_probe.py","scripts/research/rsnn_memory_m5a_summary.py")]; print("PASS research Python compile")' 2>&1 | tee "$OUT/compile.log"
"$PY" -m scripts.research.rsnn_memory_m5a_probe --protocol static --reference-dir "$OUT" 2>&1 | tee "$OUT/static.log"
# One per mode/protocol, no optimized candidate or extra repeat.
for protocol in lightweight memory profile; do
    for mode in bellec frenkel; do
        if [[ "$protocol" == lightweight ]]; then
            "$PY" -m scripts.research.rsnn_memory_m4b_timing --protocol lightweight --mode "$mode" --arm candidate --reference "$OUT/baseline_m4b_train_snn.py" --out "$OUT/${protocol}_${mode}.json" 2>&1 | tee "$OUT/${protocol}_${mode}.log"
        else
            "$PY" -m scripts.research.rsnn_memory_m5a_probe --protocol "$protocol" --mode "$mode" --reference-dir "$OUT" --out "$OUT/${protocol}_${mode}.json" 2>&1 | tee "$OUT/${protocol}_${mode}.log"
        fi
        "$PY" -m scripts.research.rsnn_memory_m5a_summary --out "$OUT" --protocol "$protocol" --mode "$mode" 2>&1 | tee "$OUT/check_${protocol}_${mode}.log"
    done
done
"$PY" -m scripts.research.rsnn_memory_m5a_summary --out "$OUT" --final 2>&1 | tee "$OUT/summary.log"
