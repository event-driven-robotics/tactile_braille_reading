#!/usr/bin/env bash
# M5b feasibility only. Exactness first, then 12 isolated fresh processes.
set -euo pipefail
export LC_ALL=C MPLBACKEND=Agg
umask 077
cd "$(git rev-parse --show-toplevel)"
BASE=4e9406bb5e17bfab18d62af45373f89a92651385
PROPOSAL=aa7c549505bea10dffd693bba8a9fac4303830d1
PY="$HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
test -x "$PY"
for cmd in git mktemp zip sha256sum; do command -v "$cmd" >/dev/null; done
test "$(git rev-parse "$BASE^{tree}")" = 3bdf33cedc3e7b58cb0df508a9303f7f1226edff
test "$(git rev-parse "$PROPOSAL^{tree}")" = f28ca38d12f07a44efcab4b5d7164f47f06d18fa
git merge-base --is-ancestor "$PROPOSAL" HEAD
git merge-base --is-ancestor "$BASE" HEAD
test -z "$(git status --porcelain --untracked-files=all)"
ROOT="$PWD/results/rsnn_memory_m5b"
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
git show -s --format='%H%n%T%n%s' "$PROPOSAL" > "$OUT/proposal_identity.txt"
git diff --name-status "$BASE" HEAD > "$OUT/delta.txt"
git ls-tree -r HEAD -- docs/rsnn_memory_m5b_integrity_feasibility.md docs/rsnn_memory_m5b_protocol.md scripts/research/rsnn_memory_m5b_core.py scripts/research/rsnn_memory_m5b_correctness.py scripts/research/rsnn_memory_m5b_bench.py scripts/research/rsnn_memory_m5b_summary.py scripts/research/run_rsnn_memory_m5b_feasibility.sh > "$OUT/research_blobs.txt"
"$PY" - "$BASE" "$PROPOSAL" <<'PYCODE' 2>&1 | tee "$OUT/scope.log"
import subprocess,sys
def delta(base):
    return {tuple(r.split("\t")) for r in subprocess.check_output(
        ["git","diff","--name-status",base,"HEAD"],text=True).splitlines()}
proposal="docs/rsnn_memory_m5b_integrity_feasibility.md"
files={"docs/rsnn_memory_m5b_protocol.md",
       "scripts/research/rsnn_memory_m5b_core.py",
       "scripts/research/rsnn_memory_m5b_correctness.py",
       "scripts/research/rsnn_memory_m5b_bench.py",
       "scripts/research/rsnn_memory_m5b_summary.py",
       "scripts/research/run_rsnn_memory_m5b_feasibility.sh"}
assert delta(sys.argv[1])=={("A",p) for p in files|{proposal}}
assert delta(sys.argv[2])=={("A",p) for p in files}|{("M",proposal)}
print("PASS research-only additions; all integrated files unchanged")
PYCODE
git show "$BASE:utils/neuron_models.py" > "$OUT/neuron_models.py"
git show "$BASE:utils/train_snn.py" > "$OUT/train_snn.py"
git show "$BASE:utils/snn.py" > "$OUT/snn.py"
git show "$BASE:utils/rsnn_integrity.py" > "$OUT/rsnn_integrity.py"
test "$(git hash-object "$OUT/neuron_models.py")" = be5c748572667f05556f48416232e8c7a7354b9c
test "$(git hash-object "$OUT/train_snn.py")" = 77291cea62f5529f720bc767f6ec2428217d67c7
test "$(git hash-object "$OUT/snn.py")" = e1440d40243cff8b8679a67ff3ee573203cebd68
test "$(git hash-object "$OUT/rsnn_integrity.py")" = 600aed2f03fa5a0aad5cd772268a26ac7b6d837d
for p in neuron_models train_snn snn rsnn_integrity; do
    cmp "$OUT/$p.py" "utils/$p.py"
done
printf '%s\n' "$PY" > "$OUT/environment.txt"
"$PY" -m pip freeze >> "$OUT/environment.txt"
"$PY" -m pip check 2>&1 | tee "$OUT/pip_check.log"
"$PY" -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert sys.version_info[:3] == (3,11,15); assert torch.__version__ == "2.13.0+cu130"; assert torch.version.cuda == "13.0"; assert torch.cuda.is_available(); p=torch.cuda.get_device_properties(0); print(p); assert "RTX 3070" in p.name; assert torch.profiler.ProfilerActivity.CPU in torch.profiler.supported_activities(); assert torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities()' 2>&1 | tee "$OUT/runtime.log"
bash -n scripts/research/run_rsnn_memory_m5b_feasibility.sh
"$PY" - "$OUT" <<'PYCODE' 2>&1 | tee "$OUT/static.log"
from pathlib import Path
import sys,textwrap
from scripts.research import rsnn_memory_m5b_core as core
out=Path(sys.argv[1])
for p in sorted(Path("scripts/research").glob("rsnn_memory_m5b_*.py")):
    compile(p.read_bytes(),str(p),"exec")
    print("PASS Python compile",p)
ref=out/"neuron_models.py"
core.static(ref)
for arm in core.ARMS:
    (out/f"native_{arm}.py").write_text(textwrap.dedent(core.native_source(ref,arm)))
    for protocol in ("test","memory","lightweight","profile"):
        (out/f"isolated_{arm}_{protocol}.py").write_text(core.local_source(arm,protocol))
print("PASS exact immutable source, reversible candidates and generated source exports")
PYCODE
"$PY" -m scripts.research.rsnn_memory_m5b_correctness --reference "$OUT/neuron_models.py" --out "$OUT/correctness.jsonl" 2>&1 | tee "$OUT/correctness.log"
"$PY" -m scripts.research.rsnn_memory_m5b_summary --out "$OUT" --tests-only 2>&1 | tee "$OUT/check_correctness.log"

run_arm() {
    local protocol="$1" arm="$2" round="$3" name
    name="${protocol}_${arm}"
    if [[ "$protocol" == lightweight ]]; then name="${name}_round${round}"; fi
    printf '%s %s %s\n' "$protocol" "$arm" "$round" >> "$OUT/execution_order.txt"
    "$PY" -m scripts.research.rsnn_memory_m5b_bench --reference "$OUT/neuron_models.py" --protocol "$protocol" --arm "$arm" --round "$round" --out "$OUT/$name.json" 2>&1 | tee "$OUT/$name.log"
    "$PY" -m scripts.research.rsnn_memory_m5b_summary --out "$OUT" --protocol "$protocol" --arm "$arm" --round "$round" 2>&1 | tee "$OUT/check_$name.log"
}
for arm in R S A; do run_arm memory "$arm" 0; done
for arm in R S A; do run_arm lightweight "$arm" 1; done
for arm in A S R; do run_arm lightweight "$arm" 2; done
for arm in R S A; do run_arm profile "$arm" 0; done
"$PY" -m scripts.research.rsnn_memory_m5b_summary --out "$OUT" --final 2>&1 | tee "$OUT/summary.log"
test -z "$(git status --porcelain --untracked-files=all)"
