#!/usr/bin/env bash
# P5e.1 exact-first validation, no timing campaign.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [[ $# != 2 || "$1" != "--trusted-encoded" || ! -f "$2" ]]; then
    echo "Usage: $0 --trusted-encoded PATH" >&2
    exit 2
fi
ENCODED="$(realpath "$2")"
BASE="$ROOT/results/rsnn_performance/p5/p5e1_weights"
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
PROBE="$ROOT/scripts/research/rsnn_p5e1_weight_probe.py"
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
finish() {
    rc=$?
    trap - EXIT INT TERM
    set +e
    git rev-parse HEAD > "$OUT/commit_end.txt" || rc=1
    git status --porcelain --untracked-files=all > "$OUT/git_status_end.txt" || rc=1
    if ! cmp -s "$OUT/commit.txt" "$OUT/commit_end.txt" || [[ -s "$OUT/git_status_end.txt" ]]; then
        rc=1
    fi
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    poetry run python - "$OUT" <<'PY' > "$OUT/report_generation.log" 2>&1
import json
from pathlib import Path
import sys
out=Path(sys.argv[1])
rc=int((out/"exit_status.txt").read_text())
lines=["# P5e.1 exact-first mathematical weight reuse","",
       "Result: "+("READY_FOR_REVIEW" if rc==0 else "FAILED"),
       "Exit status: "+str(rc),
       "No timing campaign or speed/peak benefit claim.",""]
comparison=out/"comparison.json"
if comparison.exists():
    d=json.loads(comparison.read_text())
    lines += ["Comparison status: "+d["status"],
              "Targeted: "+str(d.get("targeted_tests")),
              "W1 exact configurations: "+str(sum(len(x) for x in d["W1"].values())),
              "W2: "+str({k:r.get("exact") for k,r in d["W2"].items()}),""]
counts=out/"full_counts.json"
if counts.exists():
    lines += ["Full regression: "+str(json.loads(counts.read_text()))]
lines += ["","Consult raw captures, JUnit XML, logs and source manifests.",
          "P5e.2 expanded input reuse remains separate; review evidence before acceptance."]
(out/"report.md").write_text("\n".join(lines)+"\n")
PY
    report_rc=$?
    if [[ "$report_rc" != 0 && "$rc" == 0 ]]; then
        rc=$report_rc
        printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    fi
    (cd "$OUT" && zip -q -r "$OUT.zip" .)
    zip_rc=$?
    if [[ "$zip_rc" == 0 ]]; then
        sha256sum "$OUT.zip" > "$OUT.zip.sha256"
        echo "Evidence archive: $OUT.zip"
    elif [[ "$rc" == 0 ]]; then
        rc=$zip_rc
        printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    fi
    echo "Exit status: $rc"
    echo "Permanent evidence: $OUT"
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Permanent evidence: $OUT"
git rev-parse HEAD > "$OUT/commit.txt"
git status --porcelain --untracked-files=all > "$OUT/git_status.txt"
(
    poetry --version
    poetry run python --version
    nvidia-smi
) 2>&1 | tee "$OUT/environment.txt"
poetry run python -m py_compile "$PROBE" utils/snn.py utils/train_snn.py \
    scripts/tests/test_rsnn_p5e1_weight_reuse.py 2>&1 | tee "$OUT/00_syntax.log"
poetry run python - "$OUT" <<'PY' 2>&1 | tee "$OUT/00_preflight.log"
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/"scripts/research"))
import rsnn_p5e1_weight_probe as probe
import torch
if not torch.cuda.is_available():
    raise RuntimeError("CUDA required for complete validation; no fallback")
probe.p4.save(Path(sys.argv[1])/"preflight.json",probe.source())
PY
poetry run python -m pytest scripts/tests/test_rsnn_p5e1_weight_reuse.py -ra -q \
    --junitxml="$OUT/targeted.xml" 2>&1 | tee "$OUT/01_targeted.log"
poetry run python "$PROBE" --trusted-encoded "$ENCODED" --output "$OUT/comparison.json" \
    2>&1 | tee "$OUT/02_exact_replay.log"
poetry run python - "$OUT" <<'PY' 2>&1 | tee "$OUT/03_exact_gate.log"
import json
from pathlib import Path
import sys
out=Path(sys.argv[1])
d=json.loads((out/"comparison.json").read_text())
if (d["status"]!="COMPLETE" or d["disposition"]!="EXACT_REPLAY_READY_FOR_FULL_REGRESSION"
    or set(d["W1"])!={"cpu","cuda:0"}
    or any(len(rows)!=14 or not all(r["exact"] for r in rows.values()) for rows in d["W1"].values())
    or not d["W2"]["frenkel"]["exact"]):
    raise AssertionError("Exact replay gate incomplete")
print("Exact replay gate passed; running full suite once.")
PY
poetry run python -m pytest scripts/tests -ra -q --junitxml="$OUT/full.xml" \
    2>&1 | tee "$OUT/04_full_suite.log"
poetry run python - "$OUT" <<'PY' 2>&1 | tee "$OUT/05_final_gate.log"
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/"scripts/research"))
import rsnn_p5e1_weight_probe as probe
out=Path(sys.argv[1])
counts=probe.a.junit_counts(out/"full.xml")
probe.p4.save(out/"full_counts.json",counts)
if counts!=dict(tests=probe.FULL,failures=0,errors=0,skipped=0):
    raise AssertionError("Full regression gate failed: "+str(counts))
probe.p4.require_exact(json.loads((out/"preflight.json").read_text()),probe.source())
print("Full regression and source gates passed:",counts)
PY
echo "P5e.1 validation complete; review evidence before acceptance."
