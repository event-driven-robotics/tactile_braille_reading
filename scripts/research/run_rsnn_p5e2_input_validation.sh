#!/usr/bin/env bash
# P5e.2 exact-first validation, no timing campaign.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [[ $# != 2 || "$1" != "--trusted-encoded" || ! -f "$2" ]]; then
    echo "Usage: $0 --trusted-encoded PATH" >&2
    exit 2
fi
ENCODED="$(realpath "$2")"
BASE="$ROOT/results/rsnn_performance/p5/p5e2_inputs"
mkdir -p "$BASE"
OUT="$(mktemp -d "$BASE/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
PROBE="$ROOT/scripts/research/rsnn_p5e2_input_probe.py"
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
lines=["# P5e.2 exact-first expanded input reuse","",
       "Result: "+("READY_FOR_REVIEW" if rc==0 else "FAILED"),
       "Exit status: "+str(rc),
       "Two-update allocation diagnostic; no timing campaign or clean whole-training peak claim.",""]
comparison=out/"comparison.json"
if comparison.exists():
    d=json.loads(comparison.read_text())
    lines += ["Comparison status: "+d["status"],
              "Targeted: "+str(d.get("targeted_tests")),
              "W1 exact configurations: "+str(sum(len(x) for x in d["W1"].values())),
              "W2: "+str({k:r.get("exact") for k,r in d["W2"].items()}),""]
    if "frenkel_c2" in d["W2"]:
        r=d["W2"]["frenkel_c2"]
        lines += ["","| Role | Batch | Expansion calls | Prior tiles at forward entry | Tiles at optimizer | Forward peak MiB | Batch-scope peak MiB |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for role,arm in r["arms"].items():
            for batch in arm["batches"]:
                forward=next(p for p in batch["phases"] if p["name"]=="forward")
                lines.append(f"| {role} | {batch['index']} | {len(batch['expansions'])} | "
                             f"{batch['prior_tiles_live_at_forward_entry']} | {batch['tiles_live_at_optimizer']} | "
                             f"{forward['exit']['peak_allocated']/2**20:.3f} | {batch['peak_allocated']/2**20:.3f} |")
        lines+=["","Instrumented aggregate peak reduction: "+f"{100*r['instrumented_aggregate_reduction']:.3f}%"]
lines += ["","Disjoint phase peaks, not sums. Aggregate includes capture-affected scopes and inter-batch gaps.",
          "No full regression or extra timing campaign; review before confirmation/acceptance.",
          "Consult raw captures, JUnit XML, logs and source manifests."]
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
    scripts/tests/test_rsnn_p5e2_input_reuse.py 2>&1 | tee "$OUT/00_syntax.log"
poetry run python - "$OUT" <<'PY' 2>&1 | tee "$OUT/00_preflight.log"
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/"scripts/research"))
import rsnn_p5e2_input_probe as probe
import torch
if not torch.cuda.is_available():
    raise RuntimeError("CUDA required for complete validation; no fallback")
probe.p4.save(Path(sys.argv[1])/"preflight.json",probe.source())
PY
poetry run python -m pytest scripts/tests/test_rsnn_p5e2_input_reuse.py -ra -q \
    --junitxml="$OUT/targeted.xml" 2>&1 | tee "$OUT/01_targeted.log"
poetry run python "$PROBE" --trusted-encoded "$ENCODED" --output "$OUT/comparison.json" \
    2>&1 | tee "$OUT/02_exact_replay.log"
poetry run python - "$OUT" <<'PY' 2>&1 | tee "$OUT/03_exact_gate.log"
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/"scripts/research"))
import rsnn_p5e2_input_probe as probe
out=Path(sys.argv[1])
d=json.loads((out/"comparison.json").read_text())
if (d["status"]!="COMPLETE" or d["disposition"]!="MEMORY_DIAGNOSTIC_READY_FOR_REVIEW"
    or set(d["W1"])!={"cpu","cuda:0"}
    or any(set(rows)!=set(probe.cases()) or not all(r["exact"] for r in rows.values()) for rows in d["W1"].values())
    or not d["W2"]["frenkel_c2"]["exact"] or d["W2"]["frenkel_c2"]["updates"]!=4):
    raise AssertionError("Exact replay or diagnostic gate incomplete")
probe.p4.require_exact(json.loads((out/"preflight.json").read_text()),probe.source())
print("Exact and source gates passed. Review memory diagnostic before further runs.")
PY
echo "P5e.2 diagnostic complete; no full regression or acceptance yet."
