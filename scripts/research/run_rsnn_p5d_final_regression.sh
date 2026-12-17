#!/usr/bin/env bash
# P5d retention: one full W0 suite, no real-data benchmark or timing campaign.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
if [[ $# != 0 ]]; then
    echo "Usage: $0 (no arguments; regression only)" >&2
    exit 2
fi
BASE="$ROOT/results/rsnn_performance/p5/p5d_history"
mkdir -p "$BASE/final_regression"
OUT="$(mktemp -d "$BASE/final_regression/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
finish() {
    rc=$?
    trap - EXIT INT TERM
    set +e
    git rev-parse HEAD > "$OUT/commit_end.txt" || rc=1
    git status --porcelain --untracked-files=all > "$OUT/git_status_end.txt" || rc=1
    if ! cmp -s "$OUT/commit.txt" "$OUT/commit_end.txt" ||
       [[ -s "$OUT/git_status_end.txt" ]]; then
        echo "Source changed or checkout dirty at exit" >&2
        rc=1
    fi
    # A pass must have a successful preflight and validated JUnit result.
    if [[ "$rc" == 0 && (! -f "$OUT/preflight.json" || ! -f "$OUT/junit_counts.json") ]]; then
        rc=1
    fi
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    poetry run python - "$OUT" <<'PY' > "$OUT/report_generation.log" 2>&1
import json
from pathlib import Path
import sys
out=Path(sys.argv[1])
rc=int((out/"exit_status.txt").read_text())
counts_path=out/"junit_counts.json"
lines=["# P5d final regression (W0 only)","",
       "Result: "+("READY_FOR_REVIEW" if rc==0 else "FAILED"),"",
       "Exit status: "+str(rc),
       "Production candidate: 9e2961f1f86d21d337484a7c7b495a4bd90a561a",
       "Expected tests: 1833 (CPU and CUDA, zero failures/errors/skips)",
       "Prior evidence: preflight.json; actual test evidence: full.xml and 01_full_suite.log."]
if counts_path.exists():
    counts=json.loads(counts_path.read_text())
    lines.extend(["","| JUnit count | Value |","|---|---:|"]+
                 [f"| {k} | {v} |" for k,v in counts.items()])
lines += ["","Retention rationale: 19.81% measured local hidden-phase peak reduction.",
          "Original whole-training memory screen remains NO_CLEAR_BENEFIT.",
          "CPU timing non-regression explicitly unverified; no timing campaign or new W1/W2 experiment.",
          "No real encoded dataset used by this runner. Review archive before formal closure or P5e."]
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
poetry run python - "$OUT" <<'PY' 2>&1 | tee "$OUT/00_preflight.log"
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root=Path.cwd()
out=Path(sys.argv[1])
base=root/"results/rsnn_performance/p5/p5d_history"
candidate="9e2961f1f86d21d337484a7c7b495a4bd90a561a"
screen_head="7bd0435d8b376132107bf5077a0852cd30b63007"
def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()
def require(ok,message):
    if not ok:
        raise RuntimeError(message)
def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
require(git("branch","--show-current")=="research/rsnn-performance","Wrong branch")
require(not git("status","--porcelain","--untracked-files=all"),"Clean checkout required")
require(not git("diff","--name-only",candidate,"HEAD","--","utils","poetry.lock"),
        "Production or dependency lock differs from P5d pin")
allowed={"scripts/research/rsnn_p5d_phase_memory_probe.py",
         "scripts/research/run_rsnn_p5d_phase_memory.sh",
         "scripts/research/run_rsnn_p5d_final_regression.sh"}
changed=git("diff","--name-only",screen_head,"HEAD").splitlines()
require(all(p in allowed or (p.endswith(".md") and
        (p.startswith("docs/") or "/" not in p)) for p in changed),
        "Unexpected changes after screened checkout: "+str(changed))
reports={
    "screen":(base/"run_20261216_164040_1sRrXz/comparison.json",
              "27c85e1109c518b1c4640c450c76f900aa20028fb89b2f8820e8294e85c9e3e2"),
    "phase":(base/"phase_memory/run_20261216_165331_BXtHLd/memory.json",
             "b261da2b9cc1fc1092ebd9b05480aad8260e729b903952f2a091ea76bb1a549e")}
records={}
for name,(path,digest) in reports.items():
    require(path.is_file() and sha(path)==digest,"Missing or changed reviewed "+name+" report")
    records[name]=json.loads(path.read_text())
    require(records[name]["status"]=="COMPLETE","Incomplete historical "+name)
screen,phase=records["screen"],records["phase"]
require(screen["disposition"]=="NO_CLEAR_BENEFIT","Unexpected original screen disposition")
require(screen["source"]["candidate"]==candidate,"Screen candidate mismatch")
require(phase["source"]["pins"]["candidate"]==candidate,"Phase candidate mismatch")
require(phase["exact_pair"] and set(phase["arms"])=={"p5c","candidate"}
        and all(r["exact_historical"] for r in phase["arms"].values()),
        "Missing exact phase replay")
require(phase["screen_report_sha256"]==reports["screen"][1],"Phase not linked to screen")
require(screen["targeted_tests"]==dict(tests=116,failures=0,errors=0,skipped=0),
        "Targeted JUnit not complete")
for path,digest in screen["source"]["production_sha256"].items():
    require(sha(root/path)==digest,"Changed production module: "+path)
require(sha(root/"poetry.lock")==screen["source"]["lock_sha256"],"Changed lock")
require(sha(root/"scripts/tests/test_rsnn_p5d_synaptic_history.py")==
        screen["source"]["targeted_test_sha256"],"Changed targeted tests")
sys.path.insert(0,str(root/"scripts/research"))
import rsnn_p4_reference_probe as p4
p4.load_modules()
p4.configure()
require(p4.torch.cuda.is_available(),"CUDA required for complete 1833-test gate; no fallback")
manifest=dict(head=git("rev-parse","HEAD"),candidate=candidate,screen_head=screen_head,
              source_changes=changed,production_sha256=screen["source"]["production_sha256"],
              lock_sha256=screen["source"]["lock_sha256"],
              targeted_test_sha256=screen["source"]["targeted_test_sha256"],
              runner_sha256=sha(root/"scripts/research/run_rsnn_p5d_final_regression.sh"),
              prior_reports={k:dict(path=str(p),sha256=h) for k,(p,h) in reports.items()},
              environment=p4.environment(),expected_tests=1833,
              retention="local_memory_benefit_only",cpu_timing="not_verified_by_approval")
(out/"preflight.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
print("Preflight passed: pinned source, original screen and exact phase evidence, CUDA available.")
PY
poetry run python -m pytest scripts/tests -ra -q --junitxml="$OUT/full.xml" \
    2>&1 | tee "$OUT/01_full_suite.log"
poetry run python - "$OUT" <<'PY' 2>&1 | tee "$OUT/02_junit_gate.log"
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
out=Path(sys.argv[1])
r=ET.parse(out/"full.xml").getroot()
s=[r] if r.tag=="testsuite" else r.findall("testsuite")
counts={k:sum(int(x.get(k,0)) for x in s) for k in ("tests","failures","errors","skipped")}
(out/"junit_counts.json").write_text(json.dumps(counts,indent=2)+"\n")
if counts!=dict(tests=1833,failures=0,errors=0,skipped=0):
    raise AssertionError("Full regression gate failed: "+str(counts))
print("Full regression gate passed: 1833/1833, no failures/errors/skips.")
PY
echo "W0 complete; review evidence before P5d closure."
