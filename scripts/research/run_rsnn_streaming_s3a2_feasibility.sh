#!/usr/bin/env bash
# S3a.2 only: initial seven cases, conditional single-size expansion.
set -euo pipefail
export LC_ALL=C MPLBACKEND=Agg
umask 077
cd "$(git rev-parse --show-toplevel)"
BASE=91858600f7addf0ab1698cc34a5de5ced303b75a
TREE=1636682216bc5c0a0385d3c2665a15eb5a7ac4ce
PARENT=c904f2fe079b1ff1e98a7d9bb4f880970a3b9b26
PY="$HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
test -x "$PY"
for cmd in git mktemp zip sha256sum; do command -v "$cmd" >/dev/null; done
test "$(git rev-parse "$BASE^{tree}")" = "$TREE"
test "$(git rev-parse "$PARENT^{tree}")" = 35064c22207d063f54bab6d158f3f98c1677ab2a
git merge-base --is-ancestor "$PARENT" HEAD
test -z "$(git status --porcelain --untracked-files=all)"
expected="$(printf 'A\t%s\n' docs/rsnn_streaming_s3a2_feasibility.md scripts/research/rsnn_streaming_s3a2_probe.py scripts/research/run_rsnn_streaming_s3a2_feasibility.sh)"
test "$(git diff --name-status "$PARENT" HEAD)" = "$expected"
test "$(git hash-object utils/neuron_models.py)" = a390ba10ea0a60e4c9fdcf77c729c76165598033
test "$(git hash-object utils/snn.py)" = 380f4d1b212a80457226cbcefe226643bae92ee3
test "$(git hash-object scripts/research/rsnn_streaming_s3ab_probe.py)" = d67feca2a8f498ff9f36cd6928f84f1facb913b4
ROOT="$PWD/results/rsnn_streaming_s3a2"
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
git show -s --format='%H%n%T%n%s' "$PARENT" > "$OUT/prior_acceptance_identity.txt"
git diff --name-status "$PARENT" HEAD > "$OUT/delta.txt"
printf '%s\n' "$PY" > "$OUT/environment.txt"
"$PY" -m pip freeze >> "$OUT/environment.txt"
"$PY" -m pip check 2>&1 | tee "$OUT/pip_check.log"
"$PY" -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert sys.version_info[:3] == (3,11,15); assert torch.__version__ == "2.13.0+cu130"; assert torch.version.cuda == "13.0"; assert torch.cuda.is_available(); print(torch.cuda.get_device_properties(0))' 2>&1 | tee "$OUT/runtime.log"
bash -n scripts/research/run_rsnn_streaming_s3a2_feasibility.sh
"$PY" -c 'from pathlib import Path; p=Path("scripts/research/rsnn_streaming_s3a2_probe.py"); compile(p.read_bytes(),str(p),"exec"); print("PASS static Python compile and pinned source allowlist")' 2>&1 | tee "$OUT/static.log"
set +e
"$PY" -m scripts.research.rsnn_streaming_s3a2_probe --out "$OUT" 2>&1 | tee "$OUT/probe.log"
statuses=("${PIPESTATUS[@]}")
set -e
test "${statuses[1]}" -eq 0
rc="${statuses[0]}"
if [[ "$rc" == 0 || "$rc" == 2 || "$rc" == 3 ]]; then
    "$PY" - "$OUT" "$rc" <<'PYCODE'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
s=json.loads((p/"summary.json").read_text())
def rows(name):
    return [json.loads(line) for line in (p/(name+".jsonl")).read_text().splitlines()]
r=rows("chunked")
repro=rows("reproduction")
cases=rows("cases")
initial=[x for x in r if x["phase"]=="initial"]
expanded=[x for x in r if x["phase"]=="expansion"]
assert len(initial)==s["initial_comparisons"]==42
assert len(repro)==len({x["case"] for x in repro})==7
assert s["reproductions"]==sum(x["reproduced"] for x in repro)
assert {x["case"] for x in repro}=={x["case"] for x in initial}
assert len({(x["case"],x["K"],x["layout"]) for x in r})==len(r)
assert len(cases)==len({x["case"] for x in cases})==7+(29 if expanded else 0)
assert len(expanded)==s["expanded_comparisons"]==(58 if s["selected_for_expansion"] is not None else 0)
assert sum(x["genuine_chunking"] for x in initial)==22
assert sum(x["final_partial"] for x in initial)==6
for K in (8,32,64):
    a=[x for x in initial if x["K"]==K]
    assert len(a)==14
    assert {x["layout"] for x in a}=={"emitted_stack","history_slice"}
    assert sum(x["genuine_chunking"] for x in a)==(10 if K in (8,32) else 2)
    assert sum(x["final_partial"] for x in a)==2
if expanded:
    assert s["selected_for_expansion"] in (8,32) and s["reproductions"]==7
    assert all(x["K"]==s["selected_for_expansion"] for x in expanded)
    assert all(x["exact"] for x in initial if x["K"]==s["selected_for_expansion"])
    assert sum(x["case"].split("/")[-1].startswith("synthetic_cancellation_T") and x["final_partial"]
               for x in expanded)==8
assert s["exact_candidate_for_review"]==bool(expanded and all(x["exact"] for x in expanded))
assert int(sys.argv[2])==(3 if s["reproductions"]!=7 else (0 if s["exact_candidate_for_review"] else 2))
print("Complete bounded feasibility matrix; review required before implementation.")
PYCODE
fi
exit "$rc"
