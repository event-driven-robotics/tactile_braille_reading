#!/usr/bin/env bash
# M3b static, exact cumulative regression, then four bounded memory arms.
set -euo pipefail
export LC_ALL=C MPLBACKEND=Agg
umask 077
cd "$(git rev-parse --show-toplevel)"
BASE=c8c9ec16d8d8b3a3521c116b2f4d35afd7b48637
M1B=89a6016a1388763a5d0e529775fc9e83cbf36ce6
M3A=fdc220c75520903a9e489fbe4778bb3a6b0b1efd
M2A=99ee952b299eef1e6d49642a4a6b1a32a3661ee8
M1=4b4b7f822baebb7f4de40c3204d72927a40bb72e
S1=8399ade0d3d003c6725fddbf8401756081274f1d
S2=3d744700818b87180de984a0be6a34cc0b9c9c57
PY="$HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
test -x "$PY"
for cmd in git mktemp zip sha256sum; do command -v "$cmd" >/dev/null; done
test "$(git rev-parse "$BASE^{tree}")" = 36d27326b70fc0dd620f1cd870ba76aa38f9e4e5
test "$(git rev-parse "$M1B^{tree}")" = 1b211284346f9d65f30290719d660c30ce3fa0ba
test "$(git rev-parse "$M3A^{tree}")" = e7699924b1e61f5e21f768dc8f139de1318ea0b7
test "$(git rev-parse "$M2A^{tree}")" = 88f9faf3aa506305b75c457f52c8ca5b3228643d
test "$(git rev-parse "$M1^{tree}")" = aa66488aa907ed12a09a8b654f034ebc1195f23a
test "$(git rev-parse "$S1^{tree}")" = 20e2c9d2831f580f8df43f53b3bbaa5e3a94ecf9
test "$(git rev-parse "$S2^{tree}")" = fb22e17ae9cb3a870499fb766a99c8dac47758d1
git merge-base --is-ancestor "$BASE" HEAD
test -z "$(git status --porcelain --untracked-files=all)"
ROOT="$PWD/results/rsnn_memory_m3b"
git check-ignore -q "$ROOT/probe"
mkdir -p "$ROOT"
OUT="$(mktemp -d "$ROOT/validation_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
ARCHIVE="$OUT.zip"
finish() {
    rc=$?
    trap - EXIT
    printf '%s\n' "$rc" > "$OUT/exit_status.txt"
    (cd "$OUT" && shopt -s nullglob && files=(./*.txt ./*.log ./*.py ./*.xml ./*.json) && sha256sum "${files[@]}" > SHA256SUMS && zip -q "$ARCHIVE" "${files[@]}" SHA256SUMS && zip -T "$ARCHIVE") || exit 1
    sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
    printf '\nEvidence archive: %s\n' "$ARCHIVE"
    exit "$rc"
}
trap finish EXIT
git show -s --format='%H%n%T%n%s' HEAD > "$OUT/candidate_identity.txt"
git show -s --format='%H%n%T%n%s' "$BASE" > "$OUT/baseline_identity.txt"
git show -s --format='%H%n%T%n%s' "$S1" > "$OUT/s1_baseline_identity.txt"
git show -s --format='%H%n%T%n%s' "$S2" > "$OUT/s2_baseline_identity.txt"
git show "$S1:utils/train_snn.py" > "$OUT/baseline_train_snn.py"
git show "$S2:utils/neuron_models.py" > "$OUT/baseline_neuron_models.py"
git show "$S2:utils/snn.py" > "$OUT/baseline_snn.py"
git show -s --format='%H%n%T%n%s' "$M1" > "$OUT/m1_baseline_identity.txt"
git show "$M1:utils/train_snn.py" > "$OUT/baseline_m1_train_snn.py"
git show -s --format='%H%n%T%n%s' "$M2A" > "$OUT/m2a_baseline_identity.txt"
git show "$M2A:utils/neuron_models.py" > "$OUT/baseline_m2a_neuron_models.py"
git show "$M2A:utils/snn.py" > "$OUT/baseline_m2a_snn.py"
git show -s --format='%H%n%T%n%s' "$M1B" > "$OUT/m1b_baseline_identity.txt"
git show -s --format='%H%n%T%n%s' "$M3A" > "$OUT/m3a_baseline_identity.txt"
git show "$M1B:utils/snn.py" > "$OUT/baseline_m1b_snn.py"
git show "$BASE:utils/snn.py" > "$OUT/baseline_m3b_snn.py"
git show "$BASE:utils/train_snn.py" > "$OUT/baseline_m3b_train_snn.py"
git show "$BASE:utils/rsnn_integrity.py" > "$OUT/baseline_m3b_rsnn_integrity.py"
test "$(git hash-object "$OUT/baseline_train_snn.py")" = c7ce2319108529041aff9affa52ce57083c924f0
test "$(git hash-object "$OUT/baseline_neuron_models.py")" = eb69f863221ff937ca9bcbb70b5c350ee37df642
test "$(git hash-object "$OUT/baseline_snn.py")" = 8743141870e4cc4dcf7d7314f04dab7455161ab1
test "$(git hash-object "$OUT/baseline_m1_train_snn.py")" = c3f126333a94f0992c3bd8934a02c485f3784ae0
test "$(git hash-object "$OUT/baseline_m2a_neuron_models.py")" = a390ba10ea0a60e4c9fdcf77c729c76165598033
test "$(git hash-object "$OUT/baseline_m2a_snn.py")" = 380f4d1b212a80457226cbcefe226643bae92ee3
test "$(git hash-object "$OUT/baseline_m1b_snn.py")" = 1e299a066cd811f267b681fddfd257783e53ed8a
test "$(git hash-object "$OUT/baseline_m3b_snn.py")" = dd11e3473a7c865ad58023500b90de16835f818a
test "$(git hash-object "$OUT/baseline_m3b_train_snn.py")" = b65cda49ef117c167b5a78b27a8fe27cd56c934d
test "$(git hash-object "$OUT/baseline_m3b_rsnn_integrity.py")" = 113c2b1566501abab919f841c3e8a606e26c3ba6
git diff --stat "$BASE" HEAD > "$OUT/delta.txt"
printf '%s\n' "$PY" > "$OUT/environment.txt"
"$PY" -m pip freeze >> "$OUT/environment.txt"
"$PY" -m pip check 2>&1 | tee "$OUT/pip_check.log"
"$PY" -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert sys.version_info[:3] == (3,11,15); assert torch.__version__ == "2.13.0+cu130"; assert torch.version.cuda == "13.0"; assert torch.cuda.is_available(); print(torch.cuda.get_device_properties(0))' 2>&1 | tee "$OUT/runtime.log"
bash -n scripts/research/run_rsnn_memory_m3b_validation.sh
"$PY" scripts/research/rsnn_memory_m3b_static.py 2>&1 | tee "$OUT/static.log"
export RSNN_S1_BASELINE="$OUT/baseline_train_snn.py"
export RSNN_S2_BASELINE_NEURON="$OUT/baseline_neuron_models.py"
export RSNN_S2_BASELINE_SNN="$OUT/baseline_snn.py"
export RSNN_M1_BASELINE="$OUT/baseline_m1_train_snn.py"
export RSNN_M2A_BASELINE_NEURON="$OUT/baseline_m2a_neuron_models.py"
export RSNN_M2A_BASELINE_SNN="$OUT/baseline_m2a_snn.py"
export RSNN_M1B_BASELINE_SNN="$OUT/baseline_m1b_snn.py"
export RSNN_M3B_BASELINE_SNN="$OUT/baseline_m3b_snn.py"
export RSNN_M3B_BASELINE_TRAIN_SNN="$OUT/baseline_m3b_train_snn.py"
export RSNN_M3B_BASELINE_RSNN_INTEGRITY="$OUT/baseline_m3b_rsnn_integrity.py"
check_junit() {
    "$PY" - "$1" "$2" <<'PYCODE'
import sys
import xml.etree.ElementTree as ET
cases=ET.parse(sys.argv[1]).getroot().findall(".//testcase")
expected=int(sys.argv[2])
bad=[c.attrib.get("name") for c in cases if any(c.find(t) is not None for t in ("failure","error","skipped"))]
assert len(cases)==expected and len({(c.attrib.get("classname"),c.attrib.get("name")) for c in cases})==expected and not bad,(len(cases),expected,bad)
print(f"Verified {expected}/{expected} passing tests, no failures or skips")
PYCODE
}
"$PY" -m pytest -q scripts/tests/test_rsnn_memory_m3b.py --junitxml="$OUT/m3b_focused.xml" 2>&1 | tee "$OUT/m3b_focused.log"
check_junit "$OUT/m3b_focused.xml" 130 2>&1 | tee "$OUT/m3b_count.log"
"$PY" -m pytest -q scripts/tests --junitxml="$OUT/full_regression.xml" 2>&1 | tee "$OUT/full_regression.log"
check_junit "$OUT/full_regression.xml" 2957 2>&1 | tee "$OUT/full_count.log"
for mode in bellec frenkel; do
    for arm in baseline candidate; do
        "$PY" -m scripts.research.rsnn_memory_m3b_probe --mode "$mode" --arm "$arm" --out "$OUT/memory_${mode}_${arm}.json" 2>&1 | tee "$OUT/memory_${mode}_${arm}.log"
    done
done
"$PY" - "$OUT" <<'PYCODE' | tee "$OUT/memory_summary.log"
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
summary={}
for mode in ("bellec","frenkel"):
    a,b=[json.loads((p/f"memory_{mode}_{arm}.json").read_text()) for arm in ("baseline","candidate")]
    assert a["scientific"]==b["scientific"],f"{mode}: memory-arm scientific mismatch"
    assert a["batches"][1]["prior_alive"]==b["batches"][1]["prior_alive"]==[False]*4
    assert len(a["batches"])==len(b["batches"])==2
    expected=["forward_entry","input_projection_checked","hidden_entry","hidden_exit",
              "readout_projection_entry","readout_projection_complete","readout_projection_checked",
              "recurrence_complete","history_stack_entry","history_stack_complete","softmax_entry",
              "softmax_complete","activity_entry","activity_accepted","forward_exit"]
    for x,y in zip(a["batches"],b["batches"]):
        assert x["hidden_writes"]==y["hidden_writes"]==7400
        assert x["logical_bytes"]==y["logical_bytes"] and x["distinct_storage_bytes"]==y["distinct_storage_bytes"]
        assert [v["phase"] for v in x["samples"]]==[v["phase"] for v in y["samples"]]==expected
        assert not x["network_predicates"] and not x["returned_activity"]["predicates"]
        for calls in (y["network_predicates"],y["returned_activity"]["predicates"]):
            large=[c for c in calls if c["n"]>1048576]
            assert sorted(c["n"] for c in large)==[2841600,2841600,5683200,5683200]
            assert all(c["regions"]==[[i,min(1048576,c["n"]-i)] for i in range(0,c["n"],1048576)] for c in large)
        for arm in (x,y):
            for k in ("allocated_peak_bounds","reserved_peak_bounds"):
                z=arm["returned_activity"][k]
                assert z["lower"]<=z["upper"] and z["exact"]==(z["lower"]==z["upper"])
            assert len(arm["phase_bounds"])==len(expected)-1
            for z in arm["phase_bounds"]:
                for k in ("allocated_peak_bounds","reserved_peak_bounds"):
                    assert z[k]["lower"]<=z[k]["upper"]
                    assert z[k]["exact"]==(z[k]["lower"]==z[k]["upper"])
    boundary_savings=[{v["phase"]:v["allocated"]-w["allocated"] for v,w in zip(x["samples"],y["samples"])}
                      for x,y in zip(a["batches"],b["batches"])]
    ae,be=[x["batches"][1]["entry"]["allocated"] for x in (a,b)]
    ap,bp=[x["measurements"]["train_exit"]["peak_allocated"] for x in (a,b)]
    ar,br=[x["measurements"]["train_exit"]["peak_reserved"] for x in (a,b)]
    summary[mode]=dict(scientific_exact=True,second_forward_entry_allocated=[ae,be],
                       second_forward_entry_saving_bytes=ae-be,train_peak_allocated=[ap,bp],
                       train_peak_reserved=[ar,br],peak_reduction_fraction=(ap-bp)/ap,
                       prior_logical_bytes=sum(a["batches"][0]["logical_bytes"]),
                       prior_distinct_storage_bytes=a["batches"][0]["distinct_storage_bytes"],
                       allocated_boundary_savings_bytes=boundary_savings,
                       phase_bounds=[[v["phase_bounds"] for v in x["batches"]] for x in (a,b)],
                       returned_activity=[[v["returned_activity"] for v in x["batches"]] for x in (a,b)])
screen=any(v["peak_reduction_fraction"]>=.05 for v in summary.values()) and all(v["peak_reduction_fraction"]>=-.05 for v in summary.values())
result=dict(modes=summary,practical_screen_pass=screen,disposition="review required; one pair per mode, no timing claim")
(p/"memory_summary.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
PYCODE
