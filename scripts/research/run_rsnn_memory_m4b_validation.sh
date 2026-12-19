#!/usr/bin/env bash
# M4b exact gates, then four memory, four lightweight and four diagnostic arms.
set -euo pipefail
export LC_ALL=C MPLBACKEND=Agg
umask 077
cd "$(git rev-parse --show-toplevel)"
BASE=914338dd5909836ffc747d62aff59e14c50e2e60
M3B=c8c9ec16d8d8b3a3521c116b2f4d35afd7b48637
M1B=89a6016a1388763a5d0e529775fc9e83cbf36ce6
M3A=fdc220c75520903a9e489fbe4778bb3a6b0b1efd
M2A=99ee952b299eef1e6d49642a4a6b1a32a3661ee8
M1=4b4b7f822baebb7f4de40c3204d72927a40bb72e
S1=8399ade0d3d003c6725fddbf8401756081274f1d
S2=3d744700818b87180de984a0be6a34cc0b9c9c57
PY="$HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
test -x "$PY"
for cmd in git mktemp zip sha256sum; do command -v "$cmd" >/dev/null; done
test "$(git rev-parse "$BASE^{tree}")" = b228a475ed6263c6b2cbcbc267a241dc056b27ac
test "$(git rev-parse "$M3B^{tree}")" = 36d27326b70fc0dd620f1cd870ba76aa38f9e4e5
test "$(git rev-parse "$M1B^{tree}")" = 1b211284346f9d65f30290719d660c30ce3fa0ba
test "$(git rev-parse "$M3A^{tree}")" = e7699924b1e61f5e21f768dc8f139de1318ea0b7
test "$(git rev-parse "$M2A^{tree}")" = 88f9faf3aa506305b75c457f52c8ca5b3228643d
test "$(git rev-parse "$M1^{tree}")" = aa66488aa907ed12a09a8b654f034ebc1195f23a
test "$(git rev-parse "$S1^{tree}")" = 20e2c9d2831f580f8df43f53b3bbaa5e3a94ecf9
test "$(git rev-parse "$S2^{tree}")" = fb22e17ae9cb3a870499fb766a99c8dac47758d1
git merge-base --is-ancestor "$BASE" HEAD
test -z "$(git status --porcelain --untracked-files=all)"
ROOT="$PWD/results/rsnn_memory_m4b"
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
git show -s --format='%H%n%T%n%s' "$M3B" > "$OUT/m3b_baseline_identity.txt"
git show "$M3B:utils/snn.py" > "$OUT/baseline_m3b_snn.py"
git show "$M3B:utils/train_snn.py" > "$OUT/baseline_m3b_train_snn.py"
git show "$M3B:utils/rsnn_integrity.py" > "$OUT/baseline_m3b_rsnn_integrity.py"
git show "$BASE:utils/train_snn.py" > "$OUT/baseline_m4b_train_snn.py"
test "$(git hash-object "$OUT/baseline_m4b_train_snn.py")" = d45488ee265915cdbcfc3d9f29d50f4a66419163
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
bash -n scripts/research/run_rsnn_memory_m4b_validation.sh
"$PY" scripts/research/rsnn_memory_m4b_static.py 2>&1 | tee "$OUT/static.log"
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
export RSNN_M4B_BASELINE_TRAIN_SNN="$OUT/baseline_m4b_train_snn.py"
"$PY" - "$OUT/baseline_m4b_train_snn.py" <<'PYCODE' 2>&1 | tee "$OUT/observer_static.log"
from pathlib import Path
import sys
from scripts.research.rsnn_memory_m4b_probe import verified_source,instrumented_source
for arm in ("baseline","candidate"):
    source=verified_source(Path(sys.argv[1]),arm)
    for diagnostic,raw in ((True,False),(False,True),(True,True)):
        instrumented_source(source,arm,diagnostics=diagnostic,raw_batches=raw)
        print("PASS reversible observer AST",arm,diagnostic,raw)
PYCODE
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
"$PY" -m pytest -q scripts/tests/test_rsnn_memory_m4b.py --junitxml="$OUT/m4b_focused.xml" 2>&1 | tee "$OUT/m4b_focused.log"
check_junit "$OUT/m4b_focused.xml" 48 2>&1 | tee "$OUT/m4b_count.log"
"$PY" -m pytest -q scripts/tests --junitxml="$OUT/full_regression.xml" 2>&1 | tee "$OUT/full_regression.log"
check_junit "$OUT/full_regression.xml" 3005 2>&1 | tee "$OUT/full_count.log"
# Serial fresh processes; order reversed in Frenkel to limit order confounding.
for mode in bellec frenkel; do
    if [[ "$mode" == bellec ]]; then arms=(baseline candidate); else arms=(candidate baseline); fi
    for arm in "${arms[@]}"; do
        "$PY" -m scripts.research.rsnn_memory_m4b_probe --mode "$mode" --arm "$arm" --reference "$OUT/baseline_m4b_train_snn.py" --out "$OUT/memory_${mode}_${arm}.json" 2>&1 | tee "$OUT/memory_${mode}_${arm}.log"
    done
done
"$PY" - "$OUT" <<'PYCODE' 2>&1 | tee "$OUT/memory_summary.log"
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
expected=["batch_received","transfer_entry","transfer_complete","batch_check_entry","batch_finite_entry","batch_finite_accepted","batch_check_accepted","zero_grad_complete","forward_entry","forward_exit_before_evidence","forward_evidence_complete","returned_activity_entry","returned_activity_accepted","returned_scope_exit","history_unpack_complete","score_entry","score_complete","eligibility_entry","eligibility_complete","handoff_cleanup_complete","loss_complete","monitoring_complete","pre_update_entry","pre_update_accepted","optimizer_evidence_entry","optimizer_step_entry","optimizer_step_complete","optimizer_evidence_complete","optimizer_wrapper_complete","masters_accepted","optimizer_state_accepted","m1_cleanup_entry","m1_cleanup_complete"]
def bounds(a,b,kind):
    k="peak_"+kind
    assert b[k]>=a[k] and a[k]>=a[kind] and b[k]>=b[kind]
    upper=b[k]; lower=upper if upper>a[k] else max(a[kind],b[kind])
    return dict(lower=lower,upper=upper,exact=lower==upper)
result={}
for mode in ("bellec","frenkel"):
    a,b=[json.loads((p/f"memory_{mode}_{arm}.json").read_text()) for arm in ("baseline","candidate")]
    assert a["scientific"]==b["scientific"],(mode,"science")
    assert len(a["batches"])==len(b["batches"])==2
    for x,y in zip(a["batches"],b["batches"]):
        assert x["logical_bytes"]==y["logical_bytes"] and x["distinct_storage_bytes"]==y["distinct_storage_bytes"]==68198400
        assert x["hidden_writes"]==y["hidden_writes"]==7400
        assert x["network_predicates"]==y["network_predicates"]
        assert x["returned_activity"]["predicates"]==y["returned_activity"]["predicates"]
        for z in (x,y):
            for calls in (z["network_predicates"],z["returned_activity"]["predicates"]):
                large=[c for c in calls if c["n"]>1048576]
                assert sorted(c["n"] for c in large)==[2841600,2841600,5683200,5683200]
                assert all(c["regions"]==[[i,min(1048576,c["n"]-i)] for i in range(0,c["n"],1048576)] for c in large)
                assert all(c["regions"]==[[0,c["n"]]] for c in calls if c["n"]<=1048576)
            for s,t,phase in zip(z["samples"],z["samples"][1:],z["phase_bounds"]):
                for kind in ("allocated","reserved"):
                    assert phase[kind+"_peak_bounds"]==bounds(s,t,kind)
            phase=z["returned_activity"]
            for kind in ("allocated","reserved"):
                assert phase[kind+"_peak_bounds"]==bounds(phase["entry"],phase["exit"],kind)
    assert a["batches"][1]["prior_alive"]==b["batches"][1]["prior_alive"]==[False]*4
    for arm in (a,b):
        t=arm["transaction"]
        assert [(v["batch"],v["phase"]) for v in t]==[(0,"train_entry")]+[(i,name) for i in (1,2) for name in expected]+[(2,"train_exit")]
        assert len(arm["transaction_bounds"])==len(t)-1
        for x,y,z in zip(t,t[1:],arm["transaction_bounds"]):
            assert (z["batch_start"],z["batch_end"],z["start"],z["end"])==(x["batch"],y["batch"],x["phase"],y["phase"])
            for kind in ("allocated","reserved"):
                assert z[kind+"_peak_bounds"]==bounds(x,y,kind)
        assert len(arm["input_aliases"])==2 and all(v["same_object"] and v["same_storage"] and v["logical_bytes"]==45465600 for v in arm["input_aliases"])
    ap,bp=[x["measurements"]["train_exit"]["peak_allocated"] for x in (a,b)]
    ar,br=[x["measurements"]["train_exit"]["peak_reserved"] for x in (a,b)]
    result[mode]=dict(scientific_exact=True,train_peak_allocated=[ap,bp],train_peak_reserved=[ar,br],
        baseline_reproduces_m3b=ap==171467776 and ar==245366784,
        allocated_reduction_fraction=(ap-bp)/ap,
        transaction_bounds=[v["transaction_bounds"] for v in (a,b)],
        boundary_allocated_savings=[x["allocated"]-y["allocated"] for x,y in zip(a["transaction"],b["transaction"])])
screen=any(v["allocated_reduction_fraction"]>=.05 for v in result.values()) and all(v["allocated_reduction_fraction"]>=-.05 for v in result.values())
summary=dict(modes=result,practical_screen_pass=screen)
(p/"memory_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
PYCODE
# Timing only after scientific memory comparisons. One pair/mode/protocol.
for protocol in lightweight diagnostic; do
    for mode in bellec frenkel; do
        if [[ "$mode" == bellec ]]; then arms=(baseline candidate); else arms=(candidate baseline); fi
        for arm in "${arms[@]}"; do
            "$PY" -m scripts.research.rsnn_memory_m4b_timing --protocol "$protocol" --mode "$mode" --arm "$arm" --reference "$OUT/baseline_m4b_train_snn.py" --out "$OUT/timing_${protocol}_${mode}_${arm}.json" 2>&1 | tee "$OUT/timing_${protocol}_${mode}_${arm}.log"
        done
    done
done
"$PY" - "$OUT" <<'PYCODE' 2>&1 | tee "$OUT/performance_summary.log"
import json,sys,math,statistics
from pathlib import Path
p=Path(sys.argv[1])
mem=json.loads((p/"memory_summary.json").read_text())
results={}
for mode in ("bellec","frenkel"):
    ref=json.loads((p/f"memory_{mode}_baseline.json").read_text())["scientific"]
    final={k:v for k,v in ref.items() if k not in ("forwards","steps")}
    rows={}
    for protocol in ("lightweight","diagnostic"):
        for arm in ("baseline","candidate"):
            row=json.loads((p/f"timing_{protocol}_{mode}_{arm}.json").read_text())
            assert row["scientific_final"]==final,(mode,protocol,arm,"final science")
            t=row["timing"]
            assert math.isfinite(t["train_wall_seconds"]) and t["train_wall_seconds"]>0
            assert len(t["raw_batch_seconds"])==1 and len(t["raw_batch_seconds"][0])==2
            assert all(math.isfinite(v) and v>0 for v in t["raw_batch_seconds"][0])
            assert t["raw_native_metrics"]["timing_batch_count"]==[2]
            assert t["samples_per_second"]==256/t["train_wall_seconds"]
            if protocol=="diagnostic":
                labels={(v["batch_start"],v["start"]) for v in row["phase_timing"]}
                for i in (1,2):
                    for key in ("batch_received","transfer_entry","batch_finite_entry","forward_entry","network_activity_entry","returned_activity_entry","score_entry","eligibility_entry","loss_complete","monitoring_complete","optimizer_step_entry","m1_cleanup_complete"):
                        assert (i,key) in labels,(i,key)
            else:
                assert not row["phase_timing"]
            rows[(protocol,arm)]=row
    raw={arm:[rows[("lightweight",arm)]["timing"]["train_wall_seconds"]] for arm in ("baseline","candidate")}
    med={arm:statistics.median(v) for arm,v in raw.items()}
    delta=med["candidate"]/med["baseline"]-1
    results[mode]=dict(final_science_exact=True,raw_lightweight_wall_seconds=raw,
        median_wall_seconds=med,runtime_change_fraction=delta,runtime_review_required=delta>.05,
        lightweight={arm:rows[("lightweight",arm)]["timing"] for arm in raw},
        diagnostic={arm:dict(timing=rows[("diagnostic",arm)]["timing"],phase_timing=rows[("diagnostic",arm)]["phase_timing"]) for arm in raw})
summary=dict(memory=mem,timing=results,runtime_review_required=any(v["runtime_review_required"] for v in results.values()),
             disposition="review required; single paired timing sample per mode, no statistical non-regression claim; no automatic acceptance")
(p/"performance_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
PYCODE
