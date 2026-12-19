#!/usr/bin/env bash
# M4a: two M3b controls and two localized observations, no production changes.
set -euo pipefail
export LC_ALL=C MPLBACKEND=Agg
umask 077
cd "$(git rev-parse --show-toplevel)"
BASE=1ef8e10ec9ac6c78abbf8c5a276c1d8bda04723b
TREE=08fc12daaba931dfce2461c60c3ea4d52c62a14a
PY="$HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
test -x "$PY"
for cmd in git mktemp zip sha256sum; do command -v "$cmd" >/dev/null; done
test "$(git rev-parse "$BASE^{tree}")" = "$TREE"
git merge-base --is-ancestor "$BASE" HEAD
test -z "$(git status --porcelain --untracked-files=all)"
ROOT="$PWD/results/rsnn_memory_m4a"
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
git diff --name-status "$BASE" HEAD > "$OUT/delta.txt"
git show "$BASE:utils/train_snn.py" > "$OUT/baseline_train_snn.py"
test "$(git hash-object "$OUT/baseline_train_snn.py")" = d45488ee265915cdbcfc3d9f29d50f4a66419163
test "$(git hash-object utils/train_snn.py)" = d45488ee265915cdbcfc3d9f29d50f4a66419163
test "$(git hash-object utils/snn.py)" = e1440d40243cff8b8679a67ff3ee573203cebd68
test "$(git hash-object utils/rsnn_integrity.py)" = 600aed2f03fa5a0aad5cd772268a26ac7b6d837d
test "$(git hash-object utils/neuron_models.py)" = be5c748572667f05556f48416232e8c7a7354b9c
test "$(git hash-object scripts/research/rsnn_memory_m3b_probe.py)" = 5275dfc288cc3e97a3747861347ec38554974399
printf '%s\n' "$PY" > "$OUT/environment.txt"
"$PY" -m pip freeze >> "$OUT/environment.txt"
"$PY" -m pip check 2>&1 | tee "$OUT/pip_check.log"
"$PY" -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert sys.version_info[:3] == (3,11,15); assert torch.__version__ == "2.13.0+cu130"; assert torch.version.cuda == "13.0"; assert torch.cuda.is_available(); print(torch.cuda.get_device_properties(0))' 2>&1 | tee "$OUT/runtime.log"
bash -n scripts/research/run_rsnn_memory_m4a_localization.sh
"$PY" - "$BASE" "$OUT" <<'PYCODE' 2>&1 | tee "$OUT/static.log"
import subprocess,sys
from pathlib import Path
from scripts.research.rsnn_memory_m4a_probe import instrumented_source
base,out=sys.argv[1:]
allowed={"docs/rsnn_memory_m4a_localization.md","scripts/research/rsnn_memory_m4a_probe.py","scripts/research/run_rsnn_memory_m4a_localization.sh"}
rows=subprocess.check_output(["git","diff","--name-status",base,"HEAD"],text=True).splitlines()
assert {tuple(r.split("\t")) for r in rows}=={("A",p) for p in allowed}
print("PASS exact research-only additions; all existing files unchanged")
compile(Path("scripts/research/rsnn_memory_m4a_probe.py").read_bytes(),"probe","exec")
source=Path(out,"baseline_train_snn.py").read_text()
assert source==Path("utils/train_snn.py").read_text()
instrumented_source(source)
print("PASS exact source restoration, AST identity after removing observation statements, compile")
PYCODE
for mode in bellec frenkel; do
    "$PY" -m scripts.research.rsnn_memory_m3b_probe --mode "$mode" --arm candidate --out "$OUT/control_$mode.json" 2>&1 | tee "$OUT/control_$mode.log"
    "$PY" -m scripts.research.rsnn_memory_m4a_probe --mode "$mode" --reference "$OUT/baseline_train_snn.py" --out "$OUT/localized_$mode.json" 2>&1 | tee "$OUT/localized_$mode.log"
done
"$PY" - "$OUT" <<'PYCODE' 2>&1 | tee "$OUT/localization_summary.log"
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
expected=["batch_received","transfer_entry","transfer_complete","batch_check_entry","batch_finite_entry","batch_finite_accepted","batch_check_accepted","zero_grad_complete","forward_entry","forward_exit_before_evidence","forward_evidence_complete","returned_activity_entry","returned_activity_accepted","returned_scope_exit","score_entry","score_complete","eligibility_entry","eligibility_complete","handoff_cleanup_complete","loss_complete","monitoring_complete","pre_update_entry","pre_update_accepted","optimizer_evidence_entry","optimizer_step_entry","optimizer_step_complete","optimizer_evidence_complete","optimizer_wrapper_complete","masters_accepted","optimizer_state_accepted","m1_cleanup_entry","m1_cleanup_complete"]
results={}
for mode in ("bellec","frenkel"):
    a,b=[json.loads((p/f"{arm}_{mode}.json").read_text()) for arm in ("control","localized")]
    assert a["scientific"]==b["scientific"],(mode,"scientific mismatch")
    assert len(a["batches"])==len(b["batches"])==2
    for x,y in zip(a["batches"],b["batches"]):
        assert x["logical_bytes"]==y["logical_bytes"] and x["distinct_storage_bytes"]==y["distinct_storage_bytes"]==68198400
        assert x["hidden_writes"]==y["hidden_writes"]==7400
        assert x["network_predicates"]==y["network_predicates"]
        assert x["returned_activity"]["predicates"]==y["returned_activity"]["predicates"]
        assert x["prior_alive"]==y["prior_alive"]
    assert a["batches"][1]["prior_alive"]==b["batches"][1]["prior_alive"]==[False]*4
    t=b["transaction"]
    assert [(v["batch"],v["phase"]) for v in t]==[(0,"train_entry")]+[(i,name) for i in (1,2) for name in expected]+[(2,"train_exit")]
    assert len(b["transaction_bounds"])==len(t)-1
    for x,y,z in zip(t,t[1:],b["transaction_bounds"]):
        assert (z["batch_start"],z["batch_end"],z["start"],z["end"])==(x["batch"],y["batch"],x["phase"],y["phase"])
        for kind in ("allocated","reserved"):
            k="peak_"+kind
            assert y[k]>=x[k] and x[k]>=x[kind] and y[k]>=y[kind]
            upper=y[k]; lower=upper if upper>x[k] else max(x[kind],y[kind])
            assert z[kind+"_peak_bounds"]==dict(lower=lower,upper=upper,exact=lower==upper)
    peak=b["measurements"]["train_exit"]["peak_allocated"]
    control_peak=a["measurements"]["train_exit"]["peak_allocated"]
    assert t[-1]["peak_allocated"]==peak
    first=next((z for x,y,z in zip(t,t[1:],b["transaction_bounds"]) if x["peak_allocated"]<peak==y["peak_allocated"]),None)
    assert len(b["input_aliases"])==2 and all(v["same_object"] and v["same_storage"] and v["logical_bytes"]==45465600 for v in b["input_aliases"])
    results[mode]=dict(scientific_exact=True,control_peak_allocated=control_peak,
        localized_peak_allocated=peak,control_peak_reserved=a["measurements"]["train_exit"]["peak_reserved"],
        localized_peak_reserved=b["measurements"]["train_exit"]["peak_reserved"],
        reproduces_prior_m3b_peak=control_peak==peak==171467776,
        first_whole_peak_interval=first,transaction=t,phase_bounds=b["transaction_bounds"],
        input_aliases=b["input_aliases"])
summary=dict(modes=results,disposition="review required; attribution only if measured peak reproduced; no practical screen or runtime claim")
(p/"localization_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
PYCODE
