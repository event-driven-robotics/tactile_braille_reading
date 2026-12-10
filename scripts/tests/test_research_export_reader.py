"""Synthetic v1 fixtures; exporter conformance still needs a real archive."""
import hashlib
import json
import zipfile

import pytest

from scripts.research_export_reader import identity, read_research
from scripts.analyze_early_stopping import load_research, compare, summarize
from utils.early_stopping import Policy


def archive(path, *, experiment="run", source="journal", n=3, change=False, flag=False,
            timing="measured_epoch", rounded_validation=False, warnings=(), rejected=False):
    tid="fixed_001"
    rid=identity(experiment,tid,1)
    epochs=[]
    for i in range(1,n+1):
        row={"experiment_id":experiment,"trial_id":tid,"repetition":1,"seed":42,
             "epoch":i,"epoch_id":identity(experiment,tid,1,i),"repetition_id":rid,
             "source":source,"acc_validation":.3+i*.05+(.01 if change and i==1 else 0),
             "loss_validation_classification":1.0-i*.1,"validation_margin_mean":float(i),
             "validation_class_sample_count":[20,20,20],"timing_epoch_seconds":None if i==1 and timing=="log_interval" else 10.,
             "validation_test_accuracy":.99}
        row["metric_sources"]={k:source for k in ("acc_validation","loss_validation_classification",
            "validation_margin_mean","validation_class_sample_count")}
        if rounded_validation:
            row["metric_sources"]["acc_validation"]="log_rounded"
        if timing=="log_interval" and i==1:
            row["metric_sources"]["timing_epoch_seconds"]="unavailable"
            row["timing_source"]="unavailable"
        else:
            row["metric_sources"]["timing_epoch_seconds"]="log_rounded" if timing=="log_interval" else source
            row["timing_source"]=timing
        row["timing_sources"]={"timing_epoch_seconds":row["timing_source"]}
        if flag and i==1:
            row["exact_conflict"]=True
        epochs.append(row)
    params={"epochs":3,"letters":["A","B","C"],"evaluation_metric":"expected_accuracy",
            "learning_rate":.01,"reg_neurons":0.,"validation":True,"early_stop_epochs":0}
    plan={"fixed_parameters":params,"seeds":[42,43],"metrics_schema_version":4,
          "loss_objective_version":"bptt_batch_mean_l2_v2"}
    c={"trial_id":tid,"status":"RUNNING","parameters":params,"seeds":[42,43],"gpu":"0"}
    rep={"repetition_id":rid,"trial_id":tid,"repetition":1,"seed":42,"planned_epochs":3,
         "observed_epochs":n,"exact_full_budget":n==3 and not flag and not rounded_validation and not rejected,
         "repetition_status":"UNKNOWN","provenance":{"score_type":"output_spike_count",
             "metrics_schema_version":4,"training_accuracy_aggregation":"online_sample_mean_expected_accuracy"}}
    payload={k:json.dumps(v).encode() for k,v in {"experiment_plan.json":plan,
             "conditions.json":[c],"repetitions.json":[rep],"issues.json":list(warnings)}.items()}
    payload["epochs.jsonl"]="".join(json.dumps(r)+"\n" for r in epochs).encode()
    manifest={"export_schema_version":1,"experiment_id":experiment,"kind":"controlled",
              "observed_epochs":n,"observed_repetitions":1,"condition_count":1,
              "sha256":{k:hashlib.sha256(v).hexdigest() for k,v in payload.items()}}
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("manifest.json",json.dumps(manifest))
        for k,v in payload.items():
            z.writestr(k,v)
    return path


def test_overlaps_deduplicated_and_incomplete_condition_eligible(tmp_path):
    a=archive(tmp_path/"a.zip",n=2)
    b=archive(tmp_path/"b.zip",source="npz")
    runs,issues,snapshot=load_research([a,b])
    assert len(runs)==1 and not issues
    run=runs[0]
    assert len(run.observations)==3
    assert run.epoch_records[0]["metric_sources"]["acc_validation"]=="npz"
    assert "validation_test_accuracy" not in run.epoch_records[0]
    assert run.provenance["condition_statuses"]==["RUNNING"]
    result=compare(run,Policy("fixed",warmup=2))
    s=summarize([result],rank_conditions=False)
    assert s["spearman"] is None and s["top_k_overlap"] is None
    assert result["nll_opportunity_missed"]==pytest.approx(.1)
    assert result["margin_opportunity_missed"]==1


def test_rounded_accuracy_never_used_and_measured_replaces_log(tmp_path):
    a=archive(tmp_path/"a.zip",rounded_validation=True,timing="log_interval")
    runs,_,_=load_research([a])
    assert not runs
    b=archive(tmp_path/"b.zip",source="npz")
    runs,_,_=load_research([a,b])
    assert len(runs)==1
    assert runs[0].epoch_records[0]["timing_source"]=="measured_epoch"


def test_timing_gaps_and_log_interval_are_not_measured(tmp_path):
    a=archive(tmp_path/"a.zip",source="npz",timing="log_interval")
    runs,_,_=load_research([a])
    result=compare(runs[0],Policy("fixed",warmup=2))
    assert result["full_seconds"] is None
    assert result["timing_by_source"]["log_interval"]=={
        "observed_epochs":2,"saved_epochs":1,"observed_seconds":20.,"saved_seconds":10.}
    assert result["timing_by_source"]["unavailable"]["observed_epochs"]==1


@pytest.mark.parametrize("flag",[False,True])
def test_exact_conflict_sticky(tmp_path,flag):
    a=archive(tmp_path/"a.zip",flag=flag)
    b=archive(tmp_path/"b.zip",source="npz",change=not flag)
    runs,issues,snapshot=load_research([a,b])
    assert not runs and issues
    rep=next(iter(snapshot["repetitions"].values()))
    assert not rep["exact_full_budget"] and rep["exact_conflicts"]


def test_reject_different_scope(tmp_path):
    a=archive(tmp_path/"a.zip")
    b=archive(tmp_path/"b.zip",experiment="other")
    with pytest.raises(ValueError,match="Different experiment"):
        read_research([a,b])


def test_reject_bad_checksum(tmp_path):
    a=archive(tmp_path/"a.zip")
    with zipfile.ZipFile(a) as z:
        members={n:z.read(n) for n in z.namelist()}
    members["issues.json"]=b'["tampered"]'
    with zipfile.ZipFile(a,"w") as z:
        for k,v in members.items():
            z.writestr(k,v)
    with pytest.raises(ValueError,match="checksum mismatch"):
        read_research([a])


def test_exporter_rejection_and_unscoped_duplicate_sticky(tmp_path):
    a=archive(tmp_path/"a.zip",rejected=True)
    b=archive(tmp_path/"b.zip",source="npz")
    runs,_,_=load_research([a,b])
    assert not runs
    a=archive(tmp_path/"a.zip",warnings=("epoch_metrics_rep_001.jsonl: Duplicate journal epoch",))
    runs,issues,_=load_research([a,b])
    assert not runs and any("Unscoped duplicate" in issue for issue in issues)
