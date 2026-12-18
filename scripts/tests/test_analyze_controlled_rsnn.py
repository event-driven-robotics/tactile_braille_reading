"""Synthetic archive checks for final-grid analysis and non-executing benchmark plans."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from scripts import analyze_controlled_rsnn as analysis
from scripts import plan_rsnn_benchmarks as benchmarks


def fixture_archive(path, partial=False, corrupt=False, duplicate=False, gradient=False, wrong_mask=False):
    exp="controlled_test"
    labels=["G","H","I"]
    seeds=[42,43]
    conditions=[{"trial_id":f"fixed_{i:03d}","learning_rate":.01,
                 "reg_neurons":l2,"gpu":str(i%2),
                 "status":"RUNNING" if partial and i==2 else "SUCCEEDED"}
                for i,l2 in enumerate([0.,.001],1)]
    plan={"fixed_parameters":{"epochs":2,"letters":labels,"validation":True,
                              "evaluation_metric":"expected_accuracy","early_stop_epochs":0},
          "seeds":seeds,"planned_epochs":8,"planned_repetitions":4,
          "loss_objective_version":"bptt_batch_mean_l2_v2"}
    reps,rows=[],[]
    for c in conditions:
        for i,seed in enumerate(seeds,1):
            t=c["trial_id"]
            rid=analysis.identity(exp,t,i)
            count=1 if partial and t=="fixed_002" and i==2 else 2
            reps.append({"repetition_id":rid,"trial_id":t,"seed":seed,
                         "observed_epochs":count,"planned_epochs":2,"exact_full_budget":count==2})
            for ep in range(1,count+1):
                acc=.5+.1*(c["reg_neurons"]>0)
                rows.append({"experiment_id":exp,"trial_id":t,"seed":seed,"repetition":i,"epoch":ep,
                             "repetition_id":rid,"epoch_id":analysis.identity(exp,t,i,ep),
                             "source":"npz","acc_validation":acc,"validation_accuracy_expected":acc,
                             "class_labels":labels,"evaluation_metric":"expected_accuracy",
                             "loss_objective_version":plan["loss_objective_version"],
                             "learning_rate":c["learning_rate"],"reg_neurons":c["reg_neurons"],
                             "loss_train":2.,"loss_train_classification":1.,"loss_train_reg_spikes":.25,
                             "loss_train_reg_neurons":.75,"validation_class_sample_count":[2,2,2],
                             "validation_accuracy_expected_per_class":[acc]*3,
                             "validation_margin_mean":float(ep),"validation_hidden_spikes_mean":10.,
                             "train_online_accuracy_expected":.4,"train_epoch_accuracy_expected":.5})
    if gradient:
        plan["fixed_parameters"]["gradient_sample_interval"]=5
        for row in rows:
            row.update(gradient_sampled=not wrong_mask,gradient_batch_index=1,
                       gradient_batch_size=128,gradient_measurement_seconds=.2,
                       gradient_input_classification_l2_norm=1.,gradient_input_l1_l2_norm=0.,
                       gradient_input_l2_l2_norm=2.,gradient_input_total_l2_norm=1.,
                       gradient_input_classification_l2_cosine=-1.,gradient_input_sum_residual_l2_norm=0.)
    if duplicate:
        rows.append(rows[0])
    payload={"experiment_plan.json":json.dumps(plan),"conditions.json":json.dumps(conditions),
             "repetitions.json":json.dumps(reps),"epochs.jsonl":"\n".join(map(json.dumps,rows)),
             "issues.json":"[]"}
    manifest={"experiment_id":exp,"export_schema_version":1,"kind":"controlled","exported_at":"2026-12-10",
              "observed_epochs":len(rows),"observed_repetitions":len(reps),"condition_count":2,
              "sha256":{k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()}}
    if corrupt:
        payload["issues.json"]="[1]"
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("manifest.json",json.dumps(manifest))
        for k,v in payload.items():
            z.writestr(k,v)


def test_complete_grid_and_selected_ties(tmp_path):
    p=tmp_path/"full.zip"
    fixture_archive(p)
    report,reps,classes,contrasts,curves=analysis.analyze(p)
    assert report["complete_grid"]
    assert report["ranking"]==["fixed_002","fixed_001"]
    assert report["max_loss_decomposition_residual"]==0
    assert len(reps)==4 and len(classes)==24 and len(curves)==8
    assert all(r["first_best_epoch"]==1 and r["selected_epoch"]==2 for r in reps)
    pair=next(r for r in contrasts if r["metric"]=="selected_acc_validation")
    assert pair["seeds"]==[42,43] and pair["mean"]==pytest.approx(.1)
    assert pair["cross_gpu_or_unknown"]==[42,43]
    assert report["training_accuracy_absolute_gap"]["mean"]==pytest.approx(.1)


def test_partial_is_not_ranked(tmp_path):
    p=tmp_path/"partial.zip"
    fixture_archive(p,partial=True)
    with pytest.raises(ValueError,match="Grid incomplete"):
        analysis.analyze(p)
    report,reps,*_=analysis.analyze(p,allow_incomplete=True)
    assert not report["complete_grid"] and report["ranking"]==[]
    assert len(reps)==3 and report["conditions"][1]["validation_objective"] is None


@pytest.mark.parametrize("kwargs,message", [
    ({"corrupt":True},"Checksum mismatch"), ({"duplicate":True},"Identity conflict")
])
def test_integrity_errors(tmp_path,kwargs,message):
    p=tmp_path/"bad.zip"
    fixture_archive(p,**kwargs)
    with pytest.raises(ValueError,match=message):
        analysis.analyze(p,allow_incomplete=True)


def test_benchmark_plan_no_execution():
    args=SimpleNamespace(letters=list("GHIJKL"),epochs=6,seeds=[42],split_seed=42,
                         nb_hidden=12,batch_size=128,quantize_weights=8,reg_spikes=.0015,
                         threads=2,encoded_data=None,gpu=1)
    plan=benchmarks.build_plan(args)
    assert plan["status"]=="PROPOSED_NOT_LAUNCHED"
    assert len(plan["arms"])==8
    assert plan["planned_epochs_if_all_run"]==240
    assert all(a["dry_run_command"].endswith("--dry-run") for a in plan["arms"])
    assert [a["planned_epochs"] for a in plan["arms"] if a["study"]=="concurrency"]==[54]*4


def test_gradient_diagnostics_survive_offline_analysis(tmp_path):
    p=tmp_path/"gradient.zip"
    fixture_archive(p,gradient=True)
    report,_,_,_,curves=analysis.analyze(p)
    assert report["gradient_sampled_epochs"]==8
    assert report["gradient_measurement_seconds"]["mean"]==pytest.approx(.2)
    assert all(r["gradient_input_classification_l2_cosine"]==-1 for r in curves)
    bad=tmp_path/"bad_gradient.zip"
    fixture_archive(bad,gradient=True,wrong_mask=True)
    with pytest.raises(ValueError,match="Gradient sample mask mismatch"):
        analysis.analyze(bad)


def joint_archive(path, bad=None):
    fixture_archive(path)
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read("manifest.json"))
        plan=json.loads(z.read("experiment_plan.json"))
        conditions=json.loads(z.read("conditions.json"))
        reps=json.loads(z.read("repetitions.json"))
        rows=[json.loads(line) for line in z.read("epochs.jsonl").splitlines()]
    # Two L1 levels crossed with both original L2 levels. All cells share GPU.
    all_conditions, all_reps, all_rows = [], [], []
    for i,l1 in enumerate((0.,.015)):
        for j,c in enumerate(conditions):
            t=f"fixed_{i*2+j+1:03d}"
            all_conditions.append({**c,"trial_id":t,"reg_spikes":l1,"gpu":"1"})
            for old in reps:
                if old["trial_id"]!=c["trial_id"]:
                    continue
                rid=analysis.identity(manifest["experiment_id"],t,plan["seeds"].index(old["seed"])+1)
                all_reps.append({**old,"trial_id":t,"repetition_id":rid})
            for old in rows:
                if old["trial_id"]!=c["trial_id"]:
                    continue
                acc=.5+.1*j-.05*i
                all_rows.append({**old,"trial_id":t,
                    "repetition_id":analysis.identity(manifest["experiment_id"],t,old["repetition"]),
                    "epoch_id":analysis.identity(manifest["experiment_id"],t,old["repetition"],old["epoch"]),
                    "reg_spikes":l1,"reg_spikes_coefficient":l1,"reg_neurons_coefficient":c["reg_neurons"],
                    "score_type":"output_spike_count","classification_window_steps":0,
                    "acc_validation":acc,"validation_accuracy_expected":acc,
                    "validation_accuracy_expected_per_class":[acc]*3,
                    "validation_hidden_spikes_mean":10.-3*i-2*j,
                    "validation_score_correct_mean":5.,"validation_score_incorrect_total_mean":3.})
    plan["fixed_parameters"]["nb_hidden"]=12
    plan.update(planned_epochs=len(all_rows),planned_repetitions=len(all_reps))
    if bad=="coefficient":
        all_rows[0]["reg_spikes_coefficient"]=.1
    if bad=="window":
        all_rows[0]["classification_window_steps"]=10
    payload={"experiment_plan.json":json.dumps(plan),"conditions.json":json.dumps(all_conditions),
             "repetitions.json":json.dumps(all_reps),"epochs.jsonl":"\n".join(map(json.dumps,all_rows)),
             "issues.json":"[]"}
    manifest.update(observed_epochs=len(all_rows),observed_repetitions=len(all_reps),condition_count=len(all_conditions),
                    sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()})
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("manifest.json",json.dumps(manifest))
        for k,v in payload.items():
            z.writestr(k,v)


def test_joint_factor_and_total_spike_pareto(tmp_path):
    p=tmp_path/"joint.zip"
    joint_archive(p)
    report,reps,classes,contrasts,curves=analysis.analyze(p)
    assert report["complete_grid"] and len(reps)==8
    assert report["spike_efficiency"]["final"]["frontier"]==["fixed_002","fixed_004"]
    assert report["spike_efficiency"]["selected"]["accuracy_tolerances"][0]["trial_id"]=="fixed_002"
    assert curves[0]["validation_emitted_spikes_total_mean"]==128
    assert {r["factor"] for r in contrasts}=={"reg_spikes","reg_neurons"}
    pair=next(r for r in contrasts if r["factor"]=="reg_spikes" and r["reference"]=="fixed_001"
              and r["metric"]=="final_validation_emitted_spikes_total_mean")
    assert pair["seed_deltas"]==[-36.,-36.]


@pytest.mark.parametrize("bad,message",[("coefficient","Executed regularization"),("window","full-window spike totals")])
def test_joint_rejects_bad_coefficient_or_window(tmp_path,bad,message):
    p=tmp_path/"bad.zip"
    joint_archive(p,bad)
    with pytest.raises(ValueError,match=message):
        analysis.analyze(p)


def test_failed_full_budget_repetition_excluded_from_exploratory_analysis(tmp_path):
    p = tmp_path/"failed.zip"
    fixture_archive(p)
    with zipfile.ZipFile(p) as z:
        manifest = json.loads(z.read("manifest.json"))
        payload = {name: z.read(name) for name in analysis.MEMBERS}
    repetitions = json.loads(payload["repetitions.json"])
    repetitions[0]["repetition_status"] = "FAILED"
    payload["repetitions.json"] = json.dumps(repetitions).encode()
    manifest["sha256"] = {name: hashlib.sha256(raw).hexdigest() for name, raw in payload.items()}
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        for name, raw in payload.items():
            z.writestr(name, raw)
    with pytest.raises(ValueError, match="Grid incomplete"):
        analysis.analyze(p)
    report, reps, *_ = analysis.analyze(p, allow_incomplete=True)
    assert not report["complete_grid"] and report["ranking"] == []
    assert len(reps) == 3
    assert report["excluded_repetitions"] == [{
        "repetition_id": repetitions[0]["repetition_id"],
        "reason": "failed repetition", "epochs": 2}]


def test_v5_fp32_loss_decomposition_uses_two_addition_roundoff_bound():
    import struct
    fp32 = lambda v: struct.unpack("f", struct.pack("f", v))[0]
    cls, l1, l2 = map(fp32, (1.0, 0.000001, 0.000001))
    total = fp32(cls + fp32(l1+l2))
    terms = [total, cls, l1, l2]
    row = {"metrics_schema_version":5, "realized_dtype":"torch.float32",
           "training_loss_aggregation":"sample_weighted_batch_objective_mean"}
    assert analysis.loss_decomposition_matches(row, terms)
    assert not analysis.loss_decomposition_matches({}, terms)
    assert not analysis.loss_decomposition_matches(row, [total+1e-4, cls, l1, l2])
    with pytest.raises(ValueError, match="aggregation"):
        analysis.loss_decomposition_matches({**row, "training_loss_aggregation":"unknown"}, terms)
    with pytest.raises(ValueError, match="dtype"):
        analysis.loss_decomposition_matches({**row, "realized_dtype":None}, terms)
    assert not analysis.loss_decomposition_matches({**row, "realized_dtype":"torch.float64"}, terms)
