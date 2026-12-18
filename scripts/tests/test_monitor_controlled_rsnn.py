"""Read-only monitoring of live and completed controlled experiment records."""
import json
from datetime import datetime

import numpy as np
import pytest

from scripts import monitor_controlled_rsnn as monitor


def make_run(tmp_path):
    run = tmp_path / "results" / "controlled_test"
    run.mkdir(parents=True)
    plan = {"seeds": [42], "planned_epochs": 3,
            "fixed_parameters": {"epochs": 3, "letters": ["G", "H", "I"]},
            "conditions": [{"trial_id": "fixed_001", "learning_rate": .01, "reg_neurons": 0.}]}
    (run/"experiment_plan.json").write_text(json.dumps(plan))
    (run/"condition_results.json").write_text(json.dumps([{"trial_id":"fixed_001","status":"RUNNING","device":"0"}]))
    logs = tmp_path/"logs"/run.name/"fixed_001"
    logs.mkdir(parents=True)
    log = logs/"training_log_fixed_001.txt"
    log.write_text(
        "2026-12-10 11:00:00,000 - INFO - Repetition training seed: 42; fixed split seed: 42\n"
        "2026-12-10 11:00:10,000 - INFO - Epoch 1/3, batch 1/2 - Online expected batch acc: 30.0%, Loss: 2\n"
        "2026-12-10 11:00:20,000 - INFO - Epoch 1/3, batch 2/2 - Online expected batch acc: 30.0%, Loss: 2\n"
        "2026-12-10 11:00:30,000 - INFO - Epoch 1/3 complete - Train 35.00%, Validation 33.33%, Mean loss: 2.0\n"
        "2026-12-10 11:01:00,000 - INFO - Epoch 2/3 complete - Online train 40.00%, Validation 38.00%, Mean loss: 1.8\n"
    )
    folder = run/"fixed_001"
    folder.mkdir()
    return run, folder


def test_log_timing_and_journal_precedence(tmp_path):
    run, folder = make_run(tmp_path)
    journal = folder/"epoch_metrics_rep_001.jsonl"
    record = {"repetition":1,"seed":42,"epoch":1,"acc_validation":1/3,
              "loss_train_classification":1.5,"test_accuracy":.99}
    journal.write_text(json.dumps(record)+"\n"+'{"epoch": 2')
    plan, conditions, rows, issues = monitor.collect(run)
    assert not issues and len(rows) == 2
    assert conditions[0]["seconds_per_batch"] == 10
    assert conditions[0]["seconds_per_epoch"] == 30
    assert rows[0]["source"] == "journal"
    assert rows[0]["acc_validation"] == pytest.approx(1/3)
    assert rows[0]["timestamp"] == "2026-12-10T11:00:30"
    assert "test_accuracy" not in rows[0]
    assert rows[1]["source"] == "log_rounded"
    assert conditions[0]["latest_validation"] == .38


def test_completed_npz_takes_precedence_and_no_test_export(tmp_path):
    run, folder = make_run(tmp_path)
    np.savez(folder/"braille_reading_rsnn_12_rep_1.npz", repetition=1,
             loss_train=[2.,1.8,1.7], acc_train=[.35,.4,.5],
             acc_validation=[1/3,.38,.45], validation_margin_mean=[0.,.1,.2],
             train_epoch_accuracy=[np.nan,np.nan,.5], test_accuracy=.99,
             test_traces=np.ones((3,4)))
    plan, conditions, rows, issues = monitor.collect(run)
    assert not issues and len(rows) == 3
    assert rows[0]["source"] == "npz"
    assert rows[0]["train_epoch_accuracy"] is None
    assert all(not k.startswith("test") for row in rows for k in row)
    output = tmp_path/"analysis"
    monitor.main([str(run),"--output",str(output)])
    assert (output/"epochs.csv").is_file()
    assert json.loads((output/"summary.json").read_text())["completed_epochs"] == 3




def test_measured_timing_preferred_over_log_intervals(tmp_path):
    run, folder = make_run(tmp_path)
    journal = folder/"epoch_metrics_rep_001.jsonl"
    record = {"repetition":1,"seed":42,"epoch":1,"acc_validation":1/3,
              "timing_epoch_seconds":21., "timing_batch_median_seconds":7.}
    journal.write_text(json.dumps(record)+"\n")
    _, conditions, rows, issues = monitor.collect(run)
    assert not issues
    assert conditions[0]["seconds_per_epoch"] == 21.
    assert conditions[0]["seconds_per_batch"] == 7.
    assert conditions[0]["epoch_timing_source"] == "measured_epoch"
    assert rows[0]["training_accuracy_aggregation"] == "online_sample_mean_expected_accuracy"


def test_paired_contrasts_require_exact_full_budget_and_shared_seeds():
    plan = {"fixed_parameters": {"epochs": 2}}
    rows = []
    for trial, seed, l2, gpu, values, source in [
        ("a", 42, 0., "0", [.3,.4], "npz"),
        ("b", 42, .001, "1", [.4,.6], "npz"),
        ("c", 43, 0., "0", [.3,.4], "npz"),
        ("d", 43, .001, "0", [.5,.8], "log_rounded"),
        ("e", 44, .001, "0", [.9], "journal"),
    ]:
        for i, v in enumerate(values, 1):
            rows.append(dict(trial_id=trial, repetition=1, seed=seed, epoch=i,
                             learning_rate=.01, reg_neurons=l2, gpu=gpu,
                             acc_validation=v, source=source))
    repetitions = monitor.repetition_summary(rows, plan)
    contrast, = monitor.paired_comparisons(repetitions)
    assert contrast["shared_seeds"] == [42]
    assert contrast["mean_best_validation_delta"] == pytest.approx(.2)
    assert contrast["different_gpu_seeds"] == [42]
    assert not repetitions[-1]["full_budget"]


def test_research_zip_stable_identity_and_exact_conflicts(tmp_path):
    import hashlib
    import zipfile
    run, folder = make_run(tmp_path)
    journal = folder/"epoch_metrics_rep_001.jsonl"
    journal.write_text(json.dumps({"repetition":1,"seed":42,"epoch":1,
                                  "acc_validation":.333,"timing_epoch_seconds":21.,
                                  "validation_test_accuracy":.99,"train_online_test_loss":.1})+"\n")
    np.savez(folder/"braille_reading_rsnn_12_rep_1.npz", repetition=1,
             loss_train=[2.,1.8,1.7], acc_validation=[.4,.38,.45],
             timing_epoch_seconds=[np.nan,np.nan,np.nan],
             validation_test_accuracy=[.99]*3, test_accuracy=.99,
             repository_commit="abc123", split_fingerprint="split")
    before = sorted(str(p.relative_to(run)) for p in run.rglob("*"))
    first, second = tmp_path/"first.zip", tmp_path/"second.zip"
    monitor.export_research(run, first)
    monitor.export_research(run, second)
    def read(path):
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read("manifest.json"))
            for name, digest in manifest["sha256"].items():
                assert hashlib.sha256(z.read(name)).hexdigest() == digest
            rows = [json.loads(line) for line in z.read("epochs.jsonl").splitlines()]
            reps = json.loads(z.read("repetitions.json"))
            issues = json.loads(z.read("issues.json"))
            return rows,reps,issues
    rows,reps,issues = read(first)
    assert rows[0]["timing_epoch_seconds"] == 21
    assert rows[0]["timing_source"] == "measured_epoch"
    assert rows[1]["timing_epoch_seconds"] == 30
    assert rows[1]["timing_source"] == "log_interval"
    assert rows[2]["timing_source"] == "unavailable"
    assert rows[0]["exact_conflict"] and not reps[0]["exact_full_budget"]
    assert any("conflicting exact acc_validation" in issue for issue in issues)
    assert reps[0]["condition_status"] == "RUNNING"
    assert reps[0]["full_budget"]
    assert reps[0]["provenance"]["repository_commit"] == "abc123"
    assert all("validation_test_accuracy" not in row and "train_online_test_loss" not in row for row in rows)
    assert [r["epoch_id"] for r in rows] == [r["epoch_id"] for r in read(second)[0]]
    assert sorted(str(p.relative_to(run)) for p in run.rglob("*")) == before
    with pytest.raises(ValueError):
        monitor.export_research(run,run/"bad.zip")


def test_historical_npz_group_and_ordinary_exports(tmp_path):
    import zipfile
    group = tmp_path/"results"/"hpo_group"
    folder = group/"trial_a"
    folder.mkdir(parents=True)
    (folder/"experiment_parameters.json").write_text(json.dumps({"epochs":2,"letters":["A","B","C"],"repetitions":1,"seed":42}))
    np.savez(folder/"braille_reading_rsnn_12_rep_1.npz", repetition=1, nb_epochs=2,
             loss_train=[2.,1.], acc_train=[.3,.5], acc_validation=[.4,.6],
             acc_test=[.9,.9], test_accuracy=.9)
    for source in (group,folder):
        out = tmp_path/(source.name+".zip")
        monitor.export_research(source,out)
        with zipfile.ZipFile(out) as z:
            rows = [json.loads(line) for line in z.read("epochs.jsonl").splitlines()]
            assert len(rows)==2 and rows[0]["seed"] is None
            assert rows[0]["timing_source"]=="unavailable"
            assert "acc_test" not in rows[0]
            assert json.loads(z.read("repetitions.json"))[0]["exact_full_budget"]


def test_duplicate_and_corrupt_journal(tmp_path):
    run, folder = make_run(tmp_path)
    p = folder/"epoch_metrics_rep_001.jsonl"
    line = json.dumps({"repetition":1,"seed":42,"epoch":1,"acc_validation":.4})+"\n"
    p.write_text(line+line)
    _,_,rows,issues = monitor.collect(run)
    assert any("Duplicate journal epoch" in issue for issue in issues)
    assert all(row["source"]=="log_rounded" for row in rows)
    p.write_text(line+"{broken}\n")
    _,_,_,issues = monitor.collect(run)
    assert issues


def test_monitor_eta_display_in_minutes_preserves_export_hours(tmp_path, capsys):
    run, _ = make_run(tmp_path)
    _, conditions, _, _ = monitor.collect(run)
    assert conditions[0]["remaining_hours_at_current_rate"] == pytest.approx(30 / 3600)
    monitor.main([str(run)])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("ETA min")
    assert lines[1].split()[-1] == "0.50"

    # No timing observations: retain the missing-value marker.
    log = tmp_path / "logs" / run.name / "fixed_001" / "training_log_fixed_001.txt"
    log.unlink()
    monitor.main([str(run)])
    assert capsys.readouterr().out.splitlines()[1].split()[-1] == "-"


def test_gradient_scalar_export_does_not_expose_raw_arrays(tmp_path):
    import zipfile
    run, folder = make_run(tmp_path)
    plan=json.loads((run/"experiment_plan.json").read_text())
    plan["fixed_parameters"]["gradient_sample_interval"]=5
    (run/"experiment_plan.json").write_text(json.dumps(plan))
    np.savez(folder/"braille_reading_rsnn_12_rep_1.npz",repetition=1,
             loss_train=[2.,1.8,1.7],acc_validation=[1/3,.38,.45],gradient_sample_interval=5,
             gradient_sampled=[True,False,True],
             gradient_input_classification_l2_norm=[1.,np.nan,2.],
             gradient_input_classification_l2_cosine=[-.5,np.nan,np.nan],
             gradient_input_raw_tensor=np.ones((3,2,2)))
    out=tmp_path/"gradient.zip"
    monitor.export_research(run,out)
    with zipfile.ZipFile(out) as z:
        rows=[json.loads(line) for line in z.read("epochs.jsonl").splitlines()]
        plan=json.loads(z.read("experiment_plan.json"))
    assert plan["fixed_parameters"]["gradient_sample_interval"]==5
    assert [r["gradient_sampled"] for r in rows]==[True,False,True]
    assert [r["gradient_input_classification_l2_norm"] for r in rows]==[1.,None,2.]
    assert all("gradient_input_raw_tensor" not in r for r in rows)


def test_joint_l1_export_keeps_factor_and_actual_coefficient(tmp_path):
    import zipfile
    run, folder = make_run(tmp_path)
    path=run/"experiment_plan.json"
    plan=json.loads(path.read_text())
    plan["conditions"][0]["reg_spikes"]=.015
    path.write_text(json.dumps(plan))
    (folder/"experiment_parameters.json").write_text(json.dumps({"reg_spikes":.015}))
    journal=folder/"epoch_metrics_rep_001.jsonl"
    journal.write_text(json.dumps({"repetition":1,"seed":42,"epoch":1,"acc_validation":.4,
                                   "reg_spikes_coefficient":.015,"reg_neurons_coefficient":0})+"\n")
    _,conditions,rows,issues=monitor.collect(run)
    assert not issues and conditions[0]["reg_spikes"]==.015
    assert all(r["reg_spikes"]==.015 for r in rows)
    out=tmp_path/"joint.zip"
    monitor.export_research(run,out)
    with zipfile.ZipFile(out) as z:
        assert json.loads(z.read("conditions.json"))[0]["reg_spikes"]==.015
        assert json.loads(z.read("epochs.jsonl").splitlines()[0])["reg_spikes_coefficient"]==.015
    journal.write_text(journal.read_text().replace("0.015","0.15"))
    assert any("reg_spikes_coefficient mismatch" in i for i in monitor.collect(run)[3])


def test_group_and_direct_trial_use_same_log_timing(tmp_path):
    import zipfile
    group = tmp_path / "results" / "hpo_group"
    trial = group / "trial_a"
    trial.mkdir(parents=True)
    (trial/"experiment_parameters.json").write_text(json.dumps({
        "epochs": 2, "letters": ["A", "B", "C"], "repetitions": 1,
        "repetition_seeds": [42]}))
    np.savez(trial/"braille_reading_rsnn_12_rep_1.npz", repetition=1, nb_epochs=2,
             loss_train=[2., 1.], acc_train=[.3, .5], acc_validation=[.4, .6])
    log_dir = tmp_path / "logs" / group.name / trial.name
    log_dir.mkdir(parents=True)
    (log_dir/"training_log_trial_a.txt").write_text(
        "2026-12-10 11:00:00,000 - INFO - Repetition training seed: 42; fixed split seed: 42\n"
        "2026-12-10 11:00:30,000 - INFO - Epoch 1/2 complete - Train 30.00%, Validation 40.00%, Mean loss: 2.0\n"
        "2026-12-10 11:01:00,000 - INFO - Epoch 2/2 complete - Train 50.00%, Validation 60.00%, Mean loss: 1.0\n")
    histories = []
    for source in (group, trial):
        out = tmp_path/(source.name+".zip")
        monitor.export_research(source, out)
        with zipfile.ZipFile(out) as z:
            rows = [json.loads(line) for line in z.read("epochs.jsonl").splitlines()]
            assert not json.loads(z.read("issues.json"))
            assert [r["acc_validation"] for r in rows] == [.4, .6]
            assert [r["timing_source"] for r in rows] == ["unavailable", "log_interval"]
            assert rows[1]["timing_epoch_seconds"] == 30.
            assert rows[1]["metric_sources"]["timing_epoch_seconds"] == "log_rounded"
            histories.append(rows)
    assert all(a["epoch_id"] != b["epoch_id"] for a,b in zip(*histories))


def test_non_grid_log_folder_preserves_ordinary_and_custom_layout(tmp_path):
    ordinary = tmp_path/"results"/"ordinary"
    assert monitor.non_grid_log_folder(ordinary, ordinary) == tmp_path/"logs"/"ordinary"
    group = tmp_path/"custom"/"group"
    trial = group/"trial_a"
    assert monitor.non_grid_log_folder(group, trial) == tmp_path/"logs"/"group"/"trial_a"


@pytest.mark.parametrize("controlled_scope", [True, False])
def test_failure_marker_dominates_complete_epoch_artifacts(tmp_path, controlled_scope):
    import zipfile
    run, folder = make_run(tmp_path)
    (folder/"experiment_parameters.json").write_text(json.dumps({
        "epochs": 3, "repetitions": 1, "repetition_seeds": [42]}))
    np.savez(folder/"braille_reading_rsnn_12_rep_1.npz", repetition=1,
             loss_train=[2., 1.8, 1.7], acc_validation=[1/3, .38, .45])
    (folder/"failed_rep_0.json").write_text(json.dumps({
        "repetition": 0, "stage": "evaluation", "error": "fixture"}))
    source = run if controlled_scope else folder
    output = tmp_path/"failed.zip"
    monitor.export_research(source, output)
    with zipfile.ZipFile(output) as z:
        rows = [json.loads(line) for line in z.read("epochs.jsonl").splitlines()]
        rep, = json.loads(z.read("repetitions.json"))
        condition, = json.loads(z.read("conditions.json"))
        issues = json.loads(z.read("issues.json"))
    assert len(rows) == 3 and all(row["repetition_failed"] for row in rows)
    # Exact coverage is not the same as successful finalization.
    assert rep["full_budget"] and rep["exact_full_budget"]
    assert rep["repetition_status"] == condition["status"] == "FAILED"
    assert any("failed_rep_0.json" in issue for issue in issues)
    if controlled_scope:
        summaries = monitor.repetition_summary(rows, json.loads((run/"experiment_plan.json").read_text()))
        assert summaries[0]["repetition_failed"]
        assert monitor.paired_comparisons(summaries) == []
