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
