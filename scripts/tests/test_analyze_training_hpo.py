"""Offline HPO diagnostics: no training, NNI manager or GPU."""
import json
import sqlite3
import zipfile

import numpy as np
import pytest

from scripts import analyze_training_hpo as analysis


def profile():
    return {"id": "test", "params": {"trialCommand":
            "python -m worker --group group --seeds 42 43 --letters G H --epochs 3"}}


def example():
    jobs = [{"trialJobId": "a", "status": "SUCCEEDED", "sequenceId": 0},
            {"trialJobId": "b", "status": "SUCCEEDED", "sequenceId": 1}]
    trials, curves = [], []
    for tid, lr in (("a", .01), ("b", .1)):
        trials.append({"trial_id": tid, "seeds": [42, 43], "learning_rate": lr,
                       "objective": {"default": .625}})
        for rep, v in [(1, [.5, .75, .5]), (2, [.5, .25, .5])]:
            curves.append({"trial_id": tid, "learning_rate": lr, "nb_hidden": 3,
                           "repetition": rep, "training_accuracy": [.5]*3,
                           "validation_accuracy": v, "training_loss": [2, 1, np.log(2)]})
    return jobs, trials, curves


def test_analysis_duplicate_curves_and_null():
    jobs, trials, curves = example()
    summary, ts, reps, epochs = analysis.analyze(profile(), jobs, trials, curves, [], 4)
    assert summary["included_trials"] == 2
    assert summary["included_epochs"] == 12
    assert summary["mean_objective"] == pytest.approx(.625)
    assert summary["by_seed"]["43"]["largest_identical_accuracy_group"] == 2
    assert summary["final_loss_near_log_classes"] == 4
    assert reps[1]["first_best_epoch"] == 1
    assert reps[1]["last_best_epoch"] == 3
    assert analysis.chance_max_expectation(1, 2, 2) == pytest.approx(.75)


def test_analysis_excludes_bad_objective():
    jobs, trials, curves = example()
    trials[1]["objective"]["default"] = .9
    summary, *_ = analysis.analyze(profile(), jobs, trials, curves, [])
    assert summary["included_trials"] == 1
    assert "differs" in summary["issues"][0]


def test_read_db_and_local_npz(tmp_path):
    db_path = tmp_path / "nni.sqlite"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE ExperimentProfile (params text, id text, revision integer)")
        db.execute("INSERT INTO ExperimentProfile VALUES (?, ?, ?)",
                   (json.dumps(profile()["params"]), "test", 1))
        db.execute("CREATE TABLE TrialJobEvent (trialJobId text, event text, sequenceId integer, timestamp integer)")
        db.executemany("INSERT INTO TrialJobEvent VALUES (?, ?, ?, ?)",
                       [("a", "RUNNING", 0, 0), ("a", "SUCCEEDED", 0, 60000),
                        ("b", "RUNNING", 1, 10)])
    p, jobs = analysis.read_nni_database(db_path, "test")
    _, trials, curves = example()
    folder = tmp_path / "group/a"
    folder.mkdir(parents=True)
    (folder / "hpo_summary.json").write_text(json.dumps(trials[0]))
    for r in curves[:2]:
        np.savez(folder / f"braille_reading_rsnn_3_neurons_GH_rep_{r['repetition']}.npz",
                 learning_rate=r["learning_rate"], nb_hidden=3, repetition=r["repetition"],
                 acc_train=r["training_accuracy"], acc_validation=r["validation_accuracy"],
                 loss_train=r["training_loss"])
    t, c, issues = analysis.read_local(p, jobs, tmp_path)
    assert not issues and len(t) == 1 and len(c) == 2
    summary, *_ = analysis.analyze(p, jobs, t, c, issues)
    assert summary["best_trial"]["duration_minutes"] == 1
    assert summary["job_status_counts"] == {"SUCCEEDED": 1, "RUNNING": 1}


def test_snapshot_cli_writes_archive(tmp_path):
    jobs, trials, curves = example()
    source = tmp_path / "snapshot.zip"
    with zipfile.ZipFile(source, "w") as archive:
        for name, value in [("experiment", profile()), ("trial_jobs", jobs),
                            ("completed_trials", trials), ("learning_curves", curves),
                            ("skipped", [])]:
            archive.writestr(name + ".json", json.dumps(value))
    output = tmp_path / "analysis"
    analysis.main(["--snapshot", str(source), "--output", str(output), "--no-plots"])
    with zipfile.ZipFile(output.with_suffix(".zip")) as archive:
        assert set(archive.namelist()) == {"summary.json", "trials.csv", "repetitions.csv", "epochs.csv"}
        assert json.loads(archive.read("summary.json"))["included_trials"] == 2


def test_expected_accuracy_fractional_grid_and_diagnostics():
    jobs, trials, curves = example()
    p = profile()
    p["params"]["trialCommand"] += " --evaluation-metric expected_accuracy"
    for r in curves:
        r["evaluation_metric"] = "expected_accuracy"
        r["validation_accuracy"] = [.5, .625, .5]
        r["loss_objective_version"] = "bptt_batch_mean_l2_v2"
        r["diagnostics"] = {
            "loss_train_classification": [1., .8, np.log(2)],
            "validation_tie_fraction": [.8, .5, .4],
            "validation_accuracy_expected_per_class": [[.5, None]]*3,
        }
    for trial in trials:
        trial["objective"]["default"] = .625
        trial["evaluation_metric"] = "expected_accuracy"
    summary, _, reps, epochs = analysis.analyze(p, jobs, trials, curves, [], 4)
    assert summary["included_trials"] == 2
    assert summary["evaluation_metric"] == "expected_accuracy"
    assert summary["all_tied_expected_accuracy"] == .5
    assert "independent_guess_null" not in summary
    assert summary["final_classification_loss_near_log_classes"] == 4
    assert reps[0]["validation_tie_fraction_at_best_epoch"] == .5
    assert epochs[0]["validation_accuracy_expected_per_class"] == [.5, None]
