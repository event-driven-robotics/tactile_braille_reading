"""Pure orchestration tests: no CUDA, NNI manager, or dataset required."""
import json
from pathlib import Path

import pytest

from utils.nni_binary_joint_hpo import (
    aggregate, build_manifest, check_pair_provenance, parse_launch, run_trial, select_pairs, validate_sample,
)


def test_pairs_and_defaults():
    pairs = select_pairs(42)
    assert pairs == select_pairs(42)
    assert len(pairs) == 3 and all(len(p) == 2 for p in pairs)
    assert len(set(sum(pairs, []))) == 6
    m = build_manifest(parse_launch([]), "test")
    assert m["max_trial_number"] == 1000
    assert m["fixed_parameters"]["epochs"] == 50
    assert m["fixed_parameters"]["nb_hidden"] == 3
    assert m["fixed_parameters"]["early_stop_epochs"] == 0
    assert m["fixed_parameters"]["eprop"] is False
    assert m["fixed_parameters"]["evaluation_metric"] == "expected_accuracy"
    assert m["tuner_name"] == "TPE"
    assert m["schema_version"] == 2
    assert m["fixed_parameters"]["dtype"] == "float32"
    assert m["fixed_parameters"]["allow_autapses"] is False


def test_quick_and_controls():
    m = build_manifest(parse_launch(["--quick", "--control", "zero-both"]), "test")
    assert m["max_trial_number"] == 2 and m["fixed_parameters"]["epochs"] == 2
    assert len(m["pairs"]) == 3
    assert validate_sample({"learning_rate": .01, "reg_spikes": 0, "reg_neurons": 0},
                           m["search_space"])["reg_neurons"] == 0
    with pytest.raises(ValueError):
        validate_sample({"learning_rate": .01, "reg_spikes": .001, "reg_neurons": 0},
                        m["search_space"])


@pytest.mark.parametrize("scores", [[.5, .6], [.5, .6, float("nan")], [.5, .6, 1.1]])
def test_bad_objective(scores):
    with pytest.raises((ValueError, RuntimeError)):
        aggregate([{"validation_accuracy": x} for x in scores])


def test_trial_all_pairs(tmp_path):
    m = build_manifest(parse_launch(["--quick", "--cpu"]), "test")
    m["repo_root"] = str(tmp_path)
    sample = {"learning_rate": .01, "reg_spikes": .001, "reg_neurons": .002}
    m["data_sha256"] = "a" * 64
    calls, progress = [], []

    def fake_train(**kwargs):
        calls.append(kwargs)
        score = [.5, .75, 1.0][len(calls) - 1]
        folder = tmp_path / "results" / "test" / kwargs["trial_id"]
        folder.mkdir(parents=True)
        pair = kwargs["overrides"]["letters"]
        data = {"dataset_identifier": "sha256:" + m["data_sha256"],
                "preprocessing_identifier": "preprocess-" + "".join(pair),
                "split_fingerprint": "split-" + "".join(pair),
                "split_seed": m["split_seed"],
                "preprocessing": {"channel_base": 0, "class_map": [
                    {"class_id": i, "letter": letter} for i, letter in enumerate(pair)]}}
        (folder / "data_manifest_rep_0.json").write_text(json.dumps(data))
        (folder / "hpo_summary.json").write_text(json.dumps({"repetitions": [{
            "epochs_completed": 2, "best_epoch": 1, "validation_accuracy": score,
            "test_accuracy": 1 - score, "metrics_schema_version": 5,
            "class_labels": pair, "evaluation_metric": "expected_accuracy",
            "repetition_seed": kwargs["seeds"][0], "split_seed": m["split_seed"],
            "dtype": "float32", "allow_autapses": False,
            "reg_spikes_coefficient": .001, "reg_neurons_coefficient": .002,
            **{k: data[k] for k in ("dataset_identifier", "preprocessing_identifier", "split_fingerprint")},
        }]}))
        return {"default": score}

    final = run_trial(m, sample, "trial1", train=fake_train, report=progress.append)
    assert final["default"] == .75
    assert [c["overrides"]["letters"] for c in calls] == m["pairs"]
    assert [c["seeds"][0] for c in calls] == m["training_seeds"]
    assert all(c["learning_rate"] == .01 and c["overrides"]["reg_spikes"] == .001
               and c["overrides"]["reg_neurons"] == .002 for c in calls)
    assert [p["completed_pairs"] for p in progress] == [1, 2, 3]
    assert "test_accuracy" not in json.dumps(final)
    assert (tmp_path / "results/test/trial1/joint_summary.json").is_file()
    with pytest.raises(FileExistsError):
        run_trial(m, sample, "trial1", train=fake_train)


def test_incomplete_pair_fails(tmp_path):
    m = build_manifest(parse_launch(["--quick", "--cpu"]), "test")
    m["repo_root"] = str(tmp_path)
    sample = {"learning_rate": .01, "reg_spikes": .001, "reg_neurons": .002}

    def fake_train(**kwargs):
        folder = tmp_path / "results" / "test" / kwargs["trial_id"]
        folder.mkdir(parents=True)
        (folder / "hpo_summary.json").write_text(json.dumps({"repetitions": [{
            "epochs_completed": 1, "best_epoch": 1, "validation_accuracy": .5,
        }]}))
        return {"default": .5}

    with pytest.raises(RuntimeError, match="Incomplete"):
        run_trial(m, sample, "trial1", train=fake_train)
    assert not (tmp_path / "results/test/trial1/joint_summary.json").exists()


def test_source_declaration():
    with pytest.raises(SystemExit):
        parse_launch(["--source-channel-base", "0"])
    a = parse_launch(["--source-channel-base", "0", "--source-schema-provenance", "audited import"])
    assert build_manifest(a, "test")["fixed_parameters"]["source_channel_base"] == 0


def test_reject_legacy_metric_schema():
    with pytest.raises(RuntimeError, match="metrics_schema_version"):
        check_pair_provenance({"metrics_schema_version": 4}, {},
                              {"split_seed": 42}, ["A", "B"], 42,
                              {"reg_spikes": .001, "reg_neurons": .002})
