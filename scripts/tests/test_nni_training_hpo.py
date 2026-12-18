"""HPO contract without the optional NNI manager or GPU."""
import json
import logging
import math
import pickle
import random
import shlex
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts import nni_training_param_optimization as launcher
from utils import nni_training_param_optimization_backbone as backbone


def row(val, test):
    return {"validation_accuracy": val, "training_accuracy": 0.9,
            "test_accuracy": test, "training_loss": 0.3}


def test_default_config_and_gpu_slots():
    args = launcher.parse_arguments([])
    spec = launcher.build_spec(args, "group")
    assert spec["search_space"] == {"learning_rate": {"_type": "loguniform", "_value": [0.001, 1.0]}}
    assert spec["tuner_name"] == "TPE"
    assert spec["trial_concurrency"] == 4
    assert spec["trial_gpu_number"] == 1
    assert spec["gpu_indices"] == [0, 1]
    assert spec["max_trial_number_per_gpu"] == 2
    assert args.letters == ["G", "H"] and args.seeds == [42, 43, 44]
    assert args.train_eval_interval == 0
    command = shlex.split(spec["trial_command"])
    assert command[command.index("--train-eval-interval") + 1] == "0"


@pytest.mark.parametrize("interval", [0, 1, 5, 10])
def test_hpo_train_evaluation_interval_override(interval):
    args = launcher.parse_arguments(["--train-eval-interval", str(interval)])
    command = shlex.split(launcher.build_spec(args, "group")["trial_command"])
    assert command[command.index("--train-eval-interval") + 1] == str(interval)


def test_encoding_hpo_disables_fixed_weight_training_evaluation():
    from utils.nni_encoding_param_optimization_backbone import FIXED_TRAINING_PARAMS
    assert FIXED_TRAINING_PARAMS["train_eval_interval"] == 0
    assert FIXED_TRAINING_PARAMS["validation"] is True


def test_quick_config():
    args = launcher.parse_arguments(["--quick"])
    assert (args.max_trials, args.epochs, args.seeds, args.concurrency) == (2, 2, [42], 2)


@pytest.mark.parametrize("argv", [
    ["--min-lr", "0"], ["--max-lr", "0.0001"], ["--train-eval-interval", "-1"],
    ["--gpu-indices", "0"], ["--seeds", "42", "42"],
])
def test_invalid_config(argv):
    with pytest.raises(SystemExit):
        launcher.parse_arguments(argv)


def test_mean_not_best_and_test_not_in_objective():
    result, diagnostics = backbone.aggregate_metrics([row(0.9, 0.1), row(0.5, 1.0), row(0.55, 0.8)], 3)
    assert result["default"] == pytest.approx(0.65)
    assert result["validation_std"] > 0
    assert diagnostics["test_accuracy"] == pytest.approx(1.9 / 3)
    other, _ = backbone.aggregate_metrics([row(0.9, 1), row(0.5, 0), row(0.55, 0)], 3)
    assert result == other and not any("test" in key for key in result)


def test_missing_or_invalid_repetitions_fail():
    with pytest.raises(RuntimeError):
        backbone.aggregate_metrics([row(0.8, 0.7)], 3)
    with pytest.raises(ValueError):
        backbone.aggregate_metrics([row(float("nan"), 0.7)], 1)


def test_trial_reuses_pipeline_and_reports_aggregate(tmp_path):
    data = tmp_path / "encoded.pkl"
    data.touch()
    reporter = Mock()

    def fake_training(**kwargs):
        assert kwargs["encoded_data_path"] == data
        assert kwargs["split_seed"] == 42
        assert kwargs["repetition_seeds"] == (42, 43, 44)
        assert kwargs["parameter_overrides"]["letters"] == ["G", "H"]
        assert kwargs["parameter_overrides"]["learning_rate"] == 0.1
        assert kwargs["parameter_overrides"]["validation"] is True
        assert kwargs["parameter_overrides"]["early_stop_epochs"] == 0
        assert kwargs["parameter_overrides"]["train_eval_interval"] == 0
        for score in [0.9, 0.5, 0.55]:
            kwargs["intermediate_result_callback"](
                {"validation_accuracy": score, "training_accuracy": 0.9})
            kwargs["repetition_result_callback"](row(score, 0.8))
        return 0.9

    with patch.object(backbone, "run_training", side_effect=fake_training):
        result = backbone.train_and_evaluate(
            learning_rate=0.1, encoded_data=data, repo_root=tmp_path,
            group="experiment", trial_id="trial", report_intermediate_result=reporter)
    assert result["default"] == pytest.approx(0.65)
    assert reporter.call_count == 3
    assert reporter.call_args.args[0]["default"] == pytest.approx(0.65)
    assert not any("test" in key for key in reporter.call_args.args[0])
    summary_path = tmp_path / "results/experiment/trial/hpo_summary.json"
    assert json.loads(summary_path.read_text())["train_eval_interval"] == 0



def test_strict_evaluation_does_not_hide_nonfinite_outputs(monkeypatch):
    from utils import validate_snn as validation

    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, pin_memory=False)
        return DataLoader(*args, **kwargs)

    monkeypatch.setattr(validation, "DataLoader", loader)
    monkeypatch.setattr(validation, "run_snn", lambda **kwargs: (
        torch.full((2, 1, 2), float("nan")), [torch.zeros((2, 1, 2)) for _ in range(3)]))
    dataset = TensorDataset(torch.ones((2, 1, 2)), torch.tensor([0, 1]))
    params = {"device": torch.device("cpu"), "batch_size": 2,
              "eprop": False, "strict_training": True}
    with pytest.raises(FloatingPointError):
        validation.compute_classification_accuracy(dataset, [], params)


@pytest.mark.parametrize("evaluation_metric,eprop_mode,quantize_weights", [
    ("legacy_accuracy", None, None),
    ("expected_accuracy", None, 8),
    ("expected_accuracy", "frenkel", 8),
    ("expected_accuracy", "bellec", None),
])
def test_real_hpo_pipeline_reuses_splits_and_seeds(tmp_path, monkeypatch, evaluation_metric,
                                                  eprop_mode, quantize_weights, *, instrumentation=False):
    """Run two tiny actual CPU trials to check repeatability across LRs."""
    from utils import nni_braille_reading_rsnn as pipeline
    from utils import train_snn as training
    from utils import validate_snn as validation

    data = tmp_path / "encoded.pkl"
    labels = ["G"] * 10 + ["H"] * 10 + ["I"] * 10
    payload = {
        "letter": labels,
        "taxel_data": [np.zeros((1, 1)) for _ in labels],
        "fa_spikes": [np.array([[0.001, 1], [0.003, 1]]) if label in {"G", "I"}
                      else np.empty((0, 2)) for label in labels],
        "sa_spikes": [np.array([[0.002, 1], [0.004, 1]]) if label in {"H", "I"}
                      else np.empty((0, 2)) for label in labels],
    }
    with data.open("wb") as handle:
        pickle.dump(payload, handle)

    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, pin_memory=False)
        return DataLoader(*args, **kwargs)

    monkeypatch.setattr(training, "DataLoader", loader)
    monkeypatch.setattr(validation, "DataLoader", loader)
    for name in ("plot_training_performance", "plot_training_performance_repetitive_runs",
                 "plot_confusion_matrix"):
        monkeypatch.setattr(pipeline, name, Mock())
    observations = []
    actual = pipeline.build_and_train
    original_evaluate = training.compute_classification_accuracy
    evaluations = []

    def counted_evaluate(*args, **kwargs):
        evaluations.append(kwargs["dataset"])
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(training, "compute_classification_accuracy", counted_evaluate)

    def observed_training(**kwargs):
        observations.append((
            torch.get_rng_state().clone(),
            [tuple(t.clone() for t in kwargs[key].tensors)
             for key in ("ds_train", "ds_validation", "ds_test")],
        ))
        evaluations.clear()
        train_split, validation_split = kwargs["ds_train"], kwargs["ds_validation"]
        params = kwargs["params"]
        if params["validation_samples"]:
            assert list(validation_split.validation_source_rows) == params["split_source_rows"]["validation"]
            assert not hasattr(train_split, "validation_source_rows")
            assert not hasattr(kwargs["ds_test"], "validation_source_rows")
        # More than one optimization batch, so this catches accidental M^2 evaluation.
        assert math.ceil(len(train_split) / params["batch_size"]) > 1
        result = actual(**kwargs)
        expected = []
        for epoch in range(1, params["epochs"] + 1):
            interval = params["train_eval_interval"]
            if interval and (epoch % interval == 0 or epoch == params["epochs"]):
                expected.append(train_split)
            expected.append(validation_split)
        assert len(evaluations) == len(expected)
        assert all(actual is wanted for actual, wanted in zip(evaluations, expected))
        return result

    monkeypatch.setattr(pipeline, "build_and_train", observed_training)
    logger = logging.getLogger("braille_training")
    old_handlers, old_level, old_propagate = logger.handlers, logger.level, logger.propagate
    old_dtype = torch.get_default_dtype()
    old_threads = torch.get_num_threads()
    numpy_state, python_state = np.random.get_state(), random.getstate()
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "")
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            for lr, trial in [(0.01, "a"), (0.1, "b")]:
                result = backbone.train_and_evaluate(
                    learning_rate=lr, encoded_data=data, repo_root=tmp_path,
                    group="actual", trial_id=trial, seeds=(42, 43), split_seed=42,
                    overrides={"epochs": 2, "max_time": 8, "selected_channels": [0],
                               "source_channel_base": 1,
                               "source_schema_provenance": "synthetic historical one-based fixture",
                               "batch_size": 5, "cuda": False, "letters": ["G", "H", "I"],
                               "evaluation_metric": evaluation_metric,
                               "train_eval_interval": 0 if eprop_mode == "bellec" else (1 if evaluation_metric == "legacy_accuracy" else 5),
                               "eprop": eprop_mode is not None, "eprop_mode": eprop_mode or "frenkel",
                               "linear_decay": eprop_mode is None, "synapse": False,
                               "quantize_weights": quantize_weights,
                               "validation_samples": instrumentation,
                               "gradient_sample_interval": 1 if instrumentation and eprop_mode is None else 0},
                )
                summary = json.loads((tmp_path / "results/actual" / trial /
                                      "hpo_summary.json").read_text())
                assert len(summary["repetitions"]) == 2
                assert result["default"] == pytest.approx(
                    np.mean([r["validation_accuracy"] for r in summary["repetitions"]]))
                assert "test_accuracy" not in result
                assert summary["evaluation_metric"] == evaluation_metric
                result_files = sorted((tmp_path / "results/actual" / trial).glob("braille_reading_rsnn_*_rep_*.npz"))
                assert len(result_files) == 2
                for file, repetition in zip(result_files, summary["repetitions"]):
                    with np.load(file, allow_pickle=False) as metrics:
                        assert metrics["metrics_schema_version"] == 5
                        assert metrics["training_loss_aggregation"] == "sample_weighted_batch_objective_mean"
                        assert metrics["classification_loss_aggregation"] == "sample_mean"
                        assert metrics["regularizer_aggregation"] == "sample_weighted_mean_of_batch_regularizers_not_dataset_objective"
                        assert metrics["training_accuracy_aggregation"] == "online_sample_mean_expected_accuracy"
                        assert metrics["train_epoch_accuracy_expected"].shape == (2,)
                        assert metrics["train_epoch_class_sample_count"].shape == (2, 3)
                        mask = metrics["train_epoch_evaluated"]
                        assert mask.tolist() == ([False, False] if eprop_mode == "bellec" else ([True, True] if evaluation_metric == "legacy_accuracy" else [False, True]))
                        np.testing.assert_array_equal(metrics["train_online_class_sample_count"][mask],
                                                      metrics["train_epoch_class_sample_count"][mask])
                        assert np.isnan(metrics["train_epoch_accuracy"][~mask]).all()
                        np.testing.assert_allclose(metrics["acc_train"], metrics["train_online_accuracy_expected"])
                        journal = file.parent / f"epoch_metrics_rep_{int(metrics['repetition']):03d}.jsonl"
                        rows = [json.loads(line) for line in journal.read_text().splitlines()]
                        assert [row["epoch"] for row in rows] == [1, 2]
                        assert metrics["split_fingerprint"].item() == rows[0]["split_fingerprint"]
                        assert int(metrics["repetition_seed"]) == rows[0]["seed"]
                        for timing_key in ("timing_epoch_seconds","timing_optimization_seconds","timing_batch_mean_seconds","timing_batch_median_seconds","timing_batch_count","timing_train_evaluation_seconds","timing_validation_seconds"):
                            values = metrics[timing_key]
                            assert values.shape == (2,) and np.isfinite(values).all() and (values >= 0).all()
                            np.testing.assert_array_equal(values,[r[timing_key] for r in rows])
                        assert metrics["timing_epoch_seconds"][0] > 0
                        timing_path = file.parent / f"repetition_timing_{int(metrics['repetition']):03d}.json"
                        timing = json.loads(timing_path.read_text())
                        assert timing["timing_source"] == "measured_repetition"
                        assert timing["duration_seconds"] == pytest.approx(sum(timing[k] for k in ("setup_seconds","training_call_seconds","selected_model_evaluation_seconds","finalization_seconds")))
                        assert timing["training_call_seconds"] >= sum(metrics["timing_epoch_seconds"])
                        assert timing["seed"] == rows[0]["seed"]
                        assert rows[0]["train_epoch_evaluated"] == bool(mask[0])
                        assert rows[0]["acc_train"] == pytest.approx(metrics["acc_train"][0])
                        assert rows[0]["acc_validation"] == pytest.approx(metrics["acc_validation"][0])
                        assert "test_accuracy" not in rows[0]
                        sample_path = file.parent / f"validation_samples_rep_{int(metrics['repetition']):03d}.jsonl"
                        if instrumentation:
                            captured = [json.loads(line) for line in sample_path.read_text().splitlines()]
                            assert [r["epoch"] for r in captured] == [1, 2]
                            assert all(r["sample_schema_version"] == 2 and r["preprocessing_identifier"] == metrics["preprocessing_identifier"].item() for r in captured)
                            assert all(r["split_fingerprint"] == metrics["split_fingerprint"].item() for r in captured)
                            np.testing.assert_array_equal([np.mean(r["expected_correctness"]) for r in captured], metrics["acc_validation"])
                        else:
                            assert not sample_path.exists()
                        if instrumentation and eprop_mode is None:
                            assert metrics["gradient_sampled"].tolist() == [True, True]
                            assert all(r["gradient_sampled"] is True for r in rows)
                        else:
                            assert "gradient_sampled" not in metrics
                        assert metrics["class_labels"].tolist() == ["G", "H", "I"]
                        assert metrics["validation_accuracy_expected_per_class"].shape == (2, 3)
                        assert metrics["train_online_margin_mean_per_class"].shape == (2, 3)
                        np.testing.assert_allclose(metrics["loss_train"], (
                            metrics["loss_train_classification"] + metrics["loss_train_reg_spikes"]
                            + metrics["loss_train_reg_neurons"]), rtol=1e-6, atol=1e-8)
                        assert metrics["loss_validation_classification"].shape == (2,)
                        if eprop_mode is not None:
                            assert np.all(metrics["loss_train_reg_spikes"] == 0)
                            assert np.all(metrics["loss_train_reg_neurons"] == 0)
                            assert np.isnan(metrics["reg_train_spikes_raw"]).all()
                            assert np.isnan(metrics["validation_output_silent_fraction"]).all()
                            assert metrics["score_type"] == "summed_membrane_softmax"
                        else:
                            assert metrics["score_type"] == "output_spike_count"
                        assert metrics["best_epoch"] == np.flatnonzero(metrics["acc_validation"] == metrics["acc_validation"].max())[-1] + 1
                        assert repetition["validation_accuracy"] == pytest.approx(metrics["acc_validation"].max())
                        if evaluation_metric == "expected_accuracy":
                            np.testing.assert_allclose(metrics["acc_validation"], metrics["validation_accuracy_expected"])
                        assert "test_accuracy_discrete" in metrics
                        assert "diagnostics_at_best_epoch" in repetition
    finally:
        torch.set_default_dtype(old_dtype)
        torch.set_num_threads(old_threads)
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        for handler in logger.handlers:
            if handler not in old_handlers:
                handler.close()
        logger.handlers, logger.level, logger.propagate = old_handlers, old_level, old_propagate
    assert len(observations) == 4
    assert not torch.equal(observations[0][0], observations[1][0])
    assert torch.equal(observations[0][0], observations[2][0])
    assert torch.equal(observations[1][0], observations[3][0])
    for _, splits in observations[1:]:
        for first, later in zip(observations[0][1], splits):
            assert all(torch.equal(a, b) for a, b in zip(first, later))


@pytest.mark.parametrize("eprop_mode,quantize_weights", [(None, 8), ("frenkel", 8), ("bellec", None)])
def test_real_hpo_pipeline_optional_instrumentation(tmp_path, monkeypatch, eprop_mode, quantize_weights):
    # Keep every accepted baseline case disabled; add separate opt-in coverage.
    test_real_hpo_pipeline_reuses_splits_and_seeds(
        tmp_path, monkeypatch, "expected_accuracy", eprop_mode, quantize_weights,
        instrumentation=True)
