"""HPO contract without the optional NNI manager or GPU."""
import json
import logging
import pickle
import random
import shlex
import sys
from types import SimpleNamespace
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


def test_joint_search_space_and_trial_command():
    args = launcher.parse_arguments(["--nb-hidden-choices", "3", "4", "5"])
    spec = launcher.build_spec(args, "group")
    assert spec["search_space"] == {
        "learning_rate": {"_type": "loguniform", "_value": [0.001, 1.0]},
        "nb_hidden": {"_type": "choice", "_value": [3, 4, 5]},
    }
    command = shlex.split(spec["trial_command"])
    assert "--nb-hidden" not in command
    i = command.index("--nb-hidden-choices")
    assert command[i+1:i+4] == ["3", "4", "5"]
    fixed = launcher.build_spec(launcher.parse_arguments(["--nb-hidden", "5"]), "group")
    assert "nb_hidden" not in fixed["search_space"]
    command = shlex.split(fixed["trial_command"])
    assert command[command.index("--nb-hidden")+1] == "5"


@pytest.mark.parametrize("size", [3, 4, 5])
def test_trial_cli_passes_sampled_hidden_count(size, tmp_path, monkeypatch):
    nni = SimpleNamespace(get_next_parameter=lambda: {"learning_rate": 0.1, "nb_hidden": size},
                          get_trial_id=lambda: "trial", report_intermediate_result=Mock(),
                          report_final_result=Mock())
    monkeypatch.setitem(sys.modules, "nni", nni)
    args = launcher.parse_arguments(["--cpu", "--nb-hidden-choices", "3", "4", "5",
                                     "--encoded-data", str(tmp_path / "data.pkl")])
    command = shlex.split(launcher.build_spec(args, "group")["trial_command"])
    monkeypatch.setattr(sys, "argv", command[2:])
    with patch.object(backbone, "train_and_evaluate", return_value={"default": 0.7}) as train:
        backbone.main()
    assert train.call_args.kwargs["overrides"]["nb_hidden"] == size
    nni.report_final_result.assert_called_once_with({"default": 0.7})


@pytest.mark.parametrize("sampled", [{}, {"nb_hidden": 2}, {"nb_hidden": 6},
                                    {"nb_hidden": 4.0}, {"nb_hidden": True}])
def test_invalid_sampled_hidden_count(sampled):
    with pytest.raises(ValueError):
        backbone.resolve_hidden_count(sampled, None, [3, 4, 5])


def test_fixed_hidden_count():
    assert backbone.resolve_hidden_count({"learning_rate": 0.1}, 4, None) == 4


def test_quick_config():
    args = launcher.parse_arguments(["--quick"])
    assert (args.max_trials, args.epochs, args.seeds, args.concurrency) == (2, 2, [42], 2)


@pytest.mark.parametrize("argv", [
    ["--min-lr", "0"], ["--max-lr", "0.0001"],
    ["--gpu-indices", "0"], ["--seeds", "42", "42"],
    ["--nb-hidden-choices", "3"], ["--nb-hidden-choices", "3", "3"],
    ["--nb-hidden-choices", "0", "4"], ["--nb-hidden-choices", "-1", "3"],
    ["--nb-hidden", "3", "--nb-hidden-choices", "4", "5"],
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
        assert kwargs["parameter_overrides"]["nb_hidden"] == 4
        assert kwargs["parameter_overrides"]["validation"] is True
        assert kwargs["parameter_overrides"]["early_stop_epochs"] == 0
        for score in [0.9, 0.5, 0.55]:
            kwargs["intermediate_result_callback"](
                {"validation_accuracy": score, "training_accuracy": 0.9})
            kwargs["repetition_result_callback"](row(score, 0.8))
        return 0.9

    with patch.object(backbone, "run_training", side_effect=fake_training):
        result = backbone.train_and_evaluate(
            learning_rate=0.1, encoded_data=data, repo_root=tmp_path,
            group="experiment", trial_id="trial", overrides={"nb_hidden": 4},
            report_intermediate_result=reporter)
    assert result["default"] == pytest.approx(0.65)
    assert reporter.call_count == 3
    assert reporter.call_args.args[0]["default"] == pytest.approx(0.65)
    assert not any("test" in key for key in reporter.call_args.args[0])
    summary = json.loads((tmp_path / "results/experiment/trial/hpo_summary.json").read_text())
    assert summary["nb_hidden"] == 4



def test_strict_evaluation_does_not_hide_nonfinite_outputs(monkeypatch):
    from utils import validate_snn as validation

    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, pin_memory=False)
        return DataLoader(*args, **kwargs)

    monkeypatch.setattr(validation, "DataLoader", loader)
    monkeypatch.setattr(validation, "run_snn", lambda **kwargs: (
        torch.full((2, 1, 2), float("nan")), []))
    dataset = TensorDataset(torch.ones((2, 1, 2)), torch.tensor([0, 1]))
    params = {"device": torch.device("cpu"), "batch_size": 2,
              "eprop": False, "strict_training": True}
    with pytest.raises(FloatingPointError):
        validation.compute_classification_accuracy(dataset, [], params)


def test_real_hpo_pipeline_reuses_splits_and_seeds(tmp_path, monkeypatch):
    """Run two tiny actual CPU trials to check repeatability across LRs."""
    from utils import nni_braille_reading_rsnn as pipeline
    from utils import train_snn as training
    from utils import validate_snn as validation

    data = tmp_path / "encoded.pkl"
    labels = ["G"] * 10 + ["H"] * 10
    payload = {
        "letter": labels,
        "taxel_data": [np.zeros((1, 1)) for _ in labels],
        "fa_spikes": [np.array([[0.001, 1], [0.003, 1]]) if label == "G"
                      else np.empty((0, 2)) for label in labels],
        "sa_spikes": [np.array([[0.002, 1], [0.004, 1]]) if label == "H"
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
    observed_sizes = []
    actual = pipeline.build_and_train

    def observed_training(**kwargs):
        observed_sizes.append(kwargs["params"]["nb_hidden"])
        observations.append((
            torch.get_rng_state().clone(),
            [tuple(t.clone() for t in kwargs[key].tensors)
             for key in ("ds_train", "ds_validation", "ds_test")],
        ))
        return actual(**kwargs)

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
            for lr, size, trial in [(0.01, 3, "a"), (0.1, 5, "b")]:
                result = backbone.train_and_evaluate(
                    learning_rate=lr, encoded_data=data, repo_root=tmp_path,
                    group="actual", trial_id=trial, seeds=(42, 43), split_seed=42,
                    overrides={"epochs": 1, "nb_hidden": size, "max_time": 8, "selected_channels": [0],
                               "batch_size": 16, "cuda": False},
                )
                summary = json.loads((tmp_path / "results/actual" / trial /
                                      "hpo_summary.json").read_text())
                assert len(summary["repetitions"]) == 2
                assert summary["nb_hidden"] == size
                assert result["default"] == pytest.approx(
                    np.mean([r["validation_accuracy"] for r in summary["repetitions"]]))
                assert "test_accuracy" not in result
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
    assert observed_sizes == [3, 3, 5, 5]
    assert not torch.equal(observations[0][0], observations[1][0])
    assert torch.equal(observations[0][0], observations[2][0])
    assert torch.equal(observations[1][0], observations[3][0])
    for _, splits in observations[1:]:
        for first, later in zip(observations[0][1], splits):
            assert all(torch.equal(a, b) for a, b in zip(first, later))
