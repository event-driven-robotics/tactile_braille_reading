"""HPO contract without the optional NNI manager or GPU."""
import math
from unittest.mock import Mock, patch

import pytest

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


def test_quick_config():
    args = launcher.parse_arguments(["--quick"])
    assert (args.max_trials, args.epochs, args.seeds, args.concurrency) == (2, 2, [42], 2)


@pytest.mark.parametrize("argv", [
    ["--min-lr", "0"], ["--max-lr", "0.0001"],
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
    assert (tmp_path / "results/experiment/trial/hpo_summary.json").is_file()
