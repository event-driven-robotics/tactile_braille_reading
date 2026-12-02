"""NNI reporting contract, tested without an NNI service or training data."""
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from utils import nni_encoding_param_optimization_backbone as backbone
from utils.nni_braille_reading_rsnn import make_accuracy_metrics


def test_accuracy_payload_uses_validation_as_default():
    metrics = make_accuracy_metrics(validation_accuracy=0.75, training_accuracy=0.90)
    assert metrics == {
        "default": 0.75,
        "training_accuracy": 0.90,
        "validation_accuracy": 0.75,
    }


@pytest.mark.parametrize("name", ["validation_accuracy", "training_accuracy"])
@pytest.mark.parametrize("invalid", [-0.01, 1.01, float("nan"), float("inf")])
def test_accuracy_payload_rejects_invalid_values(name, invalid):
    kwargs = {"validation_accuracy": 0.75, "training_accuracy": 0.90}
    kwargs[name] = invalid
    with pytest.raises(ValueError):
        make_accuracy_metrics(**kwargs)


@pytest.mark.parametrize("scores", [(0.60, 0.80), (0.80, 0.70)])
def test_reports_all_intermediate_scores_and_returns_best_validation(scores):
    metrics = [
        make_accuracy_metrics(validation_accuracy=scores[0], training_accuracy=0.95),
        make_accuracy_metrics(validation_accuracy=scores[1], training_accuracy=0.85),
    ]
    best = max(metrics, key=lambda value: value["default"])
    report = Mock()

    def fake_run_training(**kwargs):
        for value in metrics:
            kwargs["intermediate_result_callback"](value)
        return best["default"]

    with patch.object(backbone, "run_training", side_effect=fake_run_training):
        result = backbone.train_and_evaluate(
            Path("encoded.pkl"), "trial-1", report_intermediate_result=report
        )
    assert result == best
    assert [call.args for call in report.call_args_list] == [(score,) for score in scores]


def test_rejects_mismatched_optimization_metric():
    metrics = make_accuracy_metrics(validation_accuracy=0.80, training_accuracy=0.85)

    def fake_run_training(**kwargs):
        kwargs["intermediate_result_callback"](metrics)
        return 0.70

    with patch.object(backbone, "run_training", side_effect=fake_run_training):
        with pytest.raises(RuntimeError, match="best reported validation accuracy"):
            backbone.train_and_evaluate(
                Path("encoded.pkl"), "trial-1", report_intermediate_result=Mock()
            )


def test_rejects_missing_intermediate_metrics():
    with patch.object(backbone, "run_training", return_value=0.75):
        with pytest.raises(RuntimeError, match="no accuracy metrics"):
            backbone.train_and_evaluate(
                Path("encoded.pkl"), "trial-1", report_intermediate_result=Mock()
            )
