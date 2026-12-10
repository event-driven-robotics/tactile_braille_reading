"""Multiclass score diagnostics and expected accuracy, without extra training passes."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils.classification_metrics import (
    ClassificationMetrics, expected_correctness, history_metadata,
    repetition_metric_summary, classification_window,
)
from utils import validate_snn as validation


def example():
    scores = torch.tensor([[4, 0, 1, 2], [4, 0, 4, 0], [1, 5, 0, 5],
                           [0, 0, 0, 0], [1, 2, 3, 4]], dtype=torch.float64)
    labels = torch.tensor([0, 2, 0, 3, 1])
    hidden = torch.ones(5, 3, 2)
    return scores, labels, hidden


def test_multiclass_noncontiguous_ties_and_unequal_batches():
    scores, labels, hidden = example()
    scores.requires_grad_()
    expected = expected_correctness(scores, labels)
    torch.testing.assert_close(expected, torch.tensor([1., .5, 0., .25, 0.], dtype=torch.float64))
    collector = ClassificationMetrics(eprop=False)
    collector.update(scores[:4], labels[:4], hidden[:4])
    collector.update(scores[4:], labels[4:], hidden[4:])
    result = collector.summarize()
    assert result["accuracy_expected"] == pytest.approx(.35)
    assert result["accuracy_expected_macro"] == pytest.approx(.3125)
    assert result["accuracy_expected_per_class"] == pytest.approx([.5, 0., .5, .25])
    assert result["class_sample_count"] == [2, 1, 1, 1]
    assert result["margin_mean_per_class"] == pytest.approx([-1., -2., 0., 0.])
    assert result["margin_median_per_class"] == pytest.approx([-1., -2., 0., 0.])
    assert result["margin_positive_fraction_per_class"] == pytest.approx([.5, 0., 0., 0.])
    margins = np.array([2., 0., -4., 0., -2.])
    assert result["margin_p10"] == pytest.approx(np.percentile(margins,10))
    assert result["margin_p25"] == pytest.approx(np.percentile(margins,25))
    nll = torch.nn.functional.cross_entropy(scores, labels, reduction="none").detach().numpy()
    assert result["loss_classification_per_class"] == pytest.approx([nll[labels.numpy()==i].mean() for i in range(4)])
    assert result["margin_mean"] == pytest.approx(-.8)
    assert result["margin_median"] == 0.
    assert result["margin_positive_fraction"] == pytest.approx(.2)
    assert result["margin_zero_fraction"] == pytest.approx(.4)
    assert result["margin_negative_fraction"] == pytest.approx(.4)
    assert result["score_correct_mean"] == pytest.approx(2.2)
    assert result["score_incorrect_max_mean"] == pytest.approx(3.)
    assert result["tie_fraction"] == pytest.approx(.6)
    assert result["output_silent_fraction"] == pytest.approx(.2)
    assert result["hidden_spikes_mean"] == 3.
    assert result["loss_classification"] == pytest.approx(
        torch.nn.functional.cross_entropy(scores, labels).item())
    assert all(not batch.requires_grad for batch in collector.batches)


@pytest.mark.parametrize("classes", [2, 3, 5, 26])
def test_uniform_scores_chance_nll_and_absent_classes(classes):
    collector = ClassificationMetrics(eprop=False)
    collector.update(torch.zeros(3, classes), torch.zeros(3, dtype=torch.long),
                     torch.zeros(3, 4, 2))
    result = collector.summarize()
    assert result["accuracy_expected"] == pytest.approx(1 / classes)
    assert result["accuracy_expected_macro"] == pytest.approx(1 / classes)
    assert result["loss_classification"] == pytest.approx(np.log(classes))
    assert result["predictive_entropy_normalized"] == pytest.approx(1.)
    assert result["output_silent_fraction"] == 1.
    assert result["hidden_spikes_mean"] == 0.
    assert np.isnan(result["accuracy_expected_per_class"][1:]).all()
    assert result["loss_classification_per_class"][0] == pytest.approx(np.log(classes))
    assert np.isnan(result["loss_classification_per_class"][1:]).all()
    assert np.isnan(result["margin_median_per_class"][1:]).all()
    assert np.isnan(result["margin_positive_fraction_per_class"][1:]).all()


def test_nonfinite_and_empty_are_rejected():
    with pytest.raises(ValueError):
        ClassificationMetrics(eprop=False).summarize()
    collector = ClassificationMetrics(eprop=False)
    scores = torch.tensor([[1., float("inf"), 0.]])
    assert torch.isnan(expected_correctness(scores, torch.tensor([1]))).all()
    collector.update(scores, torch.tensor([1]), torch.zeros(1, 2, 3))
    with pytest.raises(FloatingPointError):
        collector.summarize()


def test_selection_metadata_and_json_safe_missing_values():
    params = {"validation": True, "letters": ["G", "H", "I"], "eprop": True}
    history = {"loss_train_classification": [1., .5, .4],
               "validation_output_silent_fraction": [float("nan")]*3,
               "validation_accuracy_expected_per_class": [[.5, .5, float("nan")]]*3}
    metadata = history_metadata(params, history, [.75, .5, .75])
    assert (metadata["first_best_epoch"], metadata["best_epoch"], metadata["epochs_completed"]) == (1, 3, 3)
    assert metadata["class_labels"] == ["G", "H", "I"]
    summary = repetition_metric_summary(params, history, [.75, .5, .75], [1., .5, .4])
    assert summary["diagnostics_at_best_epoch"]["validation_output_silent_fraction"] is None
    assert summary["diagnostics_at_final_epoch"]["validation_accuracy_expected_per_class"][-1] is None
    assert summary["diagnostics_at_best_epoch"]["loss_train"] == .4


def loader(*args, **kwargs):
    kwargs.update(num_workers=0, pin_memory=False)
    return DataLoader(*args, **kwargs)


@pytest.mark.parametrize("eprop", [False, True])
def test_evaluator_uses_delayed_window_and_does_not_draw_for_selection(monkeypatch, eprop):
    monkeypatch.setattr(validation, "DataLoader", loader)
    # First timestep predicts class 0, last timestep ties noncontiguous classes 1 and 3.
    activity = torch.tensor([[[9., 0., 0., 0.], [0., 3., 0., 3.]]]*5)
    labels = torch.tensor([1, 3, 0, 2, 1])
    dataset = TensorDataset(activity, labels)
    def forward(inputs, layers, params):
        hidden = torch.ones(len(inputs), 2, 3)
        return inputs, [hidden, hidden, inputs]
    monkeypatch.setattr(validation, "run_snn", forward)
    def no_draw(*args, **kwargs):
        raise AssertionError("Expected selection must not sample a winner")
    monkeypatch.setattr(validation, "compute_winning_neuron", no_draw)
    params = {"device": "cpu", "batch_size": 2, "eprop": eprop,
              "delayed_output": 1, "random_tie_breaking": True,
              "evaluation_metric": "expected_accuracy"}
    before = torch.get_rng_state().clone()
    metrics = {}
    acc, trues, preds = validation.compute_classification_accuracy(
        dataset, [], params, diagnostics=metrics, return_predictions=False)
    assert torch.equal(before, torch.get_rng_state())
    assert acc == pytest.approx(.3)
    assert metrics["tie_fraction"] == 1.
    assert metrics["hidden_spikes_mean"] == 2.
    assert not trues and not preds
    assert np.isnan(metrics["output_silent_fraction"]) if eprop else metrics["output_silent_fraction"] == 0.
    assert torch.equal(classification_window(activity, 0), activity)
    assert torch.equal(classification_window(activity, 1), activity[:, -1:])


def test_prediction_draws_do_not_change_later_stochastic_scores(monkeypatch):
    monkeypatch.setattr(validation, "DataLoader", loader)
    dataset = TensorDataset(torch.zeros(5, 1, 3), torch.tensor([0, 1, 2, 0, 1]))
    def forward(inputs, layers, params):
        activity = (torch.rand_like(inputs) > .5).float()
        return activity, [activity, activity, activity]
    monkeypatch.setattr(validation, "run_snn", forward)
    params = {"device": "cpu", "batch_size": 2, "eprop": False,
              "delayed_output": None, "random_tie_breaking": True,
              "evaluation_metric": "expected_accuracy"}
    before = torch.get_rng_state().clone()
    with_preds = {}
    without_preds = {}
    acc1, trues, preds = validation.compute_classification_accuracy(
        dataset, [], params, diagnostics=with_preds)
    acc2, _, _ = validation.compute_classification_accuracy(
        dataset, [], params, diagnostics=without_preds, return_predictions=False)
    assert acc1 == acc2
    assert with_preds["margin_mean"] == without_preds["margin_mean"]
    assert sum(map(len, trues)) == sum(map(len, preds)) == 5
    assert with_preds["accuracy_discrete"] == pytest.approx(
        np.mean(np.concatenate(trues) == np.concatenate(preds)))
    assert torch.equal(before, torch.get_rng_state())
