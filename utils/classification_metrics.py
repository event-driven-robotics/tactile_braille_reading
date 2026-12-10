"""Detached, multiclass diagnostics on the scores actually used for prediction."""
import math

import numpy as np
import torch
import torch.nn.functional as F


def classification_window(activity, delayed_output):
    return activity[:, -delayed_output:, :] if delayed_output and delayed_output > 0 else activity


@torch.no_grad()
def expected_correctness(scores, targets):
    """Uniform probability of selecting the true class among exact maximum ties."""
    if scores.ndim != 2 or scores.shape[1] < 2 or targets.shape != scores.shape[:1]:
        raise ValueError("Expected scores [sample, class>=2] and targets [sample].")
    winners = scores == scores.amax(dim=1, keepdim=True)
    return winners.gather(1, targets[:, None]).squeeze(1).to(torch.float64) / winners.sum(1)


class ClassificationMetrics:
    """Collect detached O(samples) statistics; transfer once per epoch.

    Scores are counts for BPTT and summed probabilities for e-prop. All
    reported statistics are sample-weighted, except macro accuracy (classes
    present in this split have equal weight). Absent classes are NaN.
    """

    def __init__(self, *, eprop):
        self.eprop = eprop
        self.batches = []
        self.num_classes = None

    @torch.no_grad()
    def update(self, scores, targets, hidden_spikes):
        scores = scores.detach()
        targets = targets.detach()
        if scores.ndim != 2 or scores.shape[1] < 2 or targets.shape != scores.shape[:1]:
            raise ValueError("Invalid classification scores or target shape.")
        c = scores.shape[1]
        if self.num_classes is not None and c != self.num_classes:
            raise ValueError("Class count changed within an epoch.")
        self.num_classes = c
        correct = scores.gather(1, targets[:, None]).squeeze(1)
        incorrect_max = scores.scatter(1, targets[:, None], -torch.inf).amax(1)
        incorrect_total = scores.sum(1) - correct
        margin = correct - incorrect_max
        tie = (scores == scores.amax(1, keepdim=True)).sum(1) > 1
        expected = expected_correctness(scores, targets)
        log_probs = F.log_softmax(scores, dim=1)
        entropy = -(log_probs.exp() * log_probs).sum(1) / math.log(c)
        nll = -log_probs.gather(1, targets[:, None]).squeeze(1)
        hidden = hidden_spikes.detach().sum(1).mean(1)
        silent = (scores == 0).all(1)
        self.batches.append(torch.stack([
            correct, incorrect_max, margin, tie, expected, hidden, silent,
            incorrect_total, entropy, nll, targets,
        ], dim=1).to(torch.float64))

    def summarize(self):
        if not self.batches:
            raise ValueError("No samples collected for classification diagnostics.")
        a = torch.cat(self.batches).cpu().numpy()
        if not np.isfinite(a).all():
            raise FloatingPointError("Non-finite classification diagnostics.")
        correct, competitor, margin, tie, expected, hidden, silent, incorrect, entropy, nll, target = a.T
        c = self.num_classes
        counts = np.bincount(target.astype(int), minlength=c)
        per_class_accuracy = np.full(c, np.nan)
        per_class_margin = np.full(c, np.nan)
        for label in np.flatnonzero(counts):
            mask = target == label
            per_class_accuracy[label] = expected[mask].mean()
            per_class_margin[label] = margin[mask].mean()
        return {
            "accuracy_expected": float(expected.mean()),
            "accuracy_expected_macro": float(np.nanmean(per_class_accuracy)),
            "accuracy_expected_per_class": per_class_accuracy.tolist(),
            "margin_mean_per_class": per_class_margin.tolist(),
            "class_sample_count": counts.tolist(),
            "margin_mean": float(margin.mean()),
            "margin_median": float(np.median(margin)),
            "margin_positive_fraction": float((margin > 0).mean()),
            "margin_zero_fraction": float((margin == 0).mean()),
            "margin_negative_fraction": float((margin < 0).mean()),
            "score_correct_mean": float(correct.mean()),
            "score_incorrect_max_mean": float(competitor.mean()),
            "score_incorrect_mean": float(incorrect.mean() / (c - 1)),
            "score_incorrect_total_mean": float(incorrect.mean()),
            "tie_fraction": float(tie.mean()),
            "output_silent_fraction": float("nan") if self.eprop else float(silent.mean()),
            "hidden_spikes_mean": float(hidden.mean()),
            "predictive_entropy_normalized": float(entropy.mean()),
            "loss_classification": float(nll.mean()),
        }


def history_metadata(params, history, selection_history):
    """NPZ-ready metadata with explicit epoch and score semantics."""
    n = len(history.get("loss_train_classification", []))
    valid_selection = params.get("validation", False) and len(selection_history) > 0
    best = np.flatnonzero(np.asarray(selection_history) == np.max(selection_history)) if valid_selection else []
    return {
        "metrics_schema_version": 2,
        "loss_objective_version": "eprop_monitoring" if params.get("eprop") else "bptt_batch_mean_l2_v2",
        "score_type": "summed_membrane_softmax" if params.get("eprop") else "output_spike_count",
        "evaluation_metric": params.get("evaluation_metric", "legacy_accuracy"),
        "random_tie_breaking": params.get("random_tie_breaking", False),
        "epochs_completed": n,
        "first_best_epoch": int(best[0] + 1) if len(best) else 0,
        "best_epoch": int(best[-1] + 1) if len(best) else n,
    }


def append_history(history, values, prefix=""):
    for key, value in values.items():
        history.setdefault(prefix + key, []).append(value)


def repetition_metric_summary(params, history, selection_history):
    """JSON-ready selected/final diagnostics; unavailable quantities become null."""
    metadata = history_metadata(params, history, selection_history)
    def clean(value):
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)) and not math.isfinite(value):
            return None
        return value

    best = metadata["best_epoch"]
    return {
        **metadata,
        "diagnostics_at_best_epoch": {
            name: clean(values[best - 1])
            for name, values in history.items() if best and len(values) >= best
        },
        "diagnostics_at_final_epoch": {
            name: clean(values[-1]) for name, values in history.items() if values
        },
    }
