"""Detached, multiclass diagnostics on the scores actually used for prediction."""
import math
from numbers import Integral

import numpy as np
import torch

from .rsnn_integrity import temporal_sum
import torch.nn.functional as F


def normalize_window(delayed_output, steps):
    """None (or historical integer 0) means full trial; otherwise 1..steps."""
    if delayed_output is None:
        return None
    if isinstance(delayed_output, bool) or not isinstance(delayed_output, Integral):
        raise ValueError("delayed_output must be an integer number of timesteps or None")
    if delayed_output == 0:
        return None
    if not 1 <= delayed_output <= steps:
        raise ValueError(f"delayed_output must be in [1, {steps}] or None/0")
    return int(delayed_output)


def resolve_supervision(params, steps):
    explicit = params.get("eprop_delayed_output")
    if explicit is not None and not params.get("eprop", False):
        raise ValueError("eprop_delayed_output requires e-prop; BPTT uses full trial by default")
    historical = normalize_window(params.get("delayed_output"), steps)
    requested = normalize_window(explicit, steps)
    if explicit is not None and historical is not None and historical != requested:
        raise ValueError("Conflicting delayed_output and eprop_delayed_output")
    return requested if explicit is not None else historical


def classification_window(activity, delayed_output):
    window = normalize_window(delayed_output, activity.shape[1])
    return activity if window is None else activity[:, -window:, :]


@torch.no_grad()
def expected_correctness(scores, targets):
    """Uniform probability of selecting the true class among exact maximum ties.

    Non-finite score rows return NaN so the evaluation accumulator can reject
    them without an additional per-batch device synchronization.
    """
    if scores.ndim != 2 or scores.shape[1] < 2 or targets.shape != scores.shape[:1]:
        raise ValueError("Expected scores [sample, class>=2] and targets [sample].")
    winners = scores == scores.amax(dim=1, keepdim=True)
    correctness = winners.gather(1, targets[:, None]).squeeze(1).to(torch.float64) / winners.sum(1)
    return torch.where(torch.isfinite(scores).all(dim=1), correctness, torch.nan)


class ClassificationMetrics:
    """Collect detached O(samples) statistics; transfer once per epoch.

    Scores are counts for BPTT and summed probabilities for e-prop. All
    reported statistics are sample-weighted, except macro accuracy (classes
    present in this split have equal weight). Absent classes are NaN.
    """

    def __init__(self, *, eprop, capture_samples=False):
        self.eprop = eprop
        self.batches = []
        self.sample_scores = [] if capture_samples else None
        self.num_classes = None

    @torch.no_grad()
    def update(self, scores, targets, hidden_spikes):
        scores = scores.detach()
        if not scores.is_floating_point():
            scores = scores.to(torch.float64)
        elif scores.dtype not in (torch.float32, torch.float64):
            scores = scores.float()
        targets = targets.detach()
        if hidden_spikes.ndim != 3 or hidden_spikes.shape[0] != scores.shape[0]:
            raise ValueError("Expected hidden spikes [sample, timestep, neuron].")
        if scores.ndim != 2 or scores.shape[1] < 2 or targets.shape != scores.shape[:1]:
            raise ValueError("Invalid classification scores or target shape.")
        c = scores.shape[1]
        if self.num_classes is not None and c != self.num_classes:
            raise ValueError("Class count changed within an epoch.")
        self.num_classes = c
        true_class_score = scores.gather(1, targets[:, None]).squeeze(1)
        max_other_class_score = scores.scatter(1, targets[:, None], -torch.inf).amax(1)
        total_other_class_score = scores.sum(1) - true_class_score
        margin = true_class_score - max_other_class_score
        tie = (scores == scores.amax(1, keepdim=True)).sum(1) > 1
        expected_correctness_per_sample = expected_correctness(scores, targets)
        score_log_probabilities = F.log_softmax(scores, dim=1)
        score_probabilities = score_log_probabilities.exp()
        entropy = -(score_probabilities * score_log_probabilities).sum(1) / math.log(c)
        nll = -score_log_probabilities.gather(1, targets[:, None]).squeeze(1)
        mean_hidden_spike_count = temporal_sum(hidden_spikes.detach()).to(torch.float64).mean(1)
        zero_score_row = (scores == 0).all(1)
        self.batches.append(torch.stack([
            true_class_score, max_other_class_score, margin, tie, expected_correctness_per_sample, mean_hidden_spike_count, zero_score_row,
            total_other_class_score, entropy, nll, targets,
        ], dim=1).to(torch.float64))
        if self.sample_scores is not None:
            # Keep the accepted aggregate matrix and its reductions unchanged.
            self.sample_scores.append(scores.clone())
        return expected_correctness_per_sample

    def summarize(self, *, sample_callback=None):
        if not self.batches:
            raise ValueError("No samples collected for classification diagnostics.")
        sample_metric_matrix = torch.cat(self.batches).cpu().numpy()
        if not np.isfinite(sample_metric_matrix).all():
            raise FloatingPointError("Non-finite classification diagnostics.")
        true_class_score, max_other_class_score, margin, tie, expected_correctness_per_sample, mean_hidden_spike_count, zero_score_row, total_other_class_score, entropy, nll, target_class_ids = sample_metric_matrix.T
        c = self.num_classes
        counts = np.bincount(target_class_ids.astype(int), minlength=c)
        per_class_accuracy = np.full(c, np.nan)
        per_class_margin = np.full(c, np.nan)
        per_class_nll = np.full(c, np.nan)
        per_class_median_margin = np.full(c, np.nan)
        per_class_positive_margin = np.full(c, np.nan)
        for label in np.flatnonzero(counts):
            mask = target_class_ids == label
            per_class_accuracy[label] = expected_correctness_per_sample[mask].mean()
            per_class_margin[label] = margin[mask].mean()
            per_class_nll[label] = nll[mask].mean()
            per_class_median_margin[label] = np.median(margin[mask])
            per_class_positive_margin[label] = (margin[mask] > 0).mean()
        summary = {
            "accuracy_expected": float(expected_correctness_per_sample.mean()),
            "accuracy_expected_macro": float(np.nanmean(per_class_accuracy)),
            "accuracy_expected_per_class": per_class_accuracy.tolist(),
            "margin_mean_per_class": per_class_margin.tolist(),
            "loss_classification_per_class": per_class_nll.tolist(),
            "margin_median_per_class": per_class_median_margin.tolist(),
            "margin_positive_fraction_per_class": per_class_positive_margin.tolist(),
            "margin_p10": float(np.percentile(margin, 10)),
            "margin_p25": float(np.percentile(margin, 25)),
            "class_sample_count": counts.tolist(),
            "margin_mean": float(margin.mean()),
            "margin_median": float(np.median(margin)),
            "margin_positive_fraction": float((margin > 0).mean()),
            "margin_zero_fraction": float((margin == 0).mean()),
            "margin_negative_fraction": float((margin < 0).mean()),
            "score_correct_mean": float(true_class_score.mean()),
            "score_incorrect_max_mean": float(max_other_class_score.mean()),
            "score_incorrect_mean": float(total_other_class_score.mean() / (c - 1)),
            "score_incorrect_total_mean": float(total_other_class_score.mean()),
            "tie_fraction": float(tie.mean()),
            "output_silent_fraction": float("nan") if self.eprop else float(zero_score_row.mean()),
            "hidden_spikes_mean": float(mean_hidden_spike_count.mean()),
            "predictive_entropy_normalized": float(entropy.mean()),
            "loss_classification": float(nll.mean()),
        }
        if sample_callback is not None:
            if self.sample_scores is None:
                raise ValueError("Sample capture was not enabled.")
            sample_callback(dict(scores=torch.cat(self.sample_scores).cpu().tolist(),
                                 targets=target_class_ids.astype(int).tolist(),
                                 expected_correctness=expected_correctness_per_sample.tolist(),
                                 margin=margin.tolist(), nll=nll.tolist(),
                                 hidden_spikes_mean=mean_hidden_spike_count.tolist()))
        return summary


def runtime_metadata(params):
    """Scalar/list metadata suitable for NPZ and JSON; omit unknown NPZ values."""
    keys = ("repository_commit", "repository_dirty", "gpu_model", "split_fingerprint",
            "dataset_identifier", "preprocessing_identifier", "data_manifest_file",
             "repetition_seed", "split_seed", "rng_run_seed", "rng_master_seed", "rng_policy",
             "rng_manifest_file", "evaluation_noise", "evaluation_seed", "quantize_weights",
            "linear_decay", "lower_bound", "eprop", "eprop_mode", "nb_hidden",
            "delayed_output", "eprop_delayed_output", "eligibility_variant", "effective_supervision_steps",
            "batch_size", "learning_rate", "epochs", "run_id", "data_steps", "weight_telemetry", "gradient_sample_interval", "validation_samples",
            "numerical_integrity_policy", "dtype", "allow_autapses")
    result = {key: params[key] for key in keys if params.get(key) is not None}
    if params.get("dtype_torch") is not None:
        result["realized_dtype"] = str(params["dtype_torch"])
    return result


def history_metadata(params, history, selection_history):
    """NPZ-ready metadata with explicit epoch and score semantics."""
    n = len(history.get("loss_train_classification", []))
    valid_selection = params.get("validation", False) and len(selection_history) > 0
    best = np.flatnonzero(np.asarray(selection_history) == np.max(selection_history)) if valid_selection else []
    return {
        **{k: v for k, v in runtime_metadata(params).items() if k not in {"eprop", "eprop_mode", "nb_hidden", "batch_size", "learning_rate", "run_id"}},
        "metrics_schema_version": 5,
        "loss_objective_version": "eprop_monitoring" if params.get("eprop") else "bptt_batch_mean_l2_v2",
        "score_type": "summed_membrane_softmax" if params.get("eprop") else "output_spike_count",
        "evaluation_metric": params.get("evaluation_metric", "legacy_accuracy"),
        "random_tie_breaking": params.get("random_tie_breaking", False),
        "class_labels": list(params.get("letters", [])),
        "classification_window_steps": int(params.get("delayed_output") or 0),
        "effective_supervision_steps": int(params.get("delayed_output") or params.get("data_steps", 0)),
        "eligibility_variant": params.get("eligibility_variant", "not_applicable"),
        "training_loss_aggregation": "sample_weighted_batch_objective_mean",
        "classification_loss_aggregation": "sample_mean",
        "regularizer_aggregation": "sample_weighted_mean_of_batch_regularizers_not_dataset_objective",
        "weight_telemetry_version": "v3_unmasked_legacy_and_topology_eligible",
        "training_accuracy_aggregation": "online_sample_mean_expected_accuracy",
        "train_eval_interval": int(params.get("train_eval_interval", 1)),
        "validation_loss_aggregation": "sample_mean",
        "reg_spikes_coefficient": float(params.get("reg_spikes", 0.0)),
        "reg_neurons_coefficient": float(params.get("reg_neurons", 0.0)),
        "epochs_completed": n,
        "first_best_epoch": int(best[0] + 1) if len(best) else 0,
        "best_epoch": int(best[-1] + 1) if len(best) else n,
    }


def append_history(history, values, prefix=""):
    for key, value in values.items():
        history.setdefault(prefix + key, []).append(value)


def repetition_metric_summary(params, history, selection_history, loss_history=None):
    """JSON-ready selected/final diagnostics; unavailable quantities become null."""
    metadata = history_metadata(params, history, selection_history)
    def clean(value):
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)) and not math.isfinite(value):
            return None
        return value

    best = metadata["best_epoch"]
    histories = dict(history)
    if loss_history is not None:
        histories["loss_train"] = loss_history
    return {
        **metadata,
        "diagnostics_at_best_epoch": {
            name: clean(values[best - 1])
            for name, values in histories.items() if best and len(values) >= best
        },
        "diagnostics_at_final_epoch": {
            name: clean(values[-1]) for name, values in histories.items() if values
        },
    }


def json_safe(value):
    """Convert NumPy scalars and unavailable metrics to strict JSON values."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def epoch_record(epoch, history, loss, online_accuracy, validation_accuracy):
    """One epoch-aligned record, with no test data."""
    return json_safe({
        "epoch": epoch,
        "loss_train": loss,
        "acc_train": online_accuracy,
        "acc_validation": validation_accuracy,
        **{name: values[-1] for name, values in history.items() if values},
    })


def epoch_jsonl_writer(path, params, repetition, seed=None):
    """Single-writer append-only journal; readers may ignore a partial final line."""
    import json
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        **runtime_metadata(params),
        "metrics_schema_version": 5,
        "repetition": repetition,
        "seed": params.get("repetition_seed", seed),
        "loss_objective_version": "eprop_monitoring" if params.get("eprop") else "bptt_batch_mean_l2_v2",
        "score_type": "summed_membrane_softmax" if params.get("eprop") else "output_spike_count",
        "training_loss_aggregation": "sample_weighted_batch_objective_mean",
        "classification_loss_aggregation": "sample_mean",
        "regularizer_aggregation": "sample_weighted_mean_of_batch_regularizers_not_dataset_objective",
        "weight_telemetry_version": "v3_unmasked_legacy_and_topology_eligible",
        "training_accuracy_aggregation": "online_sample_mean_expected_accuracy",
        "class_labels": list(params.get("letters", [])),
        "evaluation_metric": params.get("evaluation_metric", "legacy_accuracy"),
        "train_eval_interval": params.get("train_eval_interval", 1),
        "reg_spikes_coefficient": float(params.get("reg_spikes", 0.0)),
        "reg_neurons_coefficient": float(params.get("reg_neurons", 0.0)),
    }
    # Never append to an older repetition from a previous run.
    with path.open("x"):
        pass

    def append(record):
        realized = {k: params[k] for k in ("delayed_output", "eligibility_variant", "effective_supervision_steps")
                    if params.get(k) is not None}
        realized["classification_window_steps"] = int(params.get("delayed_output") or 0)
        line = json.dumps(json_safe({**metadata, **realized, **record}), allow_nan=False)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
    return append
