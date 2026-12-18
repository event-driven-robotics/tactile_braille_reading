"""NNI learning-rate trials using the shared training pipeline (no re-encoding)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean, pstdev

from utils.nni_braille_reading_rsnn import run_training

BASELINE = {
    "letters": ["G", "H"], "nb_hidden": 3, "epochs": 30,
    "batch_size": 128, "quantize_weights": 8, "lower_bound": -1.0,
    "linear_decay": True, "eprop": False, "random_tie_breaking": True,
    "encoding_type": "mechanoreceptor", "validation": True,
    "early_stop_epochs": 0, "train_eval_interval": 0, "save_artifacts_for": "none", "cuda": True,
}


def aggregate_metrics(repetitions, expected_count):
    """Mean of the best validation scores; never select by test accuracy."""
    if len(repetitions) != expected_count or not repetitions:
        raise RuntimeError("Not all requested repetitions reported metrics.")
    for row in repetitions:
        for key in ("validation_accuracy", "training_accuracy", "test_accuracy"):
            if not math.isfinite(row[key]) or not 0 <= row[key] <= 1:
                raise ValueError(f"Invalid {key}: {row[key]}")
        if not math.isfinite(row["training_loss"]):
            raise ValueError("Non-finite training loss.")
    values = [row["validation_accuracy"] for row in repetitions]
    result = {
        "default": mean(values),
        "validation_accuracy": mean(values),
        "validation_std": pstdev(values),
        "training_accuracy": mean(row["training_accuracy"] for row in repetitions),
        "training_loss": mean(row["training_loss"] for row in repetitions),
    }
    diagnostics = {
        "test_accuracy": mean(row["test_accuracy"] for row in repetitions),
        "test_std": pstdev(row["test_accuracy"] for row in repetitions),
    }
    return result, diagnostics


def train_and_evaluate(*, learning_rate, encoded_data, repo_root, group, trial_id,
                       seeds=(42, 43, 44), split_seed=42, overrides=None,
                       report_intermediate_result=None):
    """Report partial progress, then return an aggregate validation-only payload."""
    lr = float(learning_rate)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Repetition seeds must be distinct.")
    if not Path(encoded_data).is_file():
        raise FileNotFoundError(encoded_data)
    if any(not value or Path(value).name != value or value in {".", ".."}
           for value in (group, trial_id)):
        raise ValueError("Group and trial ID must be single path components.")
    params = dict(BASELINE)
    params.update(overrides or {})
    params.update(learning_rate=lr, repetitions=len(seeds), seed=seeds[0],
                  validation=True, early_stop_epochs=0)
    for param, folder in (("results_path", "results"), ("model_path", "models"),
                          ("fig_path", "figures"), ("log_path", "logs")):
        params[param] = str(Path(repo_root).resolve() / folder / group)
    # Reserve the trial results folder before entering the shared pipeline.
    # An explicit ID is intentionally used only within this experiment group.
    result_dir = Path(params["results_path"]) / trial_id
    result_dir.mkdir(parents=True, exist_ok=False)

    completed = []
    current_scores = []

    def on_epoch(metrics):
        current_scores.append(float(metrics["validation_accuracy"]))
        if report_intermediate_result is not None:
            # Partial running objective, not the final trial result.
            running = [r["validation_accuracy"] for r in completed] + [max(current_scores)]
            report_intermediate_result({
                "default": mean(running),
                "current_validation_accuracy": float(metrics["validation_accuracy"]),
                "training_accuracy": float(metrics["training_accuracy"]),
                "training_online_expected_accuracy": float(metrics["training_accuracy"]),
                "completed_repetitions": len(completed),
            })

    def on_repetition(metrics):
        completed.append({**metrics, "seed": seeds[len(completed)]})
        current_scores.clear()
        print(f"Repetition {len(completed)}/{len(seeds)}: {metrics}", flush=True)

    legacy_best = run_training(
        encoded_data_path=encoded_data, parameter_overrides=params,
        run_id=trial_id, split_seed=split_seed, repetition_seeds=seeds,
        intermediate_result_callback=on_epoch,
        repetition_result_callback=on_repetition,
    )
    final, diagnostics = aggregate_metrics(completed, len(seeds))
    if not math.isclose(legacy_best, max(row["validation_accuracy"] for row in completed),
                        rel_tol=0, abs_tol=1e-12):
        raise RuntimeError("Returned best validation score disagrees with repetition metrics.")
    summary = {
        "learning_rate": lr, "split_seed": split_seed, "seeds": list(seeds),
        "evaluation_metric": params.get("evaluation_metric", "legacy_accuracy"),
        "loss_objective_version": "eprop_monitoring" if params.get("eprop") else "bptt_batch_mean_l2_v2",
        # Current epoch/NPZ producer version; not a change to the HPO objective.
        "metrics_schema_version": 5,
        "training_accuracy_aggregation": "online_sample_mean_expected_accuracy",
        "train_eval_interval": params["train_eval_interval"],
        "objective": final, "test_diagnostics_only": diagnostics,
        "repetitions": completed,
    }
    (result_dir / "hpo_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoded-data", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--split-seed", type=int, required=True)
    parser.add_argument("--letters", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--nb-hidden", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--quantize-weights", type=int, required=True)
    parser.add_argument("--evaluation-metric", choices=["legacy_accuracy", "expected_accuracy"], default="legacy_accuracy")
    parser.add_argument("--save-artifacts-for", choices=["none", "best", "all"], default="none")
    parser.add_argument("--weight-telemetry", action="store_true",
                        help="Opt-in epoch master/effective weight-change diagnostics")
    parser.add_argument("--train-eval-interval", type=int, default=0,
                        help="Full training-set evaluation every N epochs; default 0 disables it during HPO")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    import nni
    import torch

    if not args.cpu and torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one GPU visible to this NNI trial.")
    print(f"Trial CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    sampled = nni.get_next_parameter()
    metrics = train_and_evaluate(
        learning_rate=sampled["learning_rate"], encoded_data=args.encoded_data,
        repo_root=args.repo_root, group=args.group, trial_id=nni.get_trial_id(),
        seeds=args.seeds, split_seed=args.split_seed,
        overrides={"letters": args.letters, "epochs": args.epochs,
                   "nb_hidden": args.nb_hidden, "batch_size": args.batch_size,
                   "quantize_weights": args.quantize_weights, "cuda": not args.cpu,
                   "save_artifacts_for": args.save_artifacts_for,
                   "evaluation_metric": args.evaluation_metric, "train_eval_interval": args.train_eval_interval, "weight_telemetry": args.weight_telemetry},
        report_intermediate_result=nni.report_intermediate_result,
    )
    nni.report_final_result(metrics)


if __name__ == "__main__":
    main()
