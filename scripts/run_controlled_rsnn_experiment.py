"""Run a prespecified multiclass learning-rate x L2 experiment, without NNI."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from utils.run_ids import generate_run_id


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--letters", nargs="+", required=True,
                        help="Explicit class order; choose at least three letters for the primary experiment.")
    parser.add_argument("--encoded-data", type=Path,
                        default=REPO_ROOT / "data/100Hz/mechanoreceptor_encoded.pkl")
    parser.add_argument("--learning-rates", nargs="+", type=float,
                        default=[0.00191660247, 0.01, 0.07944159])
    parser.add_argument("--reg-neurons", nargs="+", type=float, default=[0., .001, .01])
    parser.add_argument("--reg-spikes", type=float, default=.0015)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--nb-hidden", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--quantize-weights", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if len(args.letters) < 2 or len(set(args.letters)) != len(args.letters):
        parser.error("Provide at least two distinct letters.")
    if any(not math.isfinite(x) or x <= 0 for x in args.learning_rates):
        parser.error("Learning rates must be finite and positive.")
    if any(not math.isfinite(x) or x < 0 for x in [args.reg_spikes, *args.reg_neurons]):
        parser.error("Regularization coefficients must be finite and nonnegative.")
    if len(set(args.learning_rates)) != len(args.learning_rates) or len(set(args.reg_neurons)) != len(args.reg_neurons):
        parser.error("Do not duplicate grid conditions.")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= s < 2**32 for s in [*args.seeds, args.split_seed]):
        parser.error("Provide distinct valid uint32 seeds.")
    if min(args.epochs, args.nb_hidden, args.batch_size) < 1:
        parser.error("Epochs, hidden size and batch size must be positive.")
    if not 1 <= args.quantize_weights <= 64:
        parser.error("Quantization must be 1-64 bits.")
    return args


def build_plan(args):
    fixed = {
        "letters": args.letters, "epochs": args.epochs, "nb_hidden": args.nb_hidden,
        "batch_size": args.batch_size, "quantize_weights": args.quantize_weights,
        "reg_spikes": args.reg_spikes, "evaluation_metric": "expected_accuracy",
        "random_tie_breaking": True, "early_stop_epochs": 0, "validation": True,
        "eprop": False, "linear_decay": True, "lower_bound": -1.0,
        "save_artifacts_for": "none", "cuda": not args.cpu,
    }
    conditions = [
        {"trial_id": f"fixed_{i:03d}", "learning_rate": lr, "reg_neurons": l2}
        for i, (lr, l2) in enumerate(itertools.product(args.learning_rates, args.reg_neurons), 1)
    ]
    return {
        "encoded_data": str(args.encoded_data.expanduser().resolve()),
        "seeds": args.seeds, "split_seed": args.split_seed,
        "fixed_parameters": fixed, "conditions": conditions,
        "planned_repetitions": len(conditions) * len(args.seeds),
        "planned_epochs": len(conditions) * len(args.seeds) * args.epochs,
        "selection_rule": "mean_of_seed_max_expected_validation_accuracy",
        "loss_objective_version": "bptt_batch_mean_l2_v2",
        "metrics_schema_version": 3,
    }


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main(argv=None):
    args = parse_arguments(argv)
    plan = build_plan(args)
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    encoded_data = Path(plan["encoded_data"])
    if not encoded_data.is_file():
        raise FileNotFoundError(encoded_data)

    from utils.nni_training_param_optimization_backbone import train_and_evaluate
    group = "controlled_rsnn_" + generate_run_id()
    output = REPO_ROOT / "results" / group
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "experiment_plan.json", plan)
    outcomes = []
    for condition in plan["conditions"]:
        trial = condition["trial_id"]
        row = dict(condition, status="RUNNING")
        outcomes.append(row)
        write_json(output / "condition_results.json", outcomes)
        started = time.monotonic()
        try:
            metrics = train_and_evaluate(
                learning_rate=condition["learning_rate"], encoded_data=encoded_data,
                repo_root=REPO_ROOT, group=group, trial_id=trial,
                seeds=tuple(plan["seeds"]), split_seed=plan["split_seed"],
                overrides={**plan["fixed_parameters"], "reg_neurons": condition["reg_neurons"]},
            )
            row.update(status="SUCCEEDED", validation_objective=metrics,
                       duration_seconds=time.monotonic() - started)
        except Exception as exc:
            row.update(status="FAILED", error=str(exc), duration_seconds=time.monotonic() - started)
            raise
        finally:
            write_json(output / "condition_results.json", outcomes)
    # No test accuracy enters condition ranking; retain all trials for paired analysis.
    ranked = sorted(outcomes, key=lambda row: -row["validation_objective"]["default"])
    write_json(output / "validation_ranking.json", ranked)
    print(f"Controlled experiment results: {output}", flush=True)


if __name__ == "__main__":
    main()
