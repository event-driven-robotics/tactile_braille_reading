"""Launch G/H learning-rate and optional hidden-neuron HPO using NNI's local service."""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from utils.run_ids import generate_run_id


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoded-data", type=Path,
                        default=REPO_ROOT / "data/100Hz/mechanoreceptor_encoded.pkl")
    parser.add_argument("--letters", nargs="+", default=["G", "H"])
    parser.add_argument("--epochs", type=int, default=30)
    hidden = parser.add_mutually_exclusive_group()
    hidden.add_argument("--nb-hidden", type=int, default=None, help="Fixed hidden-neuron count (default: 3).")
    hidden.add_argument("--nb-hidden-choices", nargs="+", type=int,
                        help="Search over distinct positive hidden-neuron counts.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--quantize-weights", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--min-lr", type=float, default=1e-3)
    parser.add_argument("--max-lr", type=float, default=1.0)
    parser.add_argument("--max-trials", type=int, default=30)
    parser.add_argument("--startup-trials", type=int, default=8)
    parser.add_argument("--tuner-seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--gpu-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--trials-per-gpu", type=int, default=2)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--save-artifacts-for", choices=["none", "best", "all"], default="none")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--quick", action="store_true",
                        help="Two trials, two epochs, one seed to check the NNI runtime.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.nb_hidden is None:
        args.nb_hidden = 3
    if args.quick:
        args.max_trials = 2
        args.epochs = 2
        args.seeds = args.seeds[:1]
        args.concurrency = min(args.concurrency, 2)
    if not (math.isfinite(args.min_lr) and math.isfinite(args.max_lr)
            and 0 < args.min_lr < args.max_lr):
        parser.error("Learning-rate bounds must be finite, positive and increasing.")
    if min(args.epochs, args.nb_hidden, args.batch_size, args.max_trials,
           args.startup_trials, args.concurrency, args.trials_per_gpu) < 1:
        parser.error("Training and scheduling counts must be positive.")
    if args.nb_hidden_choices is not None and (
            len(args.nb_hidden_choices) < 2 or min(args.nb_hidden_choices) < 1
            or len(set(args.nb_hidden_choices)) != len(args.nb_hidden_choices)):
        parser.error("Provide at least two distinct positive hidden-neuron choices.")
    if not 1 <= args.quantize_weights <= 64:
        parser.error("Quantization must be 1-64 bits.")
    if len(set(args.letters)) < 2 or len(set(args.letters)) != len(args.letters):
        parser.error("Provide at least two distinct letters.")
    if len(set(args.seeds)) != len(args.seeds) or not all(
        0 <= seed < 2**32 for seed in args.seeds + [args.split_seed, args.tuner_seed]
    ):
        parser.error("Seeds must be valid uint32 values; repetition seeds must be distinct.")
    if not args.cpu and (min(args.gpu_indices) < 0
            or len(set(args.gpu_indices)) != len(args.gpu_indices)
            or args.concurrency > len(args.gpu_indices) * args.trials_per_gpu):
        parser.error("GPU indices must be distinct and concurrency must fit GPU slots.")
    return args


def build_spec(args, group):
    command = [
        sys.executable, "-m", "utils.nni_training_param_optimization_backbone",
        "--encoded-data", str(args.encoded_data.expanduser().resolve()),
        "--repo-root", str(REPO_ROOT), "--group", group,
        "--seeds", *map(str, args.seeds), "--split-seed", str(args.split_seed),
        "--letters", *args.letters, "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--quantize-weights", str(args.quantize_weights),
        "--save-artifacts-for", args.save_artifacts_for,
    ]
    search_space = {"learning_rate": {
        "_type": "loguniform", "_value": [args.min_lr, args.max_lr]}}
    if args.nb_hidden_choices is None:
        command.extend(["--nb-hidden", str(args.nb_hidden)])
    else:
        search_space["nb_hidden"] = {"_type": "choice", "_value": args.nb_hidden_choices}
        command.extend(["--nb-hidden-choices", *map(str, args.nb_hidden_choices)])
    if args.cpu:
        command.append("--cpu")
    return {
        "trial_command": shlex.join(command),
        "trial_code_directory": str(REPO_ROOT),
        "search_space": search_space,
        "tuner_name": "TPE",
        "tuner_args": {"optimize_mode": "maximize", "seed": args.tuner_seed,
                       "tpe_args": {"n_startup_jobs": args.startup_trials,
                                    "constant_liar_type": "mean"}},
        "max_trial_number": args.max_trials,
        "trial_concurrency": args.concurrency,
        "trial_gpu_number": 0 if args.cpu else 1,
        "gpu_indices": [] if args.cpu else args.gpu_indices,
        "max_trial_number_per_gpu": args.trials_per_gpu,
    }


def main():
    args = parse_arguments()
    prefix = "hpo_lr_" if args.nb_hidden_choices is None else "hpo_lr_hidden_"
    group = prefix + generate_run_id()
    spec = build_spec(args, group)
    print(json.dumps(spec, indent=2))
    if args.dry_run:
        return
    if not args.encoded_data.expanduser().is_file():
        raise FileNotFoundError(args.encoded_data)
    import nni
    from nni.experiment import Experiment

    output = REPO_ROOT / "results" / group
    output.mkdir(parents=True, exist_ok=False)
    (output / "hpo_config.json").write_text(json.dumps(spec, indent=2) + "\n")
    experiment = Experiment("local")
    config = experiment.config
    config.trial_command = spec["trial_command"]
    config.trial_code_directory = spec["trial_code_directory"]
    config.search_space = spec["search_space"]
    config.tuner.name = spec["tuner_name"]
    config.tuner.class_args = spec["tuner_args"]
    config.max_trial_number = spec["max_trial_number"]
    config.trial_concurrency = spec["trial_concurrency"]
    config.trial_gpu_number = spec["trial_gpu_number"]
    if not args.cpu:
        config.training_service.gpu_indices = spec["gpu_indices"]
        config.training_service.max_trial_number_per_gpu = spec["max_trial_number_per_gpu"]
        config.training_service.use_active_gpu = True
    print(f"NNI {nni.__version__}; results: {output}; dashboard port: {args.port}", flush=True)
    experiment.run(port=args.port)


if __name__ == "__main__":
    main()
