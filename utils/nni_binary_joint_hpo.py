"""Joint Bayesian HPO across three fixed, disjoint binary Braille tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import string
import subprocess
import sys
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]


def select_pairs(seed):
    letters = random.Random(seed).sample(list(string.ascii_uppercase), 6)
    return [letters[i:i + 2] for i in range(0, 6, 2)]


def write_json(path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_launch(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoded-data", type=Path,
                   default=ROOT / "data/100Hz/mechanoreceptor_encoded.pkl")
    p.add_argument("--source-channel-base", type=int, choices=[0, 1])
    p.add_argument("--source-schema-provenance",
                   help="Verified declaration for an unversioned, non-audited encoded file.")
    p.add_argument("--pair-seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--training-seeds", type=int, nargs=3, default=[42, 43, 44])
    p.add_argument("--tuner-seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--max-trials", type=int, default=1000)
    p.add_argument("--startup-trials", type=int, default=50)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--gpu-indices", type=int, nargs="+", default=[0, 1])
    p.add_argument("--trials-per-gpu", type=int, default=1)
    p.add_argument("--port", type=int, default=8082)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--quick", action="store_true", help="Two trials, two epochs, all three pairs.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--control", choices=["zero-l1", "zero-l2", "zero-both"],
                   help="Separate control experiment; not part of the primary 1000 trials.")
    a = p.parse_args(argv)
    if (a.source_channel_base is not None) != bool(a.source_schema_provenance and a.source_schema_provenance.strip()):
        p.error("Supply both source-channel-base and source-schema-provenance, or neither.")
    if a.quick:
        a.epochs, a.max_trials, a.startup_trials = 2, 2, 2
        a.concurrency = min(a.concurrency, 2)
    if min(a.epochs, a.max_trials, a.startup_trials, a.concurrency, a.trials_per_gpu) < 1:
        p.error("Counts must be positive.")
    if a.startup_trials > a.max_trials:
        p.error("Startup trials cannot exceed the trial budget.")
    if not 1 <= a.port <= 65535:
        p.error("Invalid port.")
    if len(set(a.training_seeds)) != 3 or not all(
        0 <= s < 2**32 for s in [a.pair_seed, a.split_seed, a.tuner_seed, *a.training_seeds]
    ):
        p.error("Use uint32 seeds and three distinct training seeds.")
    if not a.cpu and (min(a.gpu_indices) < 0 or len(set(a.gpu_indices)) != len(a.gpu_indices)
                      or a.concurrency > len(a.gpu_indices) * a.trials_per_gpu):
        p.error("Invalid GPU indices or insufficient GPU slots.")
    return a


def build_manifest(a, group):
    space = {
        "learning_rate": {"_type": "loguniform", "_value": [1e-4, 1.0]},
        "reg_spikes": {"_type": "loguniform", "_value": [1e-6, 0.1]},
        "reg_neurons": {"_type": "loguniform", "_value": [1e-6, 0.1]},
    }
    for key, mode in [("reg_spikes", "zero-l1"), ("reg_neurons", "zero-l2")]:
        if a.control in (mode, "zero-both"):
            space[key] = {"_type": "choice", "_value": [0.0]}
    pairs = select_pairs(a.pair_seed)
    manifest_path = ROOT / "results" / group / "manifest.json"
    return {
        "schema_version": 2, "group": group,
        "encoded_data": str(a.encoded_data.expanduser().resolve()),
        "repo_root": str(ROOT), "pair_seed": a.pair_seed,
        "split_seed": a.split_seed, "pairs": pairs, "training_seeds": a.training_seeds,
        "fixed_parameters": {
            "epochs": a.epochs, "nb_hidden": 3, "batch_size": 128,
            "quantize_weights": 8, "lower_bound": -1.0, "linear_decay": True,
            "eprop": False, "random_tie_breaking": True, "encoding_type": "mechanoreceptor",
            "validation": True, "early_stop_epochs": 0, "train_eval_interval": 0,
            "evaluation_metric": "expected_accuracy", "save_artifacts_for": "none",
            "cuda": not a.cpu, "dtype": "float32", "allow_autapses": False,
            "threshold_noise_std": 0.0, "evaluation_noise": "configured",
            "synapse": False, "soft_reset": False, "nb_input_copies": 1,
            "selected_channels": list(range(12)), "time_bin_size": 1,
            "source_channel_base": a.source_channel_base,
            "source_schema_provenance": a.source_schema_provenance,
        },
        "objective": "mean_best_validation_expected_accuracy",
        "control": a.control, "quick": a.quick,
        "search_space": space, "tuner_name": "TPE",
        "tuner_args": {"optimize_mode": "maximize", "seed": a.tuner_seed,
                       "tpe_args": {"n_startup_jobs": a.startup_trials,
                                    "constant_liar_type": "mean"}},
        "max_trial_number": a.max_trials, "trial_concurrency": a.concurrency,
        "trial_gpu_number": 0 if a.cpu else 1,
        "gpu_indices": [] if a.cpu else a.gpu_indices,
        "max_trial_number_per_gpu": a.trials_per_gpu, "port": a.port,
        "trial_command": "cd " + shlex.quote(str(ROOT)) + " && exec " + shlex.join(
            [sys.executable, "-m", "utils.nni_binary_joint_hpo",
             "trial", "--manifest", str(manifest_path)]),
    }


def validate_sample(sample, space):
    if set(sample) != set(space):
        raise ValueError("Unexpected NNI hyperparameter names.")
    result = {}
    for key, spec in space.items():
        value = float(sample[key])
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite {key}")
        bounds = spec["_value"]
        if spec["_type"] == "choice":
            valid = value in bounds
        else:
            valid = bounds[0] <= value <= bounds[1]
        if not valid:
            raise ValueError(f"Out-of-range {key}: {value}")
        result[key] = value
    return result


def aggregate(rows):
    if len(rows) != 3:
        raise RuntimeError("All three pair trainings must complete.")
    scores = [float(row["validation_accuracy"]) for row in rows]
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in scores):
        raise ValueError("Invalid pair validation score.")
    return {"default": mean(scores), "validation_accuracy": mean(scores),
            "validation_std": pstdev(scores), "validation_min": min(scores),
            **{f"pair_{i}_validation_accuracy": x for i, x in enumerate(scores, 1)}}


def check_pair_provenance(rep, data, manifest, pair, seed, sampled):
    """Check realized v5 scientific identity; do not trust pre-load settings."""
    expected = {
        "metrics_schema_version": 5, "class_labels": pair,
        "evaluation_metric": "expected_accuracy", "repetition_seed": seed,
        "split_seed": manifest["split_seed"], "dtype": "float32",
        "allow_autapses": False, "reg_spikes_coefficient": sampled["reg_spikes"],
        "reg_neurons_coefficient": sampled["reg_neurons"],
    }
    for key, value in expected.items():
        if rep.get(key) != value:
            raise RuntimeError(f"Realized pair metadata mismatch: {key}")
    for key in ("dataset_identifier", "preprocessing_identifier", "split_fingerprint"):
        if not rep.get(key) or rep[key] != data.get(key):
            raise RuntimeError(f"Missing or inconsistent pair provenance: {key}")
    if data["dataset_identifier"] != "sha256:" + manifest["data_sha256"]:
        raise RuntimeError("Dataset changed since campaign launch.")
    if data["split_seed"] != manifest["split_seed"]:
        raise RuntimeError("Unexpected realized split seed.")
    if data["preprocessing"]["class_map"] != [
        {"class_id": i, "letter": letter} for i, letter in enumerate(pair)
    ]:
        raise RuntimeError("Unexpected class mapping.")
    if data["preprocessing"]["channel_base"] != 0:
        raise RuntimeError("Expected canonical zero-based physical mapping.")
    if manifest.get("git_commit") and rep.get("repository_commit") != manifest["git_commit"]:
        raise RuntimeError("Training source does not match launch commit.")
    return {key: data[key] for key in
            ("dataset_identifier", "preprocessing_identifier", "split_fingerprint")}


def run_trial(manifest, sampled, trial_id, train=None, report=None):
    if train is None:
        from utils.nni_training_param_optimization_backbone import train_and_evaluate
        train = train_and_evaluate
    sampled = validate_sample(sampled, manifest["search_space"])
    root = Path(manifest["repo_root"])
    group = manifest["group"]
    for value in (group, trial_id):
        if not value or Path(value).name != value or value in {".", ".."}:
            raise ValueError("Invalid group/trial identifier.")
    pairs = manifest["pairs"]
    seeds = manifest["training_seeds"]
    if (len(pairs) != 3 or any(len(pair) != 2 for pair in pairs)
            or len({letter for pair in pairs for letter in pair}) != 6
            or len(seeds) != 3 or len(set(seeds)) != 3):
        raise ValueError("Manifest must contain three disjoint pairs and three distinct seeds.")
    trial_dir = root / "results" / group / trial_id
    trial_dir.mkdir(parents=True, exist_ok=False)
    write_json(trial_dir / "sampled_parameters.json", sampled)
    rows = []
    for i, (pair, seed) in enumerate(zip(pairs, seeds), 1):
        pair_id = f"{trial_id}__pair_{i}"
        overrides = {**manifest["fixed_parameters"], "letters": pair,
                     "reg_spikes": sampled["reg_spikes"], "reg_neurons": sampled["reg_neurons"]}
        metrics = train(learning_rate=sampled["learning_rate"],
                        encoded_data=Path(manifest["encoded_data"]), repo_root=root,
                        group=group, trial_id=pair_id, seeds=[seed],
                        split_seed=manifest["split_seed"], overrides=overrides)
        summary_path = root / "results" / group / pair_id / "hpo_summary.json"
        summary = json.loads(summary_path.read_text())
        reps = summary["repetitions"]
        if len(reps) != 1 or reps[0]["epochs_completed"] != overrides["epochs"]:
            raise RuntimeError(f"Incomplete training for pair {i}.")
        rep = reps[0]
        data = json.loads((summary_path.parent / "data_manifest_rep_0.json").read_text())
        provenance = check_pair_provenance(rep, data, manifest, pair, seed, sampled)
        score = float(metrics["default"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid pair score.")
        if not math.isclose(score, float(reps[0]["validation_accuracy"]), abs_tol=1e-12, rel_tol=0):
            raise RuntimeError("Pair score disagrees with training summary.")
        rows.append({"pair": pair, "seed": seed, "pair_trial_id": pair_id,
                     "validation_accuracy": score, "epochs_completed": reps[0]["epochs_completed"],
                     "best_epoch": reps[0]["best_epoch"], **provenance})
        if report is not None:
            report({"default": mean(row["validation_accuracy"] for row in rows),
                    "completed_pairs": i})
    objective = aggregate(rows)
    write_json(trial_dir / "joint_summary.json", {
        "trial_id": trial_id, "sampled_parameters": sampled, "pairs": rows,
        "objective": objective, "objective_name": manifest["objective"],
        "metrics_schema_version": 5, "git_commit": manifest.get("git_commit"),
    })
    return objective


def launch(argv):
    a = parse_launch(argv)
    from utils.run_ids import generate_run_id
    group = ("hpo_binary_quick_" if a.quick else "hpo_binary_joint_") + generate_run_id()
    manifest = build_manifest(a, group)
    print(json.dumps(manifest, indent=2), flush=True)
    if a.dry_run:
        return
    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Commit or stash tracked changes before starting HPO.")
    data = Path(manifest["encoded_data"])
    if not data.is_file():
        raise FileNotFoundError(data)
    # Reject historical L0 checkouts for both smoke and primary experiments.
    git("merge-base", "--is-ancestor", "80acfc536fa244bc55b7c9d8ea479c14c7073577", "HEAD")
    if not a.cpu and "CUDA_VISIBLE_DEVICES" in os.environ:
        raise RuntimeError("Unset CUDA_VISIBLE_DEVICES before local NNI scheduling; use --gpu-indices.")
    import nni
    import torch
    from nni.experiment import Experiment
    if not a.cpu and max(a.gpu_indices) >= torch.cuda.device_count():
        raise RuntimeError("Requested GPU is not visible.")
    manifest.update(git_commit=git("rev-parse", "HEAD"), data_sha256=sha256(data),
                    nni_version=nni.__version__, torch_version=str(torch.__version__))
    output = ROOT / "results" / group
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", manifest)
    experiment = Experiment("local")
    c = experiment.config
    c.trial_command = manifest["trial_command"]
    c.trial_code_directory = str(ROOT)
    c.search_space = manifest["search_space"]
    c.tuner.name = manifest["tuner_name"]
    c.tuner.class_args = manifest["tuner_args"]
    c.max_trial_number = a.max_trials
    c.trial_concurrency = a.concurrency
    c.trial_gpu_number = manifest["trial_gpu_number"]
    if not a.cpu:
        c.training_service.gpu_indices = a.gpu_indices
        c.training_service.max_trial_number_per_gpu = a.trials_per_gpu
        c.training_service.use_active_gpu = True
    print(f"Manifest: {output / 'manifest.json'}; NNI dashboard port: {a.port}", flush=True)
    experiment.run(port=a.port)


def trial(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    a = p.parse_args(argv)
    manifest = json.loads(a.manifest.read_text())
    import nni
    import torch
    if manifest["fixed_parameters"]["cuda"] and torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one GPU visible to NNI trial.")
    if git("rev-parse", "HEAD") != manifest["git_commit"] or git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked source changed after HPO launch.")
    if Path(manifest["repo_root"]).resolve() != ROOT:
        raise RuntimeError("Trial imported source from an unexpected checkout.")
    result = run_trial(manifest, nni.get_next_parameter(), nni.get_trial_id(),
                       report=nni.report_intermediate_result)
    nni.report_final_result(result)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "trial":
        trial(sys.argv[2:])
    else:
        launch(sys.argv[1:])
