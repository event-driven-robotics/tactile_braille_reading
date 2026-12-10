"""Read-only diagnostics for completed NNI training HPO repetitions.

No NNI manager, PyTorch, GPU, or raw sensor dataset is needed. The output
contains validation/training metrics only, not test metrics or predictions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import shlex
import sqlite3
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS = ("training_accuracy", "validation_accuracy", "training_loss")
STATUSES = {"WAITING", "RUNNING", "SUCCEEDED", "FAILED",
            "USER_CANCELED", "SYS_CANCELED", "EARLY_STOPPED", "UNKNOWN"}


def read_nni_database(path, experiment_id):
    """Read the NNI 3.0 profile and status events without starting NNI."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only = ON")
        db.execute("BEGIN")
        profile = db.execute(
            "SELECT * FROM ExperimentProfile WHERE id=? ORDER BY revision DESC LIMIT 1",
            (experiment_id,),
        ).fetchone()
        if profile is None:
            raise ValueError(f"No profile for experiment {experiment_id}")
        profile = dict(profile)
        profile["params"] = json.loads(profile["params"])
        jobs = {}
        for event in db.execute("SELECT * FROM TrialJobEvent ORDER BY rowid"):
            tid = event["trialJobId"]
            if not tid or event["event"] not in STATUSES:
                continue
            job = jobs.setdefault(tid, {"trialJobId": tid})
            job["status"] = event["event"]
            if event["sequenceId"] is not None:
                job["sequenceId"] = event["sequenceId"]
            if event["event"] == "RUNNING":
                job["startTime"] = event["timestamp"]
            elif event["event"] not in {"WAITING", "UNKNOWN"}:
                job["endTime"] = event["timestamp"]
    return profile, list(jobs.values())


def command_settings(profile):
    command = shlex.split(profile["params"]["trialCommand"])
    def values(flag):
        i = command.index(flag) + 1
        end = next((j for j in range(i, len(command)) if command[j].startswith("--")), len(command))
        return command[i:end]
    group, = values("--group")
    if Path(group).name != group or group in {".", ".."}:
        raise ValueError("Invalid group in trial command")
    return group, [int(s) for s in values("--seeds")], values("--letters"), int(values("--epochs")[0])


def evaluation_metric(profile):
    command = shlex.split(profile["params"]["trialCommand"])
    mode = command[command.index("--evaluation-metric") + 1] if "--evaluation-metric" in command else "legacy_accuracy"
    if mode not in {"legacy_accuracy", "expected_accuracy"}:
        raise ValueError(f"Unknown evaluation metric {mode}")
    return mode


def is_diagnostic_history(name):
    return (name.startswith(("train_online_", "train_epoch_", "loss_train_", "reg_train_", "timing_", "weight_input_", "weight_recurrent_", "weight_output_"))
            or name == "loss_validation_classification"
            or (name.startswith("validation_") and name != "validation_accuracy"))


def json_value(value):
    """Preserve missing diagnostic quantities as null, not nonstandard JSON NaN."""
    if isinstance(value, list):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def read_local(profile, jobs, results_root):
    group, seeds, _, _ = command_settings(profile)
    root = results_root / group
    if not root.is_dir():
        raise FileNotFoundError(root)
    trials, curves, issues = [], [], []
    for job in jobs:
        tid = job["trialJobId"]
        if job["status"] != "SUCCEEDED":
            continue
        if Path(tid).name != tid or tid in {".", ".."}:
            issues.append(f"{tid}: invalid trial ID")
            continue
        folder = root / tid
        try:
            s = json.loads((folder / "hpo_summary.json").read_text())
            if s["seeds"] != seeds:
                raise ValueError("seed list differs from experiment")
            records = []
            for p in sorted(folder.glob("braille_reading_rsnn_*_rep_*.npz")):
                with np.load(p, allow_pickle=False) as d:
                    records.append({
                        "trial_id": tid, "learning_rate": float(d["learning_rate"]),
                        "nb_hidden": int(d["nb_hidden"]), "repetition": int(d["repetition"]),
                        "training_accuracy": d["acc_train"].tolist(),
                        "validation_accuracy": d["acc_validation"].tolist(),
                        "training_loss": d["loss_train"].tolist(),
                        "evaluation_metric": str(d["evaluation_metric"]) if "evaluation_metric" in d else "legacy_accuracy",
                        "training_accuracy_aggregation": str(d["training_accuracy_aggregation"]) if "training_accuracy_aggregation" in d else "historical_unspecified",
                        "loss_objective_version": str(d["loss_objective_version"]) if "loss_objective_version" in d else "historical_unspecified",
                        "diagnostics": {k: json_value(d[k].tolist()) for k in d.files
                                        if is_diagnostic_history(k) and d[k].ndim in (1, 2)},
                    })
            trials.append({"trial_id": tid, "learning_rate": s["learning_rate"],
                           "seeds": s["seeds"], "objective": s["objective"],
                           "evaluation_metric": s.get("evaluation_metric", "legacy_accuracy"),
                           "loss_objective_version": s.get("loss_objective_version", "historical_unspecified")})
            curves.extend(records)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(f"{tid}: {exc}")
    return trials, curves, issues


def read_snapshot(path):
    with zipfile.ZipFile(path) as archive:
        def read(name):
            return json.loads(archive.read(name + ".json"))
        return (read("experiment"), read("trial_jobs"), read("completed_trials"),
                read("learning_curves"), read("skipped"))


def chance_max_expectation(n, epochs, classes):
    """Expected maximum accuracy of independent uniform guesses across epochs."""
    p = 1 / classes
    cdf = 0.0
    expectation = 0.0
    for k in range(n):
        cdf += math.comb(n, k) * p**k * (1-p)**(n-k)
        expectation += 1 - min(cdf, 1.0)**epochs
    return expectation / n


def analyze(profile, jobs, trials, curves, issues, validation_size=None):
    group, seeds, letters, epochs = command_settings(profile)
    chance = 1 / len(letters)
    mode = evaluation_metric(profile)
    grouped = defaultdict(list)
    for row in curves:
        grouped[row["trial_id"]].append(row)
    job_by_id = {j["trialJobId"]: j for j in jobs}
    rows, trial_rows, epoch_rows = [], [], []
    issues = list(issues)
    for trial in trials:
        tid = trial["trial_id"]
        records = sorted(grouped[tid], key=lambda r: r["repetition"])
        try:
            if trial["seeds"] != seeds:
                raise ValueError("seed list differs from experiment")
            if trial.get("evaluation_metric", mode) != mode:
                raise ValueError("evaluation metric differs from experiment")
            if [r["repetition"] for r in records] != list(range(1, len(seeds)+1)):
                raise ValueError("missing or duplicate repetitions")
            if not math.isfinite(float(trial["learning_rate"])) or trial["learning_rate"] <= 0:
                raise ValueError("invalid learning rate")
            local_rows, local_epochs = [], []
            sizes = {r["nb_hidden"] for r in records}
            if len(sizes) != 1 or min(sizes) < 1:
                raise ValueError("invalid or inconsistent hidden size")
            for r, seed in zip(records, seeds):
                if not math.isclose(r["learning_rate"], trial["learning_rate"], rel_tol=1e-12):
                    raise ValueError("learning-rate mismatch")
                tr, va, loss = (np.asarray(r[k], dtype=float) for k in METRICS)
                if any(a.shape != (epochs,) or not np.isfinite(a).all() for a in (tr, va, loss)):
                    raise ValueError("nonfinite or incomplete full-budget curve")
                if any(np.any((a < 0) | (a > 1)) for a in (tr, va)):
                    raise ValueError("accuracy outside [0,1]")
                if r.get("evaluation_metric", mode) != mode:
                    raise ValueError("evaluation metric differs from experiment")
                if validation_size is not None and mode == "legacy_accuracy" and not np.allclose(
                        va * validation_size, np.rint(va * validation_size), atol=1e-8, rtol=0):
                    raise ValueError("validation accuracy incompatible with supplied validation size")
                best = int(np.argmax(va))
                last_best = int(np.flatnonzero(va == va[best])[-1])
                row = {"trial_id": tid, "learning_rate": r["learning_rate"],
                       "nb_hidden": r["nb_hidden"], "seed": seed, "repetition": r["repetition"],
                       "best_validation": float(va[best]), "first_best_epoch": best+1,
                       "last_best_epoch": last_best+1, "mean_validation": float(va.mean()),
                       "last5_validation": float(va[-5:].mean()), "final_validation": float(va[-1]),
                       "mean_training": float(tr.mean()), "final_training": float(tr[-1]),
                       "initial_loss": float(loss[0]), "final_loss": float(loss[-1]),
                       "final_loss_near_log_classes": bool(np.isclose(loss[-1], math.log(len(letters)), atol=1e-6, rtol=0)),
                       "first_above_chance_5pp": next((i+1 for i, v in enumerate(va) if v >= chance+.05-1e-12), None)}
                diagnostics = {}
                for name, values in r.get("diagnostics", {}).items():
                    if not is_diagnostic_history(name):
                        continue
                    a = np.asarray(values, dtype=float)
                    if a.shape not in ((epochs,), (epochs, len(letters))):
                        raise ValueError(f"Invalid diagnostic history shape: {name}")
                    diagnostics[name] = json_value(a.tolist())
                    row[name + "_at_best_epoch"] = diagnostics[name][last_best]
                    row[name + "_at_final_epoch"] = diagnostics[name][-1]
                row["evaluation_metric"] = mode
                row["training_accuracy_aggregation"] = r.get("training_accuracy_aggregation", "historical_unspecified")
                row["loss_objective_version"] = r.get("loss_objective_version", trial.get("loss_objective_version", "historical_unspecified"))
                if "loss_train_classification" in diagnostics:
                    final_nll = diagnostics["loss_train_classification"][-1]
                    row["final_classification_loss_near_log_classes"] = (
                        final_nll is not None and bool(np.isclose(final_nll, math.log(len(letters)), atol=1e-6, rtol=0)))
                local_rows.append(row)
                for i in range(epochs):
                    local_epochs.append({"trial_id": tid, "seed": seed, "epoch": i+1,
                                         "learning_rate": r["learning_rate"], "nb_hidden": r["nb_hidden"],
                                         "training_accuracy": float(tr[i]), "validation_accuracy": float(va[i]),
                                         "training_loss": float(loss[i]), "evaluation_metric": mode,
                                         "loss_objective_version": row["loss_objective_version"],
                                         "training_accuracy_aggregation": row["training_accuracy_aggregation"],
                                         **{name: values[i] for name, values in diagnostics.items()}})
            objective = float(np.mean([r["best_validation"] for r in local_rows]))
            if not math.isclose(objective, trial["objective"]["default"], abs_tol=1e-12, rel_tol=0):
                raise ValueError("saved objective differs from raw validation histories")
            job = job_by_id.get(tid, {})
            duration = None
            if job.get("startTime") is not None and job.get("endTime") is not None:
                duration = (job["endTime"] - job["startTime"]) / 60000
            trial_rows.append({"trial_id": tid, "sequence_id": job.get("sequenceId"),
                               "learning_rate": trial["learning_rate"], "nb_hidden": next(iter(sizes)),
                               "objective": objective, "evaluation_metric": mode,
                               "loss_objective_version": trial.get("loss_objective_version", "historical_unspecified"),
                               "mean_epoch_validation": float(np.mean([r["mean_validation"] for r in local_rows])),
                               "mean_last5_validation": float(np.mean([r["last5_validation"] for r in local_rows])),
                               "validation_std": float(np.std([r["best_validation"] for r in local_rows])),
                               "duration_minutes": duration})
            rows.extend(local_rows)
            epoch_rows.extend(local_epochs)
        except (KeyError, ValueError, TypeError) as exc:
            issues.append(f"{tid}: {exc}")
    if not rows:
        raise ValueError(f"No valid complete trials: {issues[:5]}")
    included = {r["trial_id"] for r in rows}
    by_seed = {}
    for i, seed in enumerate(seeds, 1):
        reps = [r for r in rows if r["seed"] == seed]
        raw = [r for r in curves if r["repetition"] == i and r["trial_id"] in included]
        counts = Counter((tuple(r["training_accuracy"]), tuple(r["validation_accuracy"])) for r in raw)
        by_seed[str(seed)] = {
            "repetitions": len(reps),
            "distinct_training_curves": len({tuple(r["training_accuracy"]) for r in raw}),
            "distinct_validation_curves": len({tuple(r["validation_accuracy"]) for r in raw}),
            "distinct_loss_curves": len({tuple(r["training_loss"]) for r in raw}),
            "largest_identical_accuracy_group": max(counts.values()),
            "mean_epoch_validation": float(np.mean([r["mean_validation"] for r in reps])),
            "mean_best_validation": float(np.mean([r["best_validation"] for r in reps])),
            "final_loss_near_log_classes": sum(r["final_loss_near_log_classes"] for r in reps),
        }
    trial_rows.sort(key=lambda r: (-r["objective"], r["trial_id"]))
    summary = {"experiment_id": profile["id"], "group": group, "seeds": seeds,
               "letters": letters, "epochs": epochs, "chance_accuracy": chance,
               "evaluation_metric": mode,
               "loss_objective_versions": sorted({r["loss_objective_version"] for r in rows}),
               "repetitions_with_classification_loss": sum("final_classification_loss_near_log_classes" in r for r in rows),
               "final_classification_loss_near_log_classes": sum(r.get("final_classification_loss_near_log_classes", False) for r in rows),
               "job_status_counts": dict(Counter(j["status"] for j in jobs)),
               "included_trials": len(trial_rows), "included_repetitions": len(rows),
               "included_epochs": len(epoch_rows),
               "mean_objective": float(np.mean([r["objective"] for r in trial_rows])),
               "median_objective": float(np.median([r["objective"] for r in trial_rows])),
               "best_trial": trial_rows[0], "top_trials": trial_rows[:10],
               "mean_epoch_validation": float(np.mean([r["mean_validation"] for r in rows])),
               "mean_last5_validation": float(np.mean([r["last5_validation"] for r in rows])),
               "final_loss_near_log_classes": sum(r["final_loss_near_log_classes"] for r in rows),
               "by_seed": by_seed, "issues": issues,
               "limitations": [
                   "Accuracy/loss histories cannot establish ties, silent readouts, gradient flow or quantized-weight changes.",
                   "Total training loss includes regularization; proximity to log(classes) is a diagnostic, not proof of uniform predictions.",
                   "Repeated best-epoch selection can amplify random validation fluctuations.",
                   "The chance model assumes independent uniform guesses, not the actual correlated network/seed process.",
                   "Only complete valid trials are analyzed; no test metrics are used."]}
    if mode == "expected_accuracy":
        summary["all_tied_expected_accuracy"] = chance
    elif validation_size is not None:
        summary["independent_guess_null"] = {
            "assumed_validation_size": validation_size,
            "expected_best_epoch_accuracy": chance_max_expectation(validation_size, epochs, len(letters)),
        }
    return summary, trial_rows, rows, epoch_rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, allow_nan=False) if isinstance(v, list) else v
                          for k, v in row.items()} for row in rows)


def plots(output, summary, trials, reps, epochs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, label in [("objective", "Best-epoch objective"),
                       ("mean_epoch_validation", "Mean across epochs"),
                       ("mean_last5_validation", "Mean last 5 epochs")]:
        ax.scatter([r["learning_rate"] for r in trials], [100*r[key] for r in trials],
                   s=17, alpha=.65, label=label)
    ax.axhline(100*summary["chance_accuracy"], linestyle="--", color="gray", label="Chance")
    ax.set(xscale="log", xlabel="Learning rate", ylabel="Validation accuracy (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "learning_rate.png", dpi=150)
    plt.close(fig)

    by_curve = defaultdict(list)
    for row in epochs:
        by_curve[(row["seed"], row["trial_id"])].append(row)
    fig, axes = plt.subplots(len(summary["seeds"]), 2, figsize=(11, 3*len(summary["seeds"])), squeeze=False)
    for i, seed in enumerate(summary["seeds"]):
        for (s, tid), curve in by_curve.items():
            if s != seed:
                continue
            x = [r["epoch"] for r in curve]
            axes[i, 0].plot(x, [100*r["validation_accuracy"] for r in curve], alpha=.15)
            axes[i, 1].plot(x, [r["training_loss"] for r in curve], alpha=.15)
        axes[i, 0].axhline(100*summary["chance_accuracy"], color="gray", linestyle="--")
        axes[i, 0].set(title=f"Seed {seed}: validation", ylabel="Accuracy (%)", xlabel="Epoch")
        axes[i, 1].set(title=f"Seed {seed}: total training loss", ylabel="Loss", xlabel="Epoch", yscale="symlog")
        axes[i, 1].axhline(math.log(len(summary["letters"])), color="gray", linestyle="--")
    fig.tight_layout()
    fig.savefig(output / "seed_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in summary["seeds"]:
        selected = [r for r in reps if r["seed"] == seed]
        ax.scatter([r["final_loss"] for r in selected], [100*r["best_validation"] for r in selected],
                   label=f"Seed {seed}", alpha=.6, s=20)
    ax.set(xscale="symlog", xlabel="Final total training loss", ylabel="Best validation accuracy (%)")
    ax.axvline(math.log(len(summary["letters"])), linestyle="--", color="gray")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "loss_vs_accuracy.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--experiment-id")
    source.add_argument("--snapshot", type=Path)
    parser.add_argument("--nni-root", type=Path, default=Path.home() / "nni-experiments")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--output", type=Path, help="New output directory (must not already exist).")
    parser.add_argument("--validation-size", type=int, help="Assumed validation sample count for independent-guess null.")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.validation_size is not None and args.validation_size < 1:
        parser.error("--validation-size must be positive")
    if args.snapshot:
        profile, jobs, trials, curves, issues = read_snapshot(args.snapshot)
    else:
        if Path(args.experiment_id).name != args.experiment_id or args.experiment_id in {".", ".."}:
            parser.error("Invalid experiment ID")
        database = args.nni_root / args.experiment_id / "db/nni.sqlite"
        profile, jobs = read_nni_database(database, args.experiment_id)
        trials, curves, issues = read_local(profile, jobs, args.results_root)
    summary, trial_rows, reps, epoch_rows = analyze(profile, jobs, trials, curves, issues, args.validation_size)
    output = args.output or (args.results_root / "analysis" /
                             f"{profile['id']}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    write_csv(output / "trials.csv", trial_rows)
    write_csv(output / "repetitions.csv", reps)
    write_csv(output / "epochs.csv", epoch_rows)
    if not args.no_plots:
        plots(output, summary, trial_rows, reps, epoch_rows)
    archive_path = output.with_name(output.name + ".zip")
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(output.iterdir()):
            archive.write(p, p.name)
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"\nAnalysis: {output}\nArchive: {archive_path}")


if __name__ == "__main__":
    main()
