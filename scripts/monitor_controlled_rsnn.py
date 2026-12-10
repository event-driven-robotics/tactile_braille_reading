"""Read-only live and offline diagnostics for a controlled RSNN grid.

Works with existing schema-v3 logs/NPZs and schema-v4 epoch journals.
No GPU, PyTorch, NNI or training imports. Never reads test metrics.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import zipfile
from statistics import median, mean

BATCH = re.compile(r"Epoch (\d+)/(\d+), batch (\d+)/(\d+)")
EPOCH = re.compile(r"Epoch (\d+)/(\d+) complete - (?:Online train|Train) ([\d.]+)%, Validation ([\d.]+)%, Mean loss: (\S+)")
SEED = re.compile(r"Repetition training seed: (\d+)")
CLASSIFICATION_FIELDS = {
    "accuracy_expected", "accuracy_expected_macro", "accuracy_expected_per_class",
    "accuracy_discrete", "class_sample_count", "margin_mean", "margin_median",
    "margin_mean_per_class", "margin_median_per_class", "margin_positive_fraction_per_class",
    "margin_p10", "margin_p25", "margin_positive_fraction", "margin_zero_fraction",
    "margin_negative_fraction", "score_correct_mean", "score_incorrect_max_mean",
    "score_incorrect_mean", "score_incorrect_total_mean", "tie_fraction",
    "output_silent_fraction", "hidden_spikes_mean", "predictive_entropy_normalized",
    "loss_classification", "loss_classification_per_class",
}
TIMING_FIELDS = {
    "timing_epoch_seconds", "timing_optimization_seconds", "timing_batch_mean_seconds",
    "timing_batch_median_seconds", "timing_batch_count",
    "timing_train_evaluation_seconds", "timing_validation_seconds",
}
METRICS = {
    "loss_train", "acc_train", "acc_validation", "loss_validation_classification",
    "loss_train_classification", "loss_train_reg_spikes", "loss_train_reg_neurons",
    "reg_train_spikes_raw", "reg_train_neurons_raw", "train_epoch_accuracy",
    "train_epoch_evaluated", *TIMING_FIELDS,
} | {prefix + field for prefix in ("train_online_", "train_epoch_", "validation_")
     for field in CLASSIFICATION_FIELDS}
PROVENANCE_FIELDS = {
    "metrics_schema_version", "loss_objective_version", "score_type", "evaluation_metric",
    "class_labels", "classification_window_steps", "training_accuracy_aggregation",
    "training_loss_aggregation", "validation_loss_aggregation", "train_eval_interval",
    "reg_spikes_coefficient", "reg_neurons_coefficient", "eprop", "eprop_mode",
    "nb_hidden", "batch_size", "learning_rate", "nb_epochs", "random_tie_breaking",
    "quantize_weights", "split_seed", "repository_commit", "repository_dirty", "gpu_model",
    "split_fingerprint", "dataset_identifier", "linear_decay", "lower_bound",
}


def timestamp(line):
    return datetime.fromisoformat(line[:23])


def read_log(path, seeds):
    rows, batch_seconds, epoch_seconds = {}, [], []
    rep, last_batch, last_epoch = 0, None, None
    if not path.exists():
        return rows, batch_seconds, epoch_seconds
    for line in path.read_text(errors="replace").splitlines(keepends=True):
        if not line.endswith("\n"):
            continue
        if match := SEED.search(line):
            seed = int(match[1])
            if seed not in seeds:
                raise ValueError(f"Unknown training seed {seed}")
            rep = seeds.index(seed) + 1
            last_batch = last_epoch = None
        elif rep and (match := BATCH.search(line)):
            epoch, _, batch, _ = map(int, match.groups())
            t = timestamp(line)
            if last_batch and (epoch, batch) == (last_batch[0], last_batch[1]+1):
                batch_seconds.append((t-last_batch[2]).total_seconds())
            last_batch = (epoch, batch, t)
        elif rep and (match := EPOCH.search(line)):
            epoch = int(match[1])
            t = timestamp(line)
            duration = (t-last_epoch).total_seconds() if last_epoch else None
            if duration is not None:
                epoch_seconds.append(duration)
            last_epoch = t
            rows[rep, epoch] = {
                "repetition": rep, "seed": seeds[rep-1], "epoch": epoch,
                "acc_train": float(match[3])/100, "acc_validation": float(match[4])/100,
                "loss_train": float(match[5]), "source": "log_rounded",
                "timestamp": t.isoformat(), "timing_epoch_seconds": duration,
                "timing_source": "log_interval" if duration is not None else "unavailable",
                "training_accuracy_aggregation": ("online_sample_mean_expected_accuracy"
                    if "Online train" in line else "full_training_set_at_epoch_end"),
            }
    return rows, batch_seconds, epoch_seconds


def is_metric(key):
    return key in METRICS


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def read_journal(path, seeds):
    """Ignore an incomplete trailing record, but not corrupt complete lines."""
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    records = {}
    for line in lines:
        if not line.endswith(b"\n"):
            continue
        row = json.loads(line)
        rep, epoch = int(row["repetition"]), int(row["epoch"])
        if not 1 <= rep <= len(seeds) or epoch < 1:
            raise ValueError(f"Invalid journal row in {path}")
        if row.get("seed") != seeds[rep-1]:
            raise ValueError(f"Journal seed mismatch in {path}")
        if (rep, epoch) in records:
            raise ValueError(f"Duplicate journal epoch in {path}")
        records[rep, epoch] = {
            "repetition": rep, "seed": seeds[rep-1], "epoch": epoch,
            "source": "journal",
            **{k: clean(v) for k, v in row.items() if k in PROVENANCE_FIELDS},
            "training_accuracy_aggregation": row.get("training_accuracy_aggregation", "online_sample_mean_expected_accuracy"),
            **({"timing_source": "measured_epoch"} if row.get("timing_epoch_seconds") is not None else {}),
            **{k: clean(v) for k,v in row.items() if is_metric(k)},
        }
    return records


def read_npz(path, seeds):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        rep = int(data["repetition"])
        if not 1 <= rep <= len(seeds):
            raise ValueError(f"Invalid repetition in {path}")
        n = len(data["loss_train"])
        arrays = {}
        for key in data.files:
            if is_metric(key):
                a = data[key]
                if a.ndim in (1, 2) and len(a) == n:
                    arrays[key] = clean(a.tolist())
        return {(rep, i+1): {
            "repetition": rep, "seed": seeds[rep-1], "epoch": i+1,
            "source": "npz",
            **{k: clean(data[k].tolist()) for k in PROVENANCE_FIELDS if k in data},
            **({"timing_source": "measured_epoch"} if "timing_epoch_seconds" in arrays else {}),
            **{k: values[i] for k, values in arrays.items()},
        } for i in range(n)}


def merge_epoch(previous, current, issues, identity):
    """Preserve usable timing fallbacks; expose conflicting exact records."""
    result = dict(previous)
    exact = {"journal", "npz"}
    if previous.get("source") in exact and current.get("source") in exact:
        for key in METRICS & previous.keys() & current.keys():
            if key in TIMING_FIELDS and previous.get("timing_source") != "measured_epoch":
                continue
            left, right = previous[key], current[key]
            if left is not None and right is not None and left != right:
                issues.append(f"{identity}: conflicting exact {key} ({previous['source']} vs {current['source']})")
                result["exact_conflict"] = True
    for key, value in current.items():
        if key == "timing_source":
            continue
        if key in TIMING_FIELDS and value is None and result.get(key) is not None:
            continue
        # A rounded value must not masquerade as an exact diagnostic.
        if key in METRICS and key not in TIMING_FIELDS and previous.get("source") == "log_rounded":
            if key not in current:
                continue
        result[key] = value
    if current.get("timing_epoch_seconds") is not None:
        result["timing_source"] = current.get("timing_source", "measured_epoch")
    elif result.get("timing_epoch_seconds") is None:
        result["timing_source"] = "unavailable"
    return result


def collect(run):
    plan = json.loads((run / "experiment_plan.json").read_text())
    status = json.loads((run / "condition_results.json").read_text())
    seeds = plan["seeds"]
    budget = plan["fixed_parameters"]["epochs"]
    logs = run.parents[1] / "logs" / run.name
    all_rows, conditions, issues = [], [], []
    by_id = {row["trial_id"]: row for row in status}
    for condition in plan["conditions"]:
        trial = condition["trial_id"]
        state = by_id.get(trial, {"status": "QUEUED"})
        rows, bt, et = read_log(logs / trial / f"training_log_{trial}.txt", seeds)
        for pattern, reader in (("epoch_metrics_rep_*.jsonl", read_journal),
                                ("braille_reading_rsnn_*_rep_*.npz", read_npz)):
            for path in sorted((run / trial).glob(pattern)):
                try:
                    for key, record in reader(path, seeds).items():
                        rows[key] = merge_epoch(rows.get(key, {}), record, issues, f"{trial}/{key[0]}/{key[1]}")
                except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                    issues.append(f"{path.name}: {exc}")
        valid = []
        for (rep, epoch), row in sorted(rows.items()):
            if epoch > budget:
                issues.append(f"{trial} rep {rep}: epoch {epoch} exceeds budget")
                continue
            row.update(trial_id=trial, gpu=state.get("device"),
                       learning_rate=condition["learning_rate"], reg_neurons=condition["reg_neurons"])
            valid.append(row)
        all_rows.extend(valid)
        measured = [r["timing_epoch_seconds"] for r in valid if r.get("timing_source") == "measured_epoch" and r.get("timing_epoch_seconds") is not None]
        duration = median(measured[-5:]) if measured else (median(et[-5:]) if et else None)
        measured_batches = [r["timing_batch_median_seconds"] for r in valid if r.get("timing_batch_median_seconds") is not None]
        latest = valid[-1] if valid else {}
        conditions.append({**condition, "status": state["status"], "gpu": state.get("device"),
                           "completed_epochs": len(valid), "planned_epochs": budget*len(seeds),
                           "seed": latest.get("seed"), "latest_validation": latest.get("acc_validation"),
                           "latest_loss": latest.get("loss_train"),
                           "latest_margin": latest.get("validation_margin_mean"),
                           "latest_tie": latest.get("validation_tie_fraction"),
                           "seconds_per_batch": median(measured_batches[-5:]) if measured_batches else (median(bt[-20:]) if bt else None),
                           "epoch_timing_source": "measured_epoch" if measured else ("log_interval" if et else "unavailable"),
                           "batch_timing_source": "measured_epoch" if measured_batches else ("log_interval" if bt else "unavailable"),
                           **{k: state.get(k) for k in ("started_at", "finished_at", "duration_seconds")},
                           "seconds_per_epoch": duration,
                           "remaining_hours_at_current_rate": duration*max(0,budget*len(seeds)-len(valid))/3600 if duration else None})
    return plan, conditions, all_rows, issues


def throughput(rows, minutes):
    """Observed completed epochs in a trailing window, not estimated kernel speed."""
    times = [(datetime.fromisoformat(r["timestamp"]), r.get("gpu")) for r in rows if r.get("timestamp")]
    if not times:
        return {}
    now = datetime.now(tz=times[-1][0].tzinfo)
    counts = {}
    for t, gpu in times:
        if 0 <= (now-t).total_seconds() <= minutes*60 and gpu is not None:
            counts[gpu] = counts.get(gpu, 0) + 1
    return {gpu: count/minutes for gpu, count in sorted(counts.items())}


def repetition_summary(rows, plan):
    """Report each observed repetition; only full-budget curves are comparable."""
    budget = plan["fixed_parameters"]["epochs"]
    grouped = {}
    for row in rows:
        grouped.setdefault((row["trial_id"], row["repetition"]), []).append(row)
    result = []
    for (trial, repetition), curve in sorted(grouped.items()):
        curve.sort(key=lambda r: r["epoch"])
        values = [r for r in curve if r.get("acc_validation") is not None]
        if not values:
            continue
        best = max(values, key=lambda r: (r["acc_validation"], r["epoch"]))
        final = curve[-1]
        complete = [r["epoch"] for r in curve] == list(range(1, budget+1))
        record = {k: final.get(k) for k in ("trial_id", "repetition", "seed", "gpu", "learning_rate", "reg_neurons")}
        record.update(epochs_observed=len(curve), full_budget=complete,
                      exact_full_budget=complete and all(r["source"] in {"journal", "npz"} and not r.get("exact_conflict") and r.get("acc_validation") is not None for r in curve),
                      best_epoch=best["epoch"], best_validation=best["acc_validation"],
                      latest_validation=final.get("acc_validation"))
        for k in ("loss_validation_classification", "validation_margin_mean",
                  "validation_tie_fraction", "validation_output_silent_fraction",
                  "validation_hidden_spikes_mean", "validation_accuracy_expected_per_class",
                  "loss_train_classification", "loss_train_reg_spikes", "loss_train_reg_neurons"):
            record[k + "_at_best_epoch"] = best.get(k)
            record[k + "_latest"] = final.get(k)
        result.append(record)
    return result


def paired_comparisons(repetitions):
    """Within-LR L2 contrasts using only shared exact full-budget seeds."""
    groups = {}
    for row in repetitions:
        if row["exact_full_budget"]:
            groups.setdefault((row["learning_rate"], row["reg_neurons"]), {})[row["seed"]] = row
    contrasts = []
    for (lr, l2), treated in sorted(groups.items()):
        if l2 == 0:
            continue
        baseline = groups.get((lr, 0), {})
        shared = sorted(set(treated) & set(baseline))
        if not shared:
            continue
        deltas = [treated[s]["best_validation"] - baseline[s]["best_validation"] for s in shared]
        contrasts.append({"learning_rate": lr, "reg_neurons": l2, "baseline_reg_neurons": 0,
                          "shared_seeds": shared, "paired_count": len(shared),
                          "mean_best_validation_delta": mean(deltas), "seed_deltas": deltas,
                          "different_gpu_seeds": [s for s in shared if treated[s]["gpu"] != baseline[s]["gpu"]]})
    return contrasts


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:json.dumps(v,allow_nan=False) if isinstance(v,list) else v for k,v in r.items()} for r in rows)


def plots(output, rows, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = [
        ("acc_validation", "Validation expected accuracy"),
        ("train_online_accuracy_expected", "Online training expected accuracy"),
        ("train_epoch_accuracy_expected", "Fixed-weight training expected accuracy"),
        ("loss_train", "Total training loss"),
        ("loss_train_classification", "Classification NLL"),
        ("loss_train_reg_spikes", "Weighted L1"),
        ("loss_train_reg_neurons", "Weighted L2"),
        ("loss_validation_classification", "Validation classification NLL"),
        ("validation_margin_mean", "Validation true-class margin"),
        ("validation_accuracy_expected_macro", "Macro expected validation accuracy"),
        ("validation_tie_fraction", "Validation tie fraction"),
        ("validation_output_silent_fraction", "Output silence fraction"),
        ("validation_hidden_spikes_mean", "Hidden spikes/sample/neuron"),
        ("timing_epoch_seconds", "Epoch wall-clock seconds"),
        ("timing_optimization_seconds", "Optimization phase seconds"),
        ("timing_batch_median_seconds", "Median batch wall-clock seconds"),
        ("timing_train_evaluation_seconds", "Training evaluation seconds"),
        ("timing_validation_seconds", "Validation evaluation seconds"),
    ]
    groups = {}
    for r in rows:
        groups.setdefault((r["trial_id"],r["seed"]), []).append(r)
    for key, label in metrics:
        if not any(r.get(key) is not None for r in rows):
            continue
        fig, ax = plt.subplots(figsize=(10,5))
        for (trial,seed), curve in sorted(groups.items()):
            points = [(r["epoch"], r[key]) for r in curve if r.get(key) is not None]
            if points:
                x,y = zip(*points)
                ax.plot(x,y,label=f"{trial}/{seed}",alpha=.7)
        if key in {"acc_validation", "train_online_accuracy_expected", "train_epoch_accuracy_expected", "validation_accuracy_expected_macro"}:
            ax.axhline(1/classes,linestyle="--",color="gray",label="Uniform chance")
        ax.set(xlabel="Epoch within repetition",ylabel=label,title=label)
        if len(groups) <= 12:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output / f"{key}.png", dpi=140)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--window-minutes",type=float,default=10)
    parser.add_argument("--output",type=Path,help="New analysis directory; never modifies run files.")
    parser.add_argument("--plots",action="store_true")
    args = parser.parse_args(argv)
    if args.window_minutes <= 0 or not math.isfinite(args.window_minutes):
        parser.error("Window must be finite and positive.")
    if args.plots and not args.output:
        parser.error("--plots requires --output")
    run = args.run.resolve()
    plan, conditions, rows, issues = collect(run)
    print(f"{'Trial':<12} {'GPU':<4} {'Status':<10} {'Epochs':<9} {'s/batch':>8} {'s/epoch':>8} {'Val %':>8} {'ETA h':>8}")
    def fmt(x):
        return "-" if x is None else f"{x:.2f}"
    for c in conditions:
        v = c["latest_validation"]
        print(f"{c['trial_id']:<12} {str(c['gpu'] or '-'):<4} {c['status']:<10} "
              f"{c['completed_epochs']}/{c['planned_epochs']:<6} {fmt(c['seconds_per_batch']):>8} "
              f"{fmt(c['seconds_per_epoch']):>8} {fmt(100*v if v is not None else None):>8} "
              f"{fmt(c['remaining_hours_at_current_rate']):>8}")
    print(f"Progress: {len(rows)}/{plan['planned_epochs']} epochs")
    rates = throughput(rows,args.window_minutes)
    print(f"Observed epochs/min over last {args.window_minutes:g} min: {rates}; total={sum(rates.values()):.2f}")
    timing_path = run / "scheduler_timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    full_grid_rate = None
    if timing.get("status") == "SUCCEEDED" and len(rows) == plan["planned_epochs"] and timing.get("wall_seconds", 0) > 0:
        full_grid_rate = 60 * len(rows) / timing["wall_seconds"]
        print(f"Complete grid throughput (including startup and artifact overhead): {full_grid_rate:.2f} epochs/min")
    for issue in issues:
        print("Read warning:",issue)
    if args.output:
        output = args.output.resolve()
        output.mkdir(parents=True,exist_ok=False)
        repetitions = repetition_summary(rows, plan)
        contrasts = paired_comparisons(repetitions)
        write_csv(output/"repetitions.csv", repetitions)
        write_csv(output/"paired_l2_comparisons.csv", contrasts)
        write_csv(output/"epochs.csv", rows)
        write_csv(output/"conditions.csv",conditions)
        (output/"summary.json").write_text(json.dumps({"conditions":conditions,"observed_epochs_per_minute":rates,
            "scheduler_timing":timing,"full_grid_epochs_per_minute":full_grid_rate,
            "issues":issues,"repetitions":repetitions,"paired_l2_comparisons":contrasts,"planned_epochs":plan["planned_epochs"],
            "completed_epochs":len(rows),"classes":plan["fixed_parameters"]["letters"]},indent=2,allow_nan=False)+"\n")
        if args.plots:
            plots(output,rows,len(plan["fixed_parameters"]["letters"]))
        print(f"Analysis: {output}")


if __name__ == "__main__":
    main()
