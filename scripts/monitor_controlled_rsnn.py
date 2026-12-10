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
DIAGNOSTIC_PREFIXES = ("train_online_", "train_epoch_", "validation_", "loss_train_", "reg_train_", "timing_")
METRICS = ("loss_train", "acc_train", "acc_validation", "loss_validation_classification")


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
            }
    return rows, batch_seconds, epoch_seconds


def is_metric(key):
    return key in METRICS or key.startswith(DIAGNOSTIC_PREFIXES) and key not in {
        "validation_accuracy", "validation_loss_aggregation"}


def clean(value):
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
            "source": "journal", **{k: v for k,v in row.items() if is_metric(k)},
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
            "source": "npz", **{k: values[i] for k, values in arrays.items()},
        } for i in range(n)}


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
                        rows[key] = {**rows.get(key, {}), **record}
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
        duration = median(et[-5:]) if et else None
        latest = valid[-1] if valid else {}
        conditions.append({**condition, "status": state["status"], "gpu": state.get("device"),
                           "completed_epochs": len(valid), "planned_epochs": budget*len(seeds),
                           "seed": latest.get("seed"), "latest_validation": latest.get("acc_validation"),
                           "latest_loss": latest.get("loss_train"),
                           "latest_margin": latest.get("validation_margin_mean"),
                           "latest_tie": latest.get("validation_tie_fraction"),
                           "seconds_per_batch": median(bt[-20:]) if bt else None,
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


def shadow_stop(rows, classes, min_epochs=15, patience=8):
    """Conservative candidate, offline only; never stops a training process.

    Require full diagnostics, persistent near-uniform validation NLL and
    chance-level expected accuracy, plus no meaningful margin/accuracy gain.
    Thresholds are hypotheses to validate on complete curves, not guarantees.
    """
    needed = ("loss_validation_classification", "validation_accuracy_expected",
              "validation_margin_mean")
    for end in range(min_epochs, len(rows)+1):
        window = rows[end-patience:end]
        if len(window) < patience or any(
            row.get(k) is None for row in window for k in needed):
            continue
        if [r["epoch"] for r in window] != list(range(window[-1]["epoch"]-patience+1, window[-1]["epoch"]+1)):
            continue
        acc = [r[needed[1]] for r in window]
        nll = [r[needed[0]] for r in window]
        margin = [r[needed[2]] for r in window]
        if (max(acc) <= 1/classes+.02 and min(nll) >= math.log(classes)-.02
                and max(acc[1:])-acc[0] <= .01 and nll[0]-min(nll[1:]) <= .02
                and max(margin[1:])-margin[0] <= .1):
            return window[-1]["epoch"]
    return None


def replay(rows, plan, min_epochs=15, patience=8):
    """Report hypothetical savings and missed later gains only on full repetitions."""
    groups = {}
    for row in rows:
        groups.setdefault((row["trial_id"],row["repetition"]), []).append(row)
    result = []
    budget = plan["fixed_parameters"]["epochs"]
    classes = len(plan["fixed_parameters"]["letters"])
    for (trial, rep), curve in sorted(groups.items()):
        curve.sort(key=lambda r:r["epoch"])
        if [r["epoch"] for r in curve] != list(range(1,budget+1)):
            continue
        if any(r.get("validation_accuracy_expected") is None or
               r.get("loss_validation_classification") is None or
               r.get("validation_margin_mean") is None for r in curve):
            continue
        stop = shadow_stop(curve, classes, min_epochs=min_epochs, patience=patience)
        acc = [r["validation_accuracy_expected"] for r in curve]
        result.append({"trial_id":trial,"repetition":rep,"hypothetical_stop_epoch":stop,
                       "epochs_saved":budget-stop if stop else 0,
                       "best_accuracy_full":max(acc),
                       "best_accuracy_if_stopped":max(acc[:stop]) if stop else max(acc),
                       "missed_gain":max(acc)-max(acc[:stop]) if stop else 0.})
    return result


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
    parser.add_argument("--shadow-min-epochs",type=int,default=15)
    parser.add_argument("--shadow-patience",type=int,default=8)
    args = parser.parse_args(argv)
    if args.window_minutes <= 0 or not math.isfinite(args.window_minutes):
        parser.error("Window must be finite and positive.")
    if not 2 <= args.shadow_patience <= args.shadow_min_epochs:
        parser.error("Require 2 <= shadow patience <= minimum epochs.")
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
        shadow = replay(rows,plan,args.shadow_min_epochs,args.shadow_patience)
        shadow_summary = {"minimum_epochs":args.shadow_min_epochs,"patience":args.shadow_patience,
                          "complete_repetitions_with_diagnostics":len(shadow),
                          "would_stop":sum(r["hypothetical_stop_epoch"] is not None for r in shadow),
                          "would_miss_later_gain":sum(r["missed_gain"] > 1e-12 for r in shadow),
                          "epochs_saved":sum(r["epochs_saved"] for r in shadow),
                          "largest_missed_gain":max((r["missed_gain"] for r in shadow),default=None)}
        write_csv(output/"epochs.csv", rows)
        write_csv(output/"conditions.csv",conditions)
        (output/"summary.json").write_text(json.dumps({"conditions":conditions,"observed_epochs_per_minute":rates,
            "scheduler_timing":timing,"full_grid_epochs_per_minute":full_grid_rate,
            "issues":issues,"shadow_early_stopping":shadow,"shadow_summary":shadow_summary,"planned_epochs":plan["planned_epochs"],
            "completed_epochs":len(rows),"classes":plan["fixed_parameters"]["letters"]},indent=2,allow_nan=False)+"\n")
        if args.plots:
            plots(output,rows,len(plan["fixed_parameters"]["letters"]))
        print(f"Analysis: {output}")


if __name__ == "__main__":
    main()
