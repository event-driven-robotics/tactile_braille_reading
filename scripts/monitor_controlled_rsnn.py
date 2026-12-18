"""Read-only live and offline diagnostics for a controlled RSNN grid.

Works with existing schema-v3 logs/NPZs and schema-v4 epoch journals.
No GPU, PyTorch, NNI or training imports. Never exports test metrics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import zipfile
from statistics import median, mean

BATCH = re.compile(r"Epoch (\d+)/(\d+), batch (\d+)/(\d+)")
EPOCH = re.compile(r"Epoch (\d+)/(\d+) complete - (?:Online train|Train) ([\d.]+)%, Validation ([\d.]+)%, Mean loss: (\S+)")
SEED = re.compile(r"Repetition training seed: (\d+)")
REPETITION = re.compile(r"Starting repetition (\d+) of (\d+)")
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
    "loss_train_legacy_mean_of_batch_means", "loss_train_classification_legacy_batch_mean",
    "loss_train_reg_spikes_legacy_batch_mean", "loss_train_reg_neurons_legacy_batch_mean",
    "weight_recurrent_active_eligible_entries", "weight_recurrent_active_master_relative_l2_change",
    "weight_recurrent_active_master_mean_abs_change", "weight_recurrent_active_effective_changed_fraction",
    "weight_recurrent_active_effective_mean_abs_change",
    "reg_train_spikes_raw", "reg_train_neurons_raw", "train_epoch_accuracy",
    "train_epoch_evaluated", *TIMING_FIELDS,
} | {prefix + field for prefix in ("train_online_", "train_epoch_", "validation_")
     for field in CLASSIFICATION_FIELDS} | {f"weight_{matrix}_{field}" for matrix in ("input","recurrent","output")
     for field in ("master_relative_l2_change","master_mean_abs_change","effective_changed_fraction","effective_mean_abs_change")}
# Explicit allowlist; only scalar summaries, never gradient tensors.
METRICS |= {"gradient_sampled", "gradient_batch_index", "gradient_batch_size",
            "gradient_measurement_seconds"} | {
    f"gradient_{matrix}_{suffix}" for matrix in ("input","recurrent","output")
    for suffix in ("classification_l2_norm","l1_l2_norm","l2_l2_norm","total_l2_norm",
                   "classification_l1_cosine","classification_l2_cosine","l1_l2_cosine",
                   "sum_residual_l2_norm")
}
PROVENANCE_FIELDS = {
    "metrics_schema_version", "loss_objective_version", "score_type", "evaluation_metric",
    "class_labels", "classification_window_steps", "effective_supervision_steps", "eligibility_variant", "training_accuracy_aggregation",
    "training_loss_aggregation", "validation_loss_aggregation", "train_eval_interval",
    "classification_loss_aggregation", "regularizer_aggregation", "weight_telemetry_version", "allow_autapses",
    "reg_spikes_coefficient", "reg_neurons_coefficient", "eprop", "eprop_mode",
    "nb_hidden", "batch_size", "learning_rate", "nb_epochs", "random_tie_breaking",
    "quantize_weights", "split_seed", "repository_commit", "repository_dirty", "gpu_model",
    "split_fingerprint", "dataset_identifier", "preprocessing_identifier", "data_manifest_file", "linear_decay", "lower_bound",
    "repetition_seed", "rng_run_seed", "rng_master_seed", "rng_policy", "rng_manifest_file",
    "numerical_integrity_policy", "realized_dtype", "evaluation_noise", "evaluation_seed", "epochs", "run_id", "data_steps", "weight_telemetry", "validation_samples", "gradient_sample_interval",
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
        elif match := REPETITION.search(line):
            rep = int(match[1])
            if not 1 <= rep <= len(seeds):
                raise ValueError(f"Unknown repetition {rep}")
            last_batch = last_epoch = None
        elif rep and (match := BATCH.search(line)):
            epoch, _, batch, _ = map(int, match.groups())
            t = timestamp(line)
            if last_batch and (epoch, batch) == (last_batch[0], last_batch[1]+1):
                elapsed = (t-last_batch[2]).total_seconds()
                if elapsed >= 0:
                    batch_seconds.append(elapsed)
            last_batch = (epoch, batch, t)
        elif rep and (match := EPOCH.search(line)):
            epoch = int(match[1])
            t = timestamp(line)
            duration = (t-last_epoch).total_seconds() if last_epoch else None
            if duration is not None and duration < 0:
                duration = None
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
    for row in rows.values():
        row["metric_sources"] = {k: ("log_rounded" if v is not None else "unavailable") for k, v in row.items() if k in METRICS}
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
        if seeds[rep-1] is not None and row.get("seed") != seeds[rep-1]:
            raise ValueError(f"Journal seed mismatch in {path}")
        if (rep, epoch) in records:
            raise ValueError(f"Duplicate journal epoch in {path}")
        records[rep, epoch] = {
            "repetition": rep, "seed": row.get("seed"), "epoch": epoch,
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
        recorded_seed = int(data["repetition_seed"]) if "repetition_seed" in data else seeds[rep-1]
        if seeds[rep-1] is not None and recorded_seed != seeds[rep-1]:
            raise ValueError(f"NPZ seed mismatch in {path}")
        metadata = {k: clean(data[k].tolist()) for k in PROVENANCE_FIELDS if k in data}
        arrays = {}
        for key in data.files:
            if is_metric(key):
                a = data[key]
                if a.ndim in (1, 2) and len(a) == n:
                    arrays[key] = clean(a.tolist())
        return {(rep, i+1): {
            "repetition": rep, "seed": recorded_seed, "epoch": i+1,
            "source": "npz",
            **metadata,
            **({"timing_source": "measured_epoch"} if "timing_epoch_seconds" in arrays else {}),
            **{k: values[i] for k, values in arrays.items()},
        } for i in range(n)}


def merge_epoch(previous, current, issues, identity):
    """Preserve usable timing fallbacks; expose conflicting exact records."""
    result = dict(previous)
    sources = dict(previous.get("metric_sources", {}))
    exact = {"journal", "npz"}
    if previous.get("source") in exact and current.get("source") in exact:
        for key in (METRICS | PROVENANCE_FIELDS | {"seed"}) & previous.keys() & current.keys():
            if key in METRICS and previous.get("metric_sources", {}).get(key, previous.get("source")) not in exact:
                continue
            if key in TIMING_FIELDS and previous.get("timing_source") != "measured_epoch":
                continue
            left, right = previous[key], current[key]
            if left is not None and right is not None and left != right:
                issues.append(f"{identity}: conflicting exact {key} ({previous['source']} vs {current['source']})")
                result["exact_conflict"] = True
    if previous.get("source") == current.get("source") and current.get("source") in exact:
        issues.append(f"{identity}: duplicate {current['source']} epoch")
        result["exact_conflict"] = True
    for key, value in current.items():
        if key in TIMING_FIELDS and value is not None and (not isinstance(value,(int,float)) or not math.isfinite(value) or value < 0):
            issues.append(f"{identity}: invalid timing {key}")
            value = None
        if key == "timing_source":
            continue
        if key in PROVENANCE_FIELDS | {"seed"} and value is None and result.get(key) is not None:
            continue
        if key in TIMING_FIELDS and value is None and result.get(key) is not None:
            continue
        result[key] = value
        if key in METRICS:
            sources[key] = current.get("source") if value is not None else "unavailable"
    result["metric_sources"] = sources
    if sources.get("timing_epoch_seconds") in exact and result.get("timing_epoch_seconds") is not None:
        result["timing_source"] = "measured_epoch"
    elif sources.get("timing_epoch_seconds") == "log_rounded" and result.get("timing_epoch_seconds") is not None:
        result["timing_source"] = "log_interval"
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
        try:
            rows, bt, et = read_log(logs / trial / f"training_log_{trial}.txt", seeds)
        except (OSError,ValueError) as exc:
            issues.append(f"{trial}: log read error: {exc}")
            rows, bt, et = {}, [], []
        for pattern, reader in (("epoch_metrics_rep_*.jsonl", read_journal),
                                ("braille_reading_rsnn_*_rep_*.npz", read_npz)):
            for path in sorted((run / trial).glob(pattern)):
                try:
                    for key, record in reader(path, seeds).items():
                        rows[key] = merge_epoch(rows.get(key, {}), record, issues, f"{trial}/{key[0]}/{key[1]}")
                except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                    issues.append(f"{path.name}: {exc}")
        # A failed-repetition marker dominates earlier valid epoch artifacts.
        failed_reps = set()
        failures = sorted((run / trial).glob("failed_rep_*.json"))
        for failure in failures:
            try:
                failure_status = json.loads(failure.read_text())
                failed_reps.add(int(failure_status["repetition"]) + 1)
                issues.append(f"{trial}/{failure.name}: {failure_status.get('stage')}: {failure_status.get('error')}")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                issues.append(f"{trial}/{failure.name}: unreadable failure marker: {exc}")
        valid = []
        for (rep, epoch), row in sorted(rows.items()):
            if epoch > budget:
                issues.append(f"{trial} rep {rep}: epoch {epoch} exceeds budget")
                continue
            row.update(trial_id=trial, gpu=state.get("device"),
                       learning_rate=condition["learning_rate"], reg_neurons=condition["reg_neurons"])
            if "reg_spikes" in condition:
                l1 = condition["reg_spikes"]
                row["reg_spikes"] = l1
                if row.get("source") in {"npz", "journal"}:
                    for key, expected in (("reg_spikes_coefficient", l1),
                                          ("reg_neurons_coefficient", condition["reg_neurons"])):
                        if row.get(key) != expected:
                            issues.append(f"{trial} rep {rep} epoch {epoch}: {key} mismatch")
            if failures:
                row["repetition_failed"] = rep in failed_reps
            valid.append(row)
        all_rows.extend(valid)
        measured = [r["timing_epoch_seconds"] for r in valid if r.get("timing_source") == "measured_epoch" and r.get("timing_epoch_seconds") is not None]
        duration = median(measured[-5:]) if measured else (median(et[-5:]) if et else None)
        measured_batches = [r["timing_batch_median_seconds"] for r in valid if r.get("timing_batch_median_seconds") is not None]
        latest = valid[-1] if valid else {}
        conditions.append({**condition, "status": "FAILED" if failures else state["status"], "gpu": state.get("device"),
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
        record = {k: final.get(k) for k in ("trial_id", "repetition", "seed", "gpu", "learning_rate", "reg_neurons", "reg_spikes")}
        record.update(epochs_observed=len(curve), full_budget=complete,
                      exact_full_budget=complete and all(r["source"] in {"journal", "npz"} and not r.get("exact_conflict") and r.get("acc_validation") is not None and r.get("metric_sources", {}).get("acc_validation", r["source"]) in {"journal", "npz"} for r in curve),
                      best_epoch=best["epoch"], best_validation=best["acc_validation"],
                      latest_validation=final.get("acc_validation"))
        if any(r.get("repetition_failed") for r in curve):
            record["repetition_failed"] = True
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
        if row["exact_full_budget"] and not row.get("repetition_failed"):
            groups.setdefault((row["learning_rate"], row.get("reg_spikes"), row["reg_neurons"]), {})[row["seed"]] = row
    contrasts = []
    for (lr, l1, l2), treated in sorted(groups.items(), key=lambda item: (item[0][0], -1 if item[0][1] is None else item[0][1], item[0][2])):
        if l2 == 0:
            continue
        baseline = groups.get((lr, l1, 0), {})
        shared = sorted(set(treated) & set(baseline))
        if not shared:
            continue
        deltas = [treated[s]["best_validation"] - baseline[s]["best_validation"] for s in shared]
        contrasts.append({"learning_rate": lr, "reg_spikes": l1, "reg_neurons": l2, "baseline_reg_neurons": 0,
                          "shared_seeds": shared, "paired_count": len(shared),
                          "mean_best_validation_delta": mean(deltas), "seed_deltas": deltas,
                          "different_gpu_seeds": [s for s in shared if treated[s]["gpu"] != baseline[s]["gpu"]]})
    return contrasts


PARAM_FIELDS = {
    "letters", "epochs", "nb_hidden", "batch_size", "quantize_weights", "reg_spikes",
    "reg_neurons", "evaluation_metric", "random_tie_breaking", "early_stop_epochs",
    "validation", "eprop", "eprop_mode", "linear_decay", "lower_bound", "cuda",
    "train_eval_interval", "learning_rate", "seed", "split_seed", "repetitions",
    "encoding_type", "delayed_output", "data_steps", "time_step", "dtype", "device",
    "repository_commit", "repository_dirty", "gpu_model", "split_fingerprint",
    "dataset_identifier", "preprocessing_identifier", "data_manifest_file",
    "preprocessing", "split_source_rows", "encoding_import", "event_counts", "record_provenance",
    "rng_run_seed", "rng_master_seed", "rng_policy", "rng_manifest_file",
    "evaluation_noise", "evaluation_seed", "eprop_delayed_output", "delayed_output", "eligibility_variant", "run_id", "timestamp", "repetition_seeds", "weight_telemetry", "validation_samples", "gradient_sample_interval",
}


def read_parameters(folder):
    path = folder / "experiment_parameters.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    result = {k: clean(v) for k, v in raw.items() if k in PARAM_FIELDS}
    quantization = raw.get("weight_quantization")
    result["weight_quantization"] = {k:v for k,v in quantization.items() if k in {"scheme","bits","nominal_levels","range","nominal_step","rounding","includes_zero"}} if isinstance(quantization,dict) else None
    return result


def non_grid_log_folder(run, folder):
    """Mirror original results/<run> or results/<group>/<trial> under logs.

    Scope IDs are unchanged. For nonstandard layouts retain the historical
    lookup rather than search unrelated log directories by trial name.
    """
    for results_root in (folder.parent, folder.parent.parent):
        if results_root.name == "results":
            return results_root.parent / "logs" / folder.relative_to(results_root)
    log_root = run.parents[1] / "logs" / run.name
    return log_root if folder == run else log_root / folder.name


def discover_non_grid(run):
    """Discover ordinary and grouped HPO results without reading NNI test outcomes."""
    folders = [run] if (run / "experiment_parameters.json").is_file() or any(run.glob("braille_reading_rsnn_*_rep_*.npz")) else sorted(p for p in run.iterdir() if p.is_dir() and ((p / "experiment_parameters.json").is_file() or any(p.glob("braille_reading_rsnn_*_rep_*.npz"))))
    conditions, rows, issues = [], [], []
    for folder in folders:
        trial = folder.name
        try:
            params = read_parameters(folder)
            summary_path = folder / "hpo_summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            npzs = sorted(folder.glob("braille_reading_rsnn_*_rep_*.npz"))
            journals = sorted(folder.glob("epoch_metrics_rep_*.jsonl"))
            import numpy as np
            rep_numbers = []
            for p in npzs:
                try:
                    with np.load(p, allow_pickle=False) as d:
                        rep_numbers.append(int(d["repetition"]))
                        if "nb_epochs" in d and "epochs" not in params:
                            params["epochs"] = int(d["nb_epochs"])
                except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                    issues.append(f"{trial}/{p.name}: {exc}")
            for p in journals:
                match = re.fullmatch(r"epoch_metrics_rep_(\d+)\.jsonl", p.name)
                if match:
                    rep_numbers.append(int(match[1]))
            seeds = summary.get("seeds", params.get("repetition_seeds"))
            if not isinstance(seeds, list):
                n = max([int(params.get("repetitions") or 0), *rep_numbers, 0])
                # Ordinary runs may seed once for all repetitions. Do not invent independent seeds.
                seeds = [None] * n
            log_folder = non_grid_log_folder(run, folder)
            try:
                records, _, _ = read_log(log_folder / f"training_log_{trial}.txt", seeds)
            except (OSError,ValueError) as exc:
                issues.append(f"{trial}: log read error: {exc}")
                records = {}
            for files, reader in ((journals, read_journal), (npzs, read_npz)):
                for p in files:
                    try:
                        for key, record in reader(p, seeds).items():
                            records[key] = merge_epoch(records.get(key, {}), record, issues, f"{trial}/{key[0]}/{key[1]}")
                    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
                        issues.append(f"{trial}/{p.name}: {exc}")
            failures = sorted(folder.glob("failed_rep_*.json"))
            failed_reps = set()
            for failure in failures:
                status = json.loads(failure.read_text())
                failed_reps.add(int(status["repetition"]) + 1)
                issues.append(f"{trial}/{failure.name}: {status.get('stage')}: {status.get('error')}")
            budget = params.get("epochs")
            for row in records.values():
                row["repetition_failed"] = row.get("repetition") in failed_reps
                row.update(trial_id=trial, gpu=None, learning_rate=params.get("learning_rate"), reg_neurons=params.get("reg_neurons"))
            rows.extend(records.values())
            conditions.append({"trial_id":trial, "status":"FAILED" if failures else ("FINAL_SUMMARY_PRESENT" if summary else "UNKNOWN"), "planned_epochs":budget*len(seeds) if budget is not None and seeds else None,
                               "completed_epochs":len(records), "seeds":seeds, "parameters":params,
                               "split_seed":summary.get("split_seed",params.get("split_seed"))})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(f"{trial}: {exc}")
    if not conditions:
        issues.append("No supported result folders found.")
    return conditions, rows, issues


REPETITION_TIMING_FIELDS = {"repetition", "seed", "started_at", "finished_at", "duration_seconds",
                            "setup_seconds", "training_call_seconds", "selected_model_evaluation_seconds",
                            "finalization_seconds", "timing_source"}


def read_repetition_timing(folder, repetition, issues):
    path = folder / f"repetition_timing_{repetition:03d}.json"
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text())
        if record.get("repetition") != repetition:
            raise ValueError("Repetition identity mismatch")
        for key in REPETITION_TIMING_FIELDS - {"repetition","seed","started_at","finished_at","timing_source"}:
            value = record.get(key)
            if value is not None and (not isinstance(value,(int,float)) or not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid {key}")
        return {k:v for k,v in record.items() if k in REPETITION_TIMING_FIELDS}
    except (OSError,ValueError,TypeError) as exc:
        issues.append(f"{folder.name}/{path.name}: {exc}")
        return None


def export_research(run, output):
    """Versioned validation-only archive; never copy raw artifacts or write in source."""
    run, output = run.resolve(), output.resolve()
    if output == run or run in output.parents:
        raise ValueError("Export must be outside source experiment directory.")
    if output.exists():
        raise FileExistsError(output)
    if (run / "experiment_plan.json").exists():
        plan, conditions, rows, issues = collect(run)
        safe_plan = {
            "fixed_parameters": {k:v for k,v in plan["fixed_parameters"].items() if k in PARAM_FIELDS},
            "seeds": plan["seeds"], "split_seed": plan.get("split_seed"),
            "planned_epochs":plan.get("planned_epochs"), "planned_repetitions":plan.get("planned_repetitions"),
            "metrics_schema_version":plan.get("metrics_schema_version"),
            "loss_objective_version":plan.get("loss_objective_version"),
            "scheduler":{k:v for k,v in plan.get("scheduler",{}).items() if k in {"device_slots","threads_per_job","max_concurrent_conditions"}},
        }
        for condition in conditions:
            try:
                observed_params = read_parameters(run/condition["trial_id"])
            except (OSError, ValueError, TypeError) as exc:
                issues.append(f"{condition['trial_id']}: unreadable parameters: {exc}")
                observed_params = {}
            condition["parameters"] = {**safe_plan["fixed_parameters"], **observed_params,
                                       "learning_rate":condition["learning_rate"], "reg_neurons":condition["reg_neurons"]}
            if "reg_spikes" in condition:
                if observed_params.get("reg_spikes") != condition["reg_spikes"] and condition["status"] == "SUCCEEDED":
                    issues.append(f"{condition['trial_id']}: executed L1 does not match plan")
                condition["parameters"]["reg_spikes"] = condition["reg_spikes"]
            condition["seeds"] = plan["seeds"]
            condition["split_seed"] = plan.get("split_seed")
        timing_path = run / "scheduler_timing.json"
        scheduler = json.loads(timing_path.read_text()) if timing_path.exists() else {}
        safe_plan["scheduler_timing"] = {k:v for k,v in scheduler.items() if k in {"status","started_at","finished_at","wall_seconds"}}
        safe_plan["scheduler_timing"]["timing_source"] = "measured_grid" if scheduler.get("wall_seconds") is not None else "unavailable"
        kind = "controlled"
    else:
        conditions, rows, issues = discover_non_grid(run)
        safe_plan = {}
        kind = "ordinary_or_grouped_hpo"
    safe_condition_fields = {"trial_id","learning_rate","reg_spikes","reg_neurons","status","gpu",
        "completed_epochs","planned_epochs","seed","latest_validation","latest_loss",
        "latest_margin","latest_tie","seconds_per_batch","seconds_per_epoch",
        "epoch_timing_source","batch_timing_source","remaining_hours_at_current_rate",
        "started_at","finished_at","duration_seconds","parameters","seeds","split_seed"}
    conditions = [{k:v for k,v in c.items() if k in safe_condition_fields} for c in conditions]
    by_trial = {c["trial_id"]:c for c in conditions}
    for row in rows:
        identity = [run.name,row["trial_id"],row["repetition"]]
        row["repetition_id"] = json.dumps(identity,separators=(",",":"))
        row["experiment_id"] = run.name
        row["epoch_id"] = json.dumps([*identity,row["epoch"]],separators=(",",":"))
        row.setdefault("timing_source","unavailable")
        if row.get("timing_epoch_seconds") is None:
            row["timing_source"] = "unavailable"
        row.setdefault("metric_sources",{})
        row["timing_sources"] = {key: ("unavailable" if row.get(key) is None else
            ("log_interval" if row["metric_sources"].get(key) == "log_rounded" else "measured_epoch"))
            for key in sorted(TIMING_FIELDS)}
    rows.sort(key=lambda r:(r["trial_id"],r["repetition"],r["epoch"]))
    groups = {}
    for row in rows:
        groups.setdefault(row["repetition_id"],[]).append(row)
    repetitions = []
    for rid, curve in groups.items():
        first = curve[0]
        condition = by_trial[first["trial_id"]]
        budget = condition.get("parameters",{}).get("epochs")
        full = isinstance(budget,int) and [r["epoch"] for r in curve] == list(range(1,budget+1))
        exact = full and all(r.get("source") in {"journal","npz"} and not r.get("exact_conflict") and r.get("acc_validation") is not None and r.get("metric_sources",{}).get("acc_validation",r.get("source")) in {"journal","npz"} for r in curve)
        folder = run / first["trial_id"] if kind == "controlled" or first["trial_id"] != run.name else run
        timing = read_repetition_timing(folder, first["repetition"], issues)
        measured = [r["timing_epoch_seconds"] for r in curve if r.get("timing_source") == "measured_epoch"]
        repetitions.append({"repetition_id":rid,"trial_id":first["trial_id"],"repetition":first["repetition"],
                            "seed":first.get("seed"),"planned_epochs":budget,"observed_epochs":len(curve),
                            "full_budget":full,"exact_full_budget":exact,"condition_status":condition["status"],
                            "repetition_status":"FAILED" if any(r.get("repetition_failed") for r in curve) else ("FINALIZED" if timing else ("ARTIFACT_PRESENT" if any(r["source"]=="npz" for r in curve) else "UNKNOWN")),
                            "timing":timing, "completed_epochs":len(curve),
                            "measured_epoch_count":len(measured),
                            "measured_epoch_core_seconds":sum(measured) if len(measured)==len(curve) and measured else None,
                            "provenance":{k:next((r[k] for r in curve if r.get(k) is not None), None) for k in sorted(PROVENANCE_FIELDS)},
                            "missing_metrics": sorted(k for k in METRICS if not any(r.get(k) is not None for r in curve))})
    for condition in conditions:
        condition["worker_timing_source"] = "measured_worker" if condition.get("duration_seconds") is not None else "unavailable"
        condition["completed_repetitions"] = sum(r["trial_id"] == condition["trial_id"] and r["full_budget"] for r in repetitions)
        condition["completed_seeds"] = [r["seed"] for r in repetitions if r["trial_id"] == condition["trial_id"] and r["full_budget"] and r["seed"] is not None]
    manifest = {"export_schema_version":1,"experiment_id":run.name,"kind":kind,
                "exported_at":datetime.now(timezone.utc).isoformat(),"observed_epochs":len(rows),
                "observed_repetitions":len(repetitions),"condition_count":len(conditions),
                "identity_scope":"source experiment directory name + trial + repetition + epoch; preserve original run name",
                "notes":["Unknown historical provenance is null or absent; no test metrics or raw data.",
                         "Log values are rounded; exact conflicts invalidate exact-full-budget eligibility.",
                         "Condition status may be unknown for non-controlled runs."]}
    def encode(v):
        return json.dumps(clean(v),allow_nan=False,indent=2,sort_keys=True)+"\n"
    payloads = {"experiment_plan.json":encode(safe_plan), "conditions.json":encode(conditions),
                "repetitions.json":encode(repetitions), "issues.json":encode(issues),
                "epochs.jsonl":"".join(json.dumps(clean(r),allow_nan=False,sort_keys=True)+"\n" for r in rows)}
    manifest["sha256"] = {k:hashlib.sha256(v.encode()).hexdigest() for k,v in payloads.items()}
    with zipfile.ZipFile(output,"x",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json",encode(manifest))
        for name, value in payloads.items():
            z.writestr(name,value)
    return manifest


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:json.dumps(v,allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)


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
    parser.add_argument("--research-zip",type=Path,help="Write versioned validation-only ZIP outside the source directory; exit.")
    args = parser.parse_args(argv)
    if args.window_minutes <= 0 or not math.isfinite(args.window_minutes):
        parser.error("Window must be finite and positive.")
    if args.plots and not args.output:
        parser.error("--plots requires --output")
    run = args.run.resolve()
    if args.research_zip:
        print(json.dumps(export_research(run,args.research_zip),indent=2))
        return
    plan, conditions, rows, issues = collect(run)
    print(f"{'Trial':<12} {'GPU':<4} {'Status':<10} {'Epochs':<9} {'s/batch':>8} {'s/epoch':>8} {'Val %':>8} {'ETA min':>8}")
    def fmt(x):
        return "-" if x is None else f"{x:.2f}"
    for c in conditions:
        v = c["latest_validation"]
        eta_hours = c["remaining_hours_at_current_rate"]
        print(f"{c['trial_id']:<12} {str(c['gpu'] or '-'):<4} {c['status']:<10} "
              f"{c['completed_epochs']}/{c['planned_epochs']:<6} {fmt(c['seconds_per_batch']):>8} "
              f"{fmt(c['seconds_per_epoch']):>8} {fmt(100*v if v is not None else None):>8} "
              f"{fmt(60 * eta_hours if eta_hours is not None else None):>8}")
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
