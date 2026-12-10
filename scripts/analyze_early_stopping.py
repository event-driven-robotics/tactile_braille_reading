"""Offline research CLI. Inputs are read-only; outputs contain no test metrics."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.early_stopping import Observation, Policy, replay
from scripts.analyze_training_hpo import read_snapshot, command_settings, evaluation_metric


@dataclass(frozen=True)
class Trajectory:
    trial: str
    seed: int
    classes: int
    metric: str
    score_type: str
    observations: tuple[Observation, ...]
    learning_rate: float
    l2: float | None = None
    schema: int | None = None
    training_aggregation: str = "historical_unspecified"
    objective_version: str = "historical_unspecified"
    gpu: str | None = None
    class_labels: tuple[str, ...] = ()
    class_counts: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.classes < 2 or not self.observations or self.metric not in {
            "legacy_accuracy", "expected_accuracy"
        }:
            raise ValueError("Invalid trajectory metadata")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Invalid learning rate")
        if self.class_labels and len(set(self.class_labels)) != self.classes:
            raise ValueError("Invalid class labels")
        if self.class_counts is not None and (len(self.class_counts) != self.classes or
                                               any(n < 0 for n in self.class_counts)):
            raise ValueError("Invalid class counts")
        for i, r in enumerate(self.observations, 1):
            if r.epoch != i or (r.per_class is not None and len(r.per_class) != self.classes):
                raise ValueError("Invalid epoch or per-class shape")


def objective(rows):
    return mean(max(o.accuracy for o in r.observations) for r in rows)


def verify_group(rows, seeds, epochs, saved):
    if sorted(r.seed for r in rows) != sorted(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Incomplete or duplicate seeds")
    if any(len(r.observations) != epochs for r in rows):
        raise ValueError("Not a complete full-budget condition")
    if not math.isclose(objective(rows), float(saved), abs_tol=1e-10, rel_tol=0):
        raise ValueError("Objective mismatch")


FIELDS = {
    "nll": "loss_validation_classification",
    "margin": "validation_margin_mean",
    "tie": "validation_tie_fraction",
    "entropy": "validation_predictive_entropy_normalized",
    "hidden": "validation_hidden_spikes_mean",
    "silence": "validation_output_silent_fraction",
    "macro": "validation_accuracy_expected_macro",
    "per_class": "validation_accuracy_expected_per_class",
    "seconds": "timing_epoch_seconds",
}


def observations(accuracy, train, diagnostics, epochs, *, score_type, aggregation):
    if len(accuracy) != epochs or (train is not None and len(train) != epochs):
        raise ValueError("Incomplete accuracy history")
    for field in FIELDS.values():
        if field in diagnostics and len(diagnostics[field]) != epochs:
            raise ValueError(f"Incomplete diagnostic history: {field}")

    def value(key, i):
        if key not in diagnostics:
            return None
        x = diagnostics[key][i]
        if x is None:
            return None
        if key == "validation_accuracy_expected_per_class":
            return tuple(None if v is None or np.isnan(v) else float(v) for v in x)
        return float(x)

    result = []
    for i in range(epochs):
        values = {name: value(key, i) for name, key in FIELDS.items()}
        if score_type == "summed_membrane_softmax":
            values["silence"] = None
        # Legacy comparator requires a fixed-weight or historical train metric,
        # not schema-v4 online accuracy. Missing data are never imputed.
        tr = None if train is None or aggregation == "online_sample_mean_expected_accuracy" else float(train[i])
        result.append(Observation(i+1, float(accuracy[i]), train_accuracy=tr, **values))
    return tuple(result)


def load_historical(path):
    profile, jobs, trials, curves, issues = read_snapshot(path)
    _, seeds, letters, epochs = command_settings(profile)
    mode = evaluation_metric(profile)
    successful = {j["trialJobId"] for j in jobs if j["status"] == "SUCCEEDED"}
    by_trial = defaultdict(list)
    for r in curves:
        by_trial[r["trial_id"]].append(r)
    accepted, exclusions = [], [str(x) for x in issues]
    seen = set()
    for trial in trials:
        tid = trial["trial_id"]
        if tid in seen:
            raise ValueError(f"Duplicate trial summary: {tid}")
        seen.add(tid)
        try:
            if tid not in successful or trial["seeds"] != seeds:
                raise ValueError("Trial status or seeds mismatch")
            records = sorted(by_trial[tid], key=lambda x: x["repetition"])
            if [r["repetition"] for r in records] != list(range(1, len(seeds)+1)):
                raise ValueError("Invalid repetition coverage")
            group = []
            for r, seed in zip(records, seeds):
                if not math.isclose(r["learning_rate"], trial["learning_rate"], rel_tol=1e-12):
                    raise ValueError("Learning-rate mismatch")
                if r.get("evaluation_metric", mode) != mode:
                    raise ValueError("Metric mismatch")
                if len(r["training_loss"]) != epochs or not all(math.isfinite(x) for x in r["training_loss"]):
                    raise ValueError("Invalid historical loss")
                aggregation = r.get("training_accuracy_aggregation", "historical_unspecified")
                # Historical snapshot has no score-type provenance. Do not infer silence.
                group.append(Trajectory(tid, seed, len(letters), mode, "unknown",
                    observations(r["validation_accuracy"], r["training_accuracy"],
                                 r.get("diagnostics", {}), epochs, score_type="unknown",
                                 aggregation=aggregation), float(r["learning_rate"]),
                    training_aggregation=aggregation,
                    objective_version=r.get("loss_objective_version", "historical_unspecified"),
                    class_labels=tuple(letters)))
            verify_group(group, seeds, epochs, trial["objective"]["default"])
            accepted.extend(group)
        except (ValueError, KeyError, TypeError) as exc:
            exclusions.append(f"{tid}: {exc}")
    exclusions.extend(f"{tid}: missing completed summary" for tid in sorted(successful-seen))
    return accepted, exclusions


def load_controlled(path):
    """Read copied controlled-run plan, condition status, summaries and NPZs."""
    plan = json.loads((path/"experiment_plan.json").read_text())
    status_rows = json.loads((path/"condition_results.json").read_text())
    status = {r["trial_id"]: r for r in status_rows}
    fixed = plan["fixed_parameters"]
    seeds, letters, epochs = plan["seeds"], fixed["letters"], fixed["epochs"]
    mode = fixed["evaluation_metric"]
    if not fixed.get("validation") or fixed.get("early_stop_epochs", 0):
        raise ValueError("Expected validation-enabled full-budget plan")
    accepted, exclusions = [], []
    for condition in plan["conditions"]:
        tid = condition["trial_id"]
        try:
            if Path(tid).name != tid or tid in {".", ".."}:
                raise ValueError("Invalid condition ID")
            state = status.get(tid, {})
            if state.get("status") != "SUCCEEDED":
                raise ValueError("Condition not complete")
            folder = path/tid
            summary = json.loads((folder/"hpo_summary.json").read_text())
            if (summary["seeds"] != seeds or summary["split_seed"] != plan["split_seed"] or
                    summary["evaluation_metric"] != mode):
                raise ValueError("Summary provenance mismatch")
            group = []
            repetitions = []
            for file in sorted(folder.glob("braille_reading_rsnn_*_rep_*.npz")):
                with np.load(file, allow_pickle=False) as d:
                    rep = int(d["repetition"])
                    if not 1 <= rep <= len(seeds):
                        raise ValueError("Invalid repetition")
                    repetitions.append(rep)
                    if str(d["evaluation_metric"]) != mode:
                        raise ValueError("Evaluation metric mismatch")
                    schema = int(d["metrics_schema_version"])
                    if schema not in (3, 4):
                        raise ValueError("Unsupported metric schema")
                    score = str(d["score_type"])
                    if score not in {"output_spike_count", "summed_membrane_softmax"}:
                        raise ValueError("Unknown score type")
                    if tuple(d["class_labels"].tolist()) != tuple(letters):
                        raise ValueError("Class order mismatch")
                    lr = float(d["learning_rate"])
                    l2 = float(d["reg_neurons_coefficient"])
                    if not math.isclose(lr, condition["learning_rate"], rel_tol=1e-12) or not math.isclose(l2, condition["reg_neurons"], abs_tol=1e-12):
                        raise ValueError("Condition parameter mismatch")
                    aggregation = str(d["training_accuracy_aggregation"])
                    version = str(d["loss_objective_version"])
                    if schema != int(plan["metrics_schema_version"]) or version != plan["loss_objective_version"]:
                        raise ValueError("Schema or loss-objective mismatch")
                    diag = {key: d[key].tolist() for key in FIELDS.values() if key in d}
                    counts = None
                    if "validation_class_sample_count" in d:
                        a = d["validation_class_sample_count"]
                        if a.shape != (epochs, len(letters)) or not np.all(a == a[0]):
                            raise ValueError("Inconsistent class counts")
                        counts = tuple(int(v) for v in a[0])
                    group.append(Trajectory(tid, seeds[rep-1], len(letters), mode, score,
                        observations(d["acc_validation"].tolist(), d["acc_train"].tolist(), diag,
                                     epochs, score_type=score, aggregation=aggregation),
                        lr, l2, schema, aggregation, version, state.get("device"), tuple(letters), counts))
            if sorted(repetitions) != list(range(1, len(seeds)+1)):
                raise ValueError("Missing or duplicate repetitions")
            verify_group(group, seeds, epochs, summary["objective"]["default"])
            accepted.extend(group)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            exclusions.append(f"{tid}: {exc}")
    return accepted, exclusions


def selected(history):
    # Latest exact tied best; matches checkpoint selection, not patience.
    return max(history, key=lambda x: (x.accuracy, x.epoch))


def compare(run, policy):
    h = run.observations
    t, reason = replay(h, policy, run.classes, score_type=run.score_type, metric=run.metric)
    full, prefix = selected(h), selected(h[:t])
    regret = full.accuracy-prefix.accuracy
    per_class = None
    if full.per_class is not None and prefix.per_class is not None:
        per_class = [None if a is None or b is None else a-b
                     for a,b in zip(full.per_class, prefix.per_class)]
    timing = all(o.seconds is not None for o in h)
    return dict(trial=run.trial, seed=run.seed, learning_rate=run.learning_rate, l2=run.l2,
        schema=run.schema, metric=run.metric, objective_version=run.objective_version,
        training_aggregation=run.training_aggregation, score_type=run.score_type,
        gpu=run.gpu, class_labels=run.class_labels, class_counts=run.class_counts,
        budget=len(h), stop_epoch=t, reason=reason, full_best=full.accuracy,
        retained_best=prefix.accuracy, full_selected_epoch=full.epoch,
        retained_selected_epoch=prefix.epoch, regret=regret, per_class_regret=per_class,
        macro_regret=None if full.macro is None or prefix.macro is None else full.macro-prefix.macro,
        oracle_epochs_saved=len(h)-next(o.epoch for o in h if o.accuracy == full.accuracy),
        full_seconds=sum(o.seconds for o in h) if timing else None,
        saved_seconds=sum(o.seconds for o in h[t:]) if timing else None)


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.] * len(values)
    i = 0
    while i < len(order):
        j = i+1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in order[i:j]:
            result[k] = (i+j-1)/2+1
        i = j
    return result


def spearman(a,b):
    if len(a) < 2 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(np.corrcoef(ranks(a), ranks(b))[0,1])


def top_weights(values, k):
    cutoff = sorted(values, reverse=True)[k-1]
    weight = (k-sum(v>cutoff for v in values))/sum(v==cutoff for v in values)
    return [1. if v>cutoff else weight if v==cutoff else 0. for v in values]


def summarize(rows):
    if not rows:
        raise ValueError("No eligible trajectories")
    stopped = [r for r in rows if r["stop_epoch"] < r["budget"]]
    groups = defaultdict(list)
    for r in rows:
        groups[r["trial"]].append(r)
    full = [mean(r["full_best"] for r in g) for g in groups.values()]
    retained = [mean(r["retained_best"] for r in g) for g in groups.values()]
    # All conditions must retain all their prescribed repetitions (checked by loaders).
    k = min(10,len(full))
    timed = [r for r in rows if r["full_seconds"] is not None]
    return dict(repetitions=len(rows), conditions=len(groups), stopped=len(stopped),
        saved_fraction=1-sum(r["stop_epoch"] for r in rows)/sum(r["budget"] for r in rows),
        oracle_saved_fraction=sum(r["oracle_epochs_saved"] for r in rows)/sum(r["budget"] for r in rows),
        mean_regret=mean(r["regret"] for r in rows),
        max_regret=max(r["regret"] for r in rows),
        p95_regret=float(np.quantile([r["regret"] for r in rows], .95)),
        false_stop_rates=[{"threshold": d,
            "all": sum(r["regret"]>d+1e-12 for r in stopped)/len(rows),
            "conditional": sum(r["regret"]>d+1e-12 for r in stopped)/len(stopped) if stopped else None}
            for d in (0.,.01,.02,.05)],
        spearman=spearman(full,retained), top_k=k,
        top_k_overlap=sum(min(a,b) for a,b in zip(top_weights(full,k),top_weights(retained,k))),
        selected_condition_regret_worst=max(full)-min(v for v,w in zip(full,retained) if w==max(retained)),
        timing_coverage=len(timed), saved_worker_seconds=sum(r["saved_seconds"] for r in timed) if timed else None)


def candidates(metric):
    yield Policy("full")
    for t in (20,24,25):
        yield Policy("fixed",warmup=t)
    if metric == "legacy_accuracy":
        yield Policy("legacy",warmup=10)
    for warmup, patience in ((10,10),(15,10),(20,8),(25,5)):
        yield Policy("patience",warmup=warmup,patience=patience)
        if metric == "expected_accuracy":
            yield Policy("dual",warmup=warmup,patience=patience)
            yield Policy("margin",warmup=warmup,patience=patience)
    if metric == "expected_accuracy":
        yield Policy("uniform")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--historical",type=Path)
    source.add_argument("--controlled",type=Path)
    parser.add_argument("--output",type=Path,required=True,help="New directory, outside source")
    args = parser.parse_args(argv)
    path = (args.historical or args.controlled).resolve()
    output = args.output.resolve()
    if output == path or path in output.parents:
        parser.error("Output must be outside input directory")
    runs, issues = (load_historical(path) if args.historical else load_controlled(path))
    if not runs:
        parser.error(f"No valid complete conditions: {issues[:5]}")
    if len({(r.metric,r.classes,r.score_type,r.schema,r.objective_version,r.training_aggregation)
            for r in runs}) != 1:
        parser.error("Mixed metric cohorts; analyze separately")
    reports = []
    for p in candidates(runs[0].metric):
        rows = [compare(r,p) for r in runs]
        reports.append({"policy": asdict(p),"summary":summarize(rows),"repetitions":rows})
    output.mkdir(parents=True,exist_ok=False)
    (output/"replay.json").write_text(json.dumps({"input":str(path),"exclusions":issues,
        "exploratory":True,"policies":reports},indent=2,allow_nan=False)+"\n")
    for report in reports:
        p,s = report["policy"],report["summary"]
        print(f"{p['kind']:10} warmup={p['warmup']:2} patience={p['patience']:2} "
              f"saved={100*s['saved_fraction']:5.1f}% regret={100*s['mean_regret']:5.2f} pp")
    print(f"Output: {output}; exclusions: {len(issues)}")


if __name__ == "__main__":
    main()
