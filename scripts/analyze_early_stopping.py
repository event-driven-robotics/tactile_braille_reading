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
    seed: int | None
    classes: int
    metric: str
    score_type: str
    observations: tuple[Observation, ...]
    learning_rate: float | None
    l2: float | None = None
    schema: int | None = None
    training_aggregation: str = "historical_unspecified"
    objective_version: str = "historical_unspecified"
    gpu: str | None = None
    class_labels: tuple[str, ...] = ()
    class_counts: tuple[int, ...] | None = None
    repetition_id: str | None = None
    epoch_records: tuple[dict, ...] = ()
    provenance: dict | None = None

    def __post_init__(self):
        if self.classes < 2 or not self.observations or self.metric not in {
            "legacy_accuracy", "expected_accuracy"
        }:
            raise ValueError("Invalid trajectory metadata")
        if self.learning_rate is not None and (not math.isfinite(self.learning_rate) or self.learning_rate <= 0):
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
        tr = None if train is None or train[i] is None or aggregation == "online_sample_mean_expected_accuracy" else float(train[i])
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


def load_research(paths):
    from scripts.research_export_reader import read_research, exact_value
    snapshot = read_research(paths)
    runs, issues = [], list(snapshot["issues"])
    for rid, curve in sorted(snapshot["groups"].items()):
        rep = snapshot["repetitions"][rid]
        if not rep["exact_full_budget"]:
            continue
        condition = snapshot["conditions"][rep["trial_id"]]
        params = condition["parameters"]
        prov = rep["provenance"]
        def meta(key, fallback=None):
            value = prov.get(key)
            if value is None:
                value = next((r[key] for r in curve if r.get(key) is not None), None)
            return params.get(key, fallback) if value is None else value
        try:
            if params.get("early_stop_epochs") or params.get("validation") is False:
                raise ValueError("Not a validation-only full-budget reference")
            labels = meta("class_labels", params.get("letters"))
            mode = meta("evaluation_metric")
            if not labels or mode not in {"legacy_accuracy","expected_accuracy"}:
                raise ValueError("Unknown class order or selection metric; do not infer")
            if params.get("letters") is not None and labels != params["letters"]:
                raise ValueError("Class order differs from condition")
            if params.get("evaluation_metric") is not None and mode != params["evaluation_metric"]:
                raise ValueError("Selection metric differs from condition")
            score = meta("score_type","unknown")
            if score not in {"output_spike_count","summed_membrane_softmax","unknown"}:
                raise ValueError("Unknown score type")
            if mode=="expected_accuracy" and score=="unknown":
                raise ValueError("Expected mode requires explicit score type")
            schema = meta("metrics_schema_version",snapshot["plan"].get("metrics_schema_version"))
            if schema not in (None,3,4):
                raise ValueError("Unsupported metric schema")
            version = meta("loss_objective_version",snapshot["plan"].get("loss_objective_version"))
            aggregation = meta("training_accuracy_aggregation","historical_unspecified")
            budget = rep["planned_epochs"]
            if params.get("epochs") is not None and budget!=params["epochs"]:
                raise ValueError("Budget differs from condition")
            seeds=condition["seeds"]
            if seeds is not None:
                i=rep["repetition"]-1
                if i>=len(seeds) or (seeds[i] is not None and seeds[i]!=rep["seed"]):
                    raise ValueError("Repetition/seed differs from plan")
            for key, observed in (("learning_rate",meta("learning_rate")),("reg_neurons",meta("reg_neurons_coefficient",params.get("reg_neurons")))):
                if params.get(key) is not None and observed is not None and not math.isclose(float(params[key]),float(observed),rel_tol=1e-12,abs_tol=1e-12):
                    raise ValueError(f"{key} differs from condition")
            accuracy=[exact_value(r,"acc_validation") for r in curve]
            if mode=="expected_accuracy" and any(
                exact_value(r,"validation_accuracy_expected") is not None and
                not math.isclose(float(a),float(exact_value(r,"validation_accuracy_expected")),abs_tol=1e-12,rel_tol=0)
                for a,r in zip(accuracy,curve)):
                raise ValueError("Expected validation metrics disagree")
            diag={key:[exact_value(r,key) for r in curve] for key in FIELDS.values()}
            counts=[exact_value(r,"validation_class_sample_count") for r in curve]
            known=[v for v in counts if v is not None]
            if known and (any(v!=known[0] for v in known) or len(known[0])!=len(labels)
                          or any(type(n) is not int or n<0 for n in known[0]) or sum(known[0])==0):
                raise ValueError("Invalid/inconsistent validation class counts")
            train=[exact_value(r,"acc_train") for r in curve]
            lr=meta("learning_rate")
            l2=meta("reg_neurons_coefficient",params.get("reg_neurons"))
            runs.append(Trajectory(rep["trial_id"],rep["seed"],len(labels),mode,score,
                observations(accuracy,train,diag,budget,score_type=score,aggregation=aggregation),
                None if lr is None else float(lr),None if l2 is None else float(l2),
                schema,aggregation,version or "historical_unspecified",condition["gpu"],tuple(labels),
                tuple(known[0]) if known else None,rid,tuple(curve),
                {"experiment_id":snapshot["experiment_id"],"repetition":rep["repetition"],
                 "condition_statuses":condition["statuses"],"planned_seeds":seeds,
                 "repetition_statuses":rep["statuses"],"repetition_timing":rep["timing"],
                 "condition_worker_timings":condition["worker_timings"],"parameters":params,
                 "recorded":prov,"split_seed":condition["split_seed"]}))
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            issues.append(f"{rid}: {exc}")
    return runs,issues,snapshot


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
    def opportunity(field, minimize):
        values=[getattr(o,field) for o in h]
        if any(v is None for v in values):
            return None
        return min(values[:t])-min(values) if minimize else max(values)-max(values[:t])
    timing_by_source={}
    for source in ("measured_epoch","log_interval","unavailable"):
        records=[r for r in run.epoch_records if r.get("timing_source")==source]
        if run.epoch_records:
            tail=[r for r in records if r["epoch"]>t]
            timing_by_source[source]={"observed_epochs":len(records),"saved_epochs":len(tail),
                "observed_seconds":sum(r["timing_epoch_seconds"] for r in records) if source!="unavailable" else None,
                "saved_seconds":sum(r["timing_epoch_seconds"] for r in tail) if source!="unavailable" else None}
    return dict(repetition_id=run.repetition_id, provenance=run.provenance,
        nll_opportunity_missed=opportunity("nll",True),
        margin_opportunity_missed=opportunity("margin",False),
        nll_selected_difference=None if prefix.nll is None or full.nll is None else prefix.nll-full.nll,
        margin_selected_difference=None if prefix.margin is None or full.margin is None else full.margin-prefix.margin,
        timing_by_source=timing_by_source,
        trial=run.trial, seed=run.seed, learning_rate=run.learning_rate, l2=run.l2,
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


def summarize(rows, *, rank_conditions=True):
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
    def group_summary(group):
        return {"repetitions":len(group),"stopped":sum(r["stop_epoch"]<r["budget"] for r in group),
                "mean_regret":mean(r["regret"] for r in group),
                "max_regret":max(r["regret"] for r in group),
                "saved_fraction":1-sum(r["stop_epoch"] for r in group)/sum(r["budget"] for r in group)}
    def opportunity_summary(name):
        values=[r[name] for r in rows if r.get(name) is not None]
        return {"coverage":len(values),"mean":mean(values) if values else None,
                "max":max(values) if values else None}
    time_sources={}
    for source in ("measured_epoch","log_interval","unavailable"):
        parts=[r["timing_by_source"][source] for r in rows if source in r.get("timing_by_source",{})]
        if parts:
            time_sources[source]={k:sum(p[k] for p in parts) if parts[0][k] is not None else None
                                  for k in parts[0]}
    return dict(repetitions=len(rows), conditions=len(groups), stopped=len(stopped),
        ranking_scope="verified_complete_trials" if rank_conditions else "not_computed_research_snapshot",
        by_condition={k:group_summary(g) for k,g in groups.items()},
        nll_opportunity_missed=opportunity_summary("nll_opportunity_missed"),
        margin_opportunity_missed=opportunity_summary("margin_opportunity_missed"),
        timing_by_source=time_sources,
        saved_fraction=1-sum(r["stop_epoch"] for r in rows)/sum(r["budget"] for r in rows),
        oracle_saved_fraction=sum(r["oracle_epochs_saved"] for r in rows)/sum(r["budget"] for r in rows),
        mean_regret=mean(r["regret"] for r in rows),
        max_regret=max(r["regret"] for r in rows),
        p95_regret=float(np.quantile([r["regret"] for r in rows], .95)),
        false_stop_rates=[{"threshold": d,
            "all": sum(r["regret"]>d+1e-12 for r in stopped)/len(rows),
            "conditional": sum(r["regret"]>d+1e-12 for r in stopped)/len(stopped) if stopped else None}
            for d in (0.,.01,.02,.05)],
        spearman=spearman(full,retained) if rank_conditions else None, top_k=k if rank_conditions else None,
        top_k_overlap=sum(min(a,b) for a,b in zip(top_weights(full,k),top_weights(retained,k))) if rank_conditions else None,
        selected_condition_regret_worst=max(full)-min(v for v,w in zip(full,retained) if w==max(retained)) if rank_conditions else None,
        timing_coverage=len(timed), saved_worker_seconds=sum(r["saved_seconds"] for r in timed) if timed else None)


def candidates(metric):
    yield Policy("full")
    for t in (10,15,20,24,25):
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
    source.add_argument("--research",type=Path,nargs="+",help="Research v1 ZIPs of the same experiment scope")
    parser.add_argument("--output",type=Path,required=True,help="New directory, outside source")
    args = parser.parse_args(argv)
    paths = [p.resolve() for p in (args.research or [args.historical or args.controlled])]
    output = args.output.resolve()
    if any(output == p or p in output.parents for p in paths):
        parser.error("Output must be outside input directory")
    snapshot=None
    if args.research:
        runs,issues,snapshot=load_research(paths)
    else:
        runs,issues=(load_historical(paths[0]) if args.historical else load_controlled(paths[0]))
    if snapshot is not None:
        output.mkdir(parents=True,exist_ok=False)
        (output/"research_inputs.json").write_text(json.dumps(snapshot,indent=2,allow_nan=False)+"\n")
    if not runs:
        parser.error(f"No eligible full-budget histories: {issues[:5]}")
    if len({(r.metric,r.classes,r.class_labels,r.score_type,r.schema,r.objective_version,r.training_aggregation)
            for r in runs}) != 1:
        parser.error("Mixed metric cohorts; analyze separately")
    reports = []
    for p in candidates(runs[0].metric):
        rows = [compare(r,p) for r in runs]
        reports.append({"policy": asdict(p),"summary":summarize(rows,rank_conditions=snapshot is None),"repetitions":rows})
    if snapshot is None:
        output.mkdir(parents=True,exist_ok=False)
    (output/"replay.json").write_text(json.dumps({"input":[str(p) for p in paths],"exclusions":issues,
        "exploratory":True,"policies":reports},indent=2,allow_nan=False)+"\n")
    for report in reports:
        p,s = report["policy"],report["summary"]
        print(f"{p['kind']:10} warmup={p['warmup']:2} patience={p['patience']:2} "
              f"saved={100*s['saved_fraction']:5.1f}% regret={100*s['mean_regret']:5.2f} pp")
    print(f"Output: {output}; exclusions: {len(issues)}")


if __name__ == "__main__":
    main()
