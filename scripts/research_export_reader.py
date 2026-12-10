"""Consumer for RSNN research export schema v1; no training dependencies."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import zipfile

MEMBERS = {"experiment_plan.json", "conditions.json", "repetitions.json",
           "epochs.jsonl", "issues.json"}
EXACT = {"npz", "journal"}
PRIORITY = {"unavailable": 0, "log_rounded": 1, "journal": 2, "npz": 3}
CLASSIFICATION = {
    "accuracy_expected", "accuracy_expected_macro", "accuracy_expected_per_class",
    "accuracy_discrete", "class_sample_count", "margin_mean", "margin_median",
    "margin_mean_per_class", "margin_median_per_class", "margin_positive_fraction_per_class",
    "margin_p10", "margin_p25", "margin_positive_fraction", "margin_zero_fraction",
    "margin_negative_fraction", "score_correct_mean", "score_incorrect_max_mean",
    "score_incorrect_mean", "score_incorrect_total_mean", "tie_fraction",
    "output_silent_fraction", "hidden_spikes_mean", "predictive_entropy_normalized",
    "loss_classification", "loss_classification_per_class",
}
TIMING = {"timing_epoch_seconds", "timing_optimization_seconds",
          "timing_batch_mean_seconds", "timing_batch_median_seconds", "timing_batch_count",
          "timing_train_evaluation_seconds", "timing_validation_seconds"}
METRICS = {
    "loss_train", "acc_train", "acc_validation", "loss_validation_classification",
    "loss_train_classification", "loss_train_reg_spikes", "loss_train_reg_neurons",
    "reg_train_spikes_raw", "reg_train_neurons_raw", "train_epoch_accuracy", "train_epoch_evaluated",
} | TIMING | {p+k for p in ("train_online_", "train_epoch_", "validation_") for k in CLASSIFICATION} | {
    f"weight_{m}_{k}" for m in ("input", "recurrent", "output") for k in
    ("master_relative_l2_change", "master_mean_abs_change", "effective_changed_fraction",
     "effective_mean_abs_change")}
PROVENANCE = {
    "metrics_schema_version", "loss_objective_version", "score_type", "evaluation_metric",
    "class_labels", "classification_window_steps", "training_accuracy_aggregation",
    "training_loss_aggregation", "validation_loss_aggregation", "train_eval_interval",
    "reg_spikes_coefficient", "reg_neurons_coefficient", "eprop", "eprop_mode", "nb_hidden",
    "batch_size", "learning_rate", "nb_epochs", "random_tie_breaking", "quantize_weights",
    "split_seed", "repository_commit", "repository_dirty", "gpu_model", "split_fingerprint",
    "dataset_identifier", "linear_decay", "lower_bound", "repetition_seed", "epochs",
    "run_id", "data_steps", "weight_telemetry",
}
PARAMETERS = PROVENANCE | {"letters", "reg_spikes", "reg_neurons", "validation",
                          "early_stop_epochs", "delayed_output", "repetitions", "seed"}
IDENTITY = {"experiment_id", "trial_id", "repetition", "seed", "epoch", "epoch_id",
            "repetition_id", "gpu", "reg_neurons"}
REP_TIMING = {"repetition", "seed", "started_at", "finished_at", "duration_seconds",
              "setup_seconds", "training_call_seconds", "selected_model_evaluation_seconds",
              "finalization_seconds", "timing_source"}


def strict_json(data):
    def invalid(value):
        raise ValueError(f"Invalid JSON constant: {value}")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(data, parse_constant=invalid, object_pairs_hook=unique)


def identity(*parts):
    return json.dumps(list(parts), separators=(",", ":"))


def positive_int(x):
    return type(x) is int and x > 0


def source_for(row, key):
    return row.get("metric_sources", {}).get(key, "unavailable")


def exact_value(row, key):
    return row.get(key) if source_for(row, key) in EXACT else None


def normalize(row, experiment):
    if (row["experiment_id"] != experiment or not isinstance(row["trial_id"], str)
            or not positive_int(row["repetition"]) or not positive_int(row["epoch"])):
        raise ValueError("Invalid epoch identity")
    rid = identity(experiment, row["trial_id"], row["repetition"])
    eid = identity(experiment, row["trial_id"], row["repetition"], row["epoch"])
    if row["repetition_id"] != rid or row["epoch_id"] != eid:
        raise ValueError("Noncanonical epoch/repetition identity")
    if row.get("source") not in EXACT | {"log_rounded"}:
        raise ValueError(f"{eid}: unknown row source")
    out = {k:v for k,v in row.items() if k in METRICS | PROVENANCE | IDENTITY |
           {"source", "timestamp", "exact_conflict"}}
    out["metric_sources"] = {}
    out["timing_sources"] = {}
    for key in METRICS & row.keys():
        src = source_for(row,key)
        if src not in PRIORITY or (row[key] is not None and src == "unavailable"):
            raise ValueError(f"{eid}: invalid/missing field provenance: {key}")
        out["metric_sources"][key] = src if row[key] is not None else "unavailable"
    for key in TIMING:
        value = row.get(key)
        expected = ("unavailable" if value is None else
                    "measured_epoch" if source_for(row,key) in EXACT else "log_interval")
        actual = row.get("timing_sources", {}).get(key, expected)
        if actual != expected or (key == "timing_epoch_seconds" and
                                  row.get("timing_source", expected) != expected):
            raise ValueError(f"{eid}: inconsistent timing provenance {key}")
        if value is not None and (isinstance(value,bool) or not isinstance(value,(int,float))
                                  or not math.isfinite(value) or value < 0):
            raise ValueError(f"{eid}: invalid timing {key}")
        out["timing_sources"][key] = expected
    out["timing_source"] = out["timing_sources"]["timing_epoch_seconds"]
    return out


def read_archive(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or not MEMBERS | {"manifest.json"} <= set(names):
            raise ValueError(f"{path}: missing or duplicate archive members")
        manifest = strict_json(z.read("manifest.json"))
        if manifest.get("export_schema_version") != 1:
            raise ValueError(f"{path}: unsupported export schema")
        if set(manifest["sha256"]) != set(names)-{"manifest.json"}:
            raise ValueError(f"{path}: incomplete checksum manifest")
        data = {k:z.read(k) for k in MEMBERS}
        for key, digest in manifest["sha256"].items():
            payload = data[key] if key in data else z.read(key)
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"{path}: checksum mismatch: {key}")
    experiment = manifest["experiment_id"]
    if not isinstance(experiment,str) or not experiment or manifest["kind"] not in {
        "controlled","ordinary_or_grouped_hpo"
    }:
        raise ValueError("Invalid experiment scope")
    rows = [normalize(strict_json(line), experiment) for line in data["epochs.jsonl"].splitlines()]
    reps = strict_json(data["repetitions.json"])
    conditions = strict_json(data["conditions.json"])
    plan = strict_json(data["experiment_plan.json"])
    issues = strict_json(data["issues.json"])
    def unique(items, key):
        result = {}
        for item in items:
            if item[key] in result:
                raise ValueError(f"{path}: duplicate {key}: {item[key]}")
            result[item[key]] = item
        return result
    epochs = unique(rows,"epoch_id")
    repetitions = unique(reps,"repetition_id")
    trials = unique(conditions,"trial_id")
    if (len(rows)!=manifest["observed_epochs"] or len(reps)!=manifest["observed_repetitions"]
            or len(conditions)!=manifest["condition_count"]):
        raise ValueError(f"{path}: manifest count mismatch")
    counts = defaultdict(int)
    for row in rows:
        rid = row["repetition_id"]
        rep = repetitions.get(rid)
        if (rep is None or row["trial_id"] not in trials or rep["trial_id"]!=row["trial_id"]
                or rep["repetition"]!=row["repetition"]):
            raise ValueError(f"{path}: orphan or inconsistent epoch")
        counts[rid] += 1
        if rep.get("seed") is not None and row.get("seed") is not None and rep["seed"] != row["seed"]:
            raise ValueError(f"{path}: repetition seed mismatch")
    for rid, rep in repetitions.items():
        if rid != identity(experiment,rep["trial_id"],rep["repetition"]) or counts[rid]!=rep["observed_epochs"]:
            raise ValueError(f"{path}: repetition identity/count mismatch")
    return manifest, plan, trials, repetitions, epochs, issues


def merge_epoch(left, right, conflicts, warnings):
    """Deduplicate by canonical epoch ID, preserving per-field source."""
    result = dict(left)
    result["metric_sources"] = dict(left["metric_sources"])
    result["timing_sources"] = dict(left["timing_sources"])
    rid = left["repetition_id"]
    for key in METRICS & right.keys():
        a,b = left.get(key),right.get(key)
        sa,sb = source_for(left,key),source_for(right,key)
        if a is not None and b is not None and a != b:
            if sa in EXACT and sb in EXACT:
                conflicts[rid].add(f"{left['epoch_id']}: conflicting exact {key}")
            elif sa==sb=="log_rounded" and key in TIMING:
                warnings.append(f"{left['epoch_id']}: differing log estimates for {key}; retained first")
        if b is not None and (a is None or PRIORITY[sb]>PRIORITY[sa]):
            result[key] = b
            result["metric_sources"][key] = sb
            if key in TIMING:
                result["timing_sources"][key] = right["timing_sources"][key]
        elif key not in result:
            result[key] = None
            result["metric_sources"][key] = "unavailable"
    for key in (PROVENANCE | {"seed","gpu","reg_neurons"}) & right.keys():
        a,b = left.get(key),right[key]
        if a is not None and b is not None and a != b:
            if left["source"] in EXACT and right["source"] in EXACT:
                conflicts[rid].add(f"{left['epoch_id']}: conflicting provenance {key}")
            elif right["source"] in EXACT:
                result[key]=b
        elif a is None:
            result[key] = b
    if PRIORITY[right["source"]]>PRIORITY[left["source"]]:
        result["source"] = right["source"]
    result["timing_source"] = result["timing_sources"]["timing_epoch_seconds"]
    if left.get("exact_conflict") or right.get("exact_conflict") or conflicts[rid]:
        result["exact_conflict"] = True
    return result


def read_research(paths):
    """One scope, exact contiguous full-budget repetitions, sticky conflicts.

    A condition can still be running. Do not equate exact repetition coverage
    with final worker/NNI status or verified trial objective.
    """
    epochs, reps, conditions, manifests = {}, {}, {}, []
    conflicts = defaultdict(set)
    issues = []
    scope = None
    plan_out = None
    for path in sorted(paths, key=str):
        manifest, plan, cs, rs, es, warnings = read_archive(path)
        key = (manifest["experiment_id"],manifest["kind"])
        if scope is not None and key != scope:
            raise ValueError("Different experiment identities/scopes; replay separately")
        scope = key
        manifests.append(manifest)
        issues.extend(f"{path.name}: {w}" for w in warnings)
        static_plan = {k:v for k,v in plan.items() if k!="scheduler_timing"}
        if plan_out is not None and static_plan!=plan_out:
            raise ValueError("Conflicting experiment plans")
        plan_out = static_plan
        for tid,c in cs.items():
            params = {k:v for k,v in c.get("parameters",{}).items() if k in PARAMETERS}
            old = conditions.setdefault(tid,{"parameters":{},"seeds":None,"split_seed":None,
                                             "statuses":[],"gpu":None,"worker_timings":[]})
            for name,value in params.items():
                if value is not None:
                    if old["parameters"].get(name) not in (None,value):
                        raise ValueError(f"{tid}: conflicting condition parameter {name}")
                    old["parameters"][name]=value
            for name in ("seeds","split_seed","gpu"):
                value=c.get(name)
                if value is not None:
                    if old[name] not in (None,value):
                        raise ValueError(f"{tid}: conflicting {name}")
                    old[name]=value
            old["statuses"]=sorted(set(old["statuses"]+[c["status"]]))
            timing={k:c[k] for k in ("started_at","finished_at","duration_seconds","worker_timing_source") if c.get(k) is not None}
            if timing and timing not in old["worker_timings"]:
                old["worker_timings"].append(timing)
        for rid,r in rs.items():
            prev = reps.setdefault(rid,{"trial_id":r["trial_id"],"repetition":r["repetition"],
                "seed":None,"planned_epochs":None,"provenance":{},"timing":None,
                "statuses":[],"exported_exact_full_budget":[]})
            for name in ("seed","planned_epochs"):
                if r.get(name) is not None:
                    if prev[name] not in (None,r[name]):
                        conflicts[rid].add(f"Conflicting repetition {name}")
                    prev[name]=r[name]
            for name,value in r.get("provenance",{}).items():
                if name in PROVENANCE and value is not None:
                    if prev["provenance"].get(name) not in (None,value):
                        conflicts[rid].add(f"Conflicting repetition provenance {name}")
                    prev["provenance"][name]=value
            timing = r.get("timing")
            if timing is not None:
                timing={k:v for k,v in timing.items() if k in REP_TIMING}
                if prev["timing"] is not None and prev["timing"]!=timing:
                    conflicts[rid].add("Conflicting repetition timing")
                prev["timing"]=timing
            prev["statuses"]=sorted(set(prev["statuses"]+[r["repetition_status"]]))
            prev["exported_exact_full_budget"].append(r["exact_full_budget"])
        # A duplicate journal can be discarded by the v1 producer before it
        # can attach a row conflict flag. Until issues are structured, refuse
        # that archive's repetitions rather than guess which one was affected.
        if any("duplicate journal epoch" in str(w).lower() for w in warnings):
            for rid in rs:
                conflicts[rid].add("Unscoped duplicate journal warning in source archive")
        local_groups=defaultdict(list)
        for row in es.values():
            local_groups[row["repetition_id"]].append(row)
        for rid,r in rs.items():
            budget=r.get("planned_epochs")
            local=local_groups[rid]
            apparently_exact=(positive_int(budget) and
                sorted(x["epoch"] for x in local)==list(range(1,budget+1)) and
                all(exact_value(x,"acc_validation") is not None for x in local))
            if apparently_exact and not r["exact_full_budget"]:
                conflicts[rid].add("Exporter rejected an apparently exact full-budget history")
        for eid,row in es.items():
            rid=row["repetition_id"]
            if row.get("exact_conflict"):
                conflicts[rid].add(f"{eid}: exporter exact-conflict flag")
            epochs[eid]=merge_epoch(epochs[eid],row,conflicts,issues) if eid in epochs else row
    if scope is None:
        raise ValueError("No archives")
    groups=defaultdict(list)
    for row in epochs.values():
        groups[row["repetition_id"]].append(row)
    for rid,rows in groups.items():
        rows.sort(key=lambda r:r["epoch"])
        rep=reps[rid]
        if any(r.get("seed") is not None and rep["seed"] is not None and r["seed"]!=rep["seed"] for r in rows):
            conflicts[rid].add("Inconsistent epoch seed")
        for key in PROVENANCE | {"gpu","reg_neurons"}:
            values=[r[key] for r in rows if r["source"] in EXACT and r.get(key) is not None]
            if key in rep["provenance"]:
                values.append(rep["provenance"][key])
            if values and any(v!=values[0] for v in values[1:]):
                conflicts[rid].add(f"Inconsistent epoch provenance {key}")
        rep["exact_conflicts"]=sorted(conflicts[rid])
        budget=rep["planned_epochs"]
        rep["observed_epochs"]=len(rows)
        rep["exact_full_budget"]=(positive_int(budget) and
            [r["epoch"] for r in rows]==list(range(1,budget+1)) and
            all(exact_value(r,"acc_validation") is not None for r in rows) and not conflicts[rid])
        if not rep["exact_full_budget"]:
            issues.append(f"{rid}: ineligible exact full-budget repetition; " +
                          ("; ".join(rep["exact_conflicts"]) or "missing exact epochs or unknown budget"))
    return {"experiment_id":scope[0],"kind":scope[1],"manifests":manifests,"plan":plan_out,
            "conditions":conditions,"repetitions":reps,"groups":dict(groups),"issues":issues}
