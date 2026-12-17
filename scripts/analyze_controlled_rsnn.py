"""Validate and analyze a schema-v1 controlled RSNN research ZIP, without training.

Only exact full-budget repetitions contribute to scientific comparisons.
Partial snapshots require --allow-incomplete. No test outcomes are read.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev, median
import zipfile

EXACT = {"npz", "journal"}
MEMBERS = {"experiment_plan.json", "conditions.json", "repetitions.json", "epochs.jsonl", "issues.json"}
SCALARS = (
    "acc_validation", "validation_accuracy_expected_macro",
    "loss_validation_classification", "validation_margin_mean", "validation_margin_median",
    "validation_margin_p10", "validation_margin_p25", "validation_margin_positive_fraction",
    "validation_tie_fraction", "validation_output_silent_fraction", "validation_hidden_spikes_mean",
    "validation_score_correct_mean", "validation_score_incorrect_max_mean",
    "validation_score_incorrect_mean", "validation_score_incorrect_total_mean",
    "validation_predictive_entropy_normalized", "loss_train", "loss_train_classification",
    "loss_train_reg_spikes", "loss_train_reg_neurons", "reg_train_spikes_raw",
    "reg_train_neurons_raw", "train_online_accuracy_expected", "train_epoch_accuracy_expected",
)
GRADIENT_FIELDS = (
    "gradient_sampled", "gradient_batch_index", "gradient_batch_size", "gradient_measurement_seconds",
    *(f"gradient_{matrix}_{suffix}" for matrix in ("input","recurrent","output")
      for suffix in ("classification_l2_norm","l1_l2_norm","l2_l2_norm","total_l2_norm",
                     "classification_l1_cosine","classification_l2_cosine","l1_l2_cosine",
                     "sum_residual_l2_norm")),
)
CLASS_METRICS = ("validation_accuracy_expected_per_class", "validation_margin_mean_per_class",
                 "validation_loss_classification_per_class", "validation_margin_median_per_class",
                 "validation_margin_positive_fraction_per_class", "validation_class_sample_count")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strict_json(data):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON constant {value}")
    return json.loads(data, parse_constant=invalid)


def identity(*parts):
    return json.dumps(list(parts), separators=(",", ":"))


def exact_value(row, key):
    if row.get("metric_sources", {}).get(key, row.get("source")) not in EXACT:
        return None
    return row.get(key)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def describe(values):
    values = [v for v in values if number(v)]
    return {"n": len(values), "mean": mean(values) if values else None,
            "sd": stdev(values) if len(values) > 1 else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


def load_archive(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and set(names) == MEMBERS | {"manifest.json"},
                "Unexpected or duplicate archive members")
        manifest = strict_json(archive.read("manifest.json"))
        require(manifest["export_schema_version"] == 1 and manifest["kind"] == "controlled",
                "Expected controlled research export schema v1")
        require(set(manifest["sha256"]) == MEMBERS, "Incomplete checksum manifest")
        payload = {}
        for name in MEMBERS:
            raw = archive.read(name)
            require(hashlib.sha256(raw).hexdigest() == manifest["sha256"][name],
                    f"Checksum mismatch: {name}")
            payload[name] = ([strict_json(line) for line in raw.splitlines() if line.strip()]
                             if name.endswith(".jsonl") else strict_json(raw))
    return (manifest, payload["experiment_plan.json"], payload["conditions.json"],
            payload["repetitions.json"], payload["epochs.jsonl"], payload["issues.json"])


SPIKE_FIELDS = ("validation_hidden_spikes_total_mean", "validation_output_spikes_total_mean",
                "validation_emitted_spikes_total_mean")


def spike_totals(row, fixed):
    """Only explicit full-window spike-count scores are total output spikes."""
    hidden, correct, wrong = (exact_value(row, k) for k in (
        "validation_hidden_spikes_mean", "validation_score_correct_mean",
        "validation_score_incorrect_total_mean"))
    h = row.get("nb_hidden", fixed.get("nb_hidden"))
    hidden_total = h * hidden if type(h) is int and h > 0 and number(hidden) and hidden >= 0 else None
    output_total = (correct + wrong if row.get("score_type") == "output_spike_count"
                    and row.get("classification_window_steps") == 0
                    and number(correct) and number(wrong) and min(correct, wrong) >= 0 else None)
    return dict(zip(SPIKE_FIELDS, (hidden_total, output_total,
                hidden_total + output_total if hidden_total is not None and output_total is not None else None)))


def pareto_summary(summaries, phase, complete):
    acc = phase + "_acc_validation_mean"
    spikes = phase + "_validation_emitted_spikes_total_mean_mean"
    coverage = phase + "_validation_emitted_spikes_total_mean_n"
    if not complete or not summaries or any(
            not number(c.get(acc)) or not number(c.get(spikes))
            or c.get(coverage) != len(c["exact_seeds"]) for c in summaries):
        return {"available": False, "frontier": [], "accuracy_tolerances": []}
    frontier = [c["trial_id"] for c in summaries if not any(
        d[acc] >= c[acc] and d[spikes] <= c[spikes] and
        (d[acc] > c[acc] or d[spikes] < c[spikes]) for d in summaries)]
    best = max(c[acc] for c in summaries)
    choices = []
    for tolerance in (0, 1, 2):
        eligible = [c for c in summaries if c[acc] >= best - tolerance/100 - 1e-12]
        chosen = min(eligible, key=lambda c: (c[spikes], -c[acc], c["trial_id"]))
        choices.append({"tolerance_pp": tolerance, "trial_id": chosen["trial_id"],
                        "accuracy": chosen[acc], "spikes_per_sample": chosen[spikes]})
    return {"available": True, "frontier": frontier, "accuracy_tolerances": choices}


def loss_decomposition_matches(row, terms):
    """Check the recorded total, not a reconstruction of the training objective.

    Historical rows keep their original check. In v5 the native FP32 batch
    objective contains two rounded additions; the separately recorded
    components and total are each sample-weighted in float64. Bound the
    native addition roundoff only for explicitly declared FP32 v5 rows.
    This is an archive consistency check, not a trajectory tolerance.
    """
    if row.get("metrics_schema_version") == 5:
        require(row.get("training_loss_aggregation") == "sample_weighted_batch_objective_mean",
                "Unknown v5 training loss aggregation")
        dtype = row.get("realized_dtype")
        require(dtype in ("torch.float32", "torch.float64"), "Missing or unknown v5 loss dtype")
        if dtype == "torch.float32":
            require(all(v >= 0 for v in terms), "Negative v5 loss term")
            # Two additions, with unit roundoff 2^-24; gamma_2 bounds
            # their accumulated relative error for nonnegative terms.
            u = 2.0**-24
            gamma2 = (2*u)/(1-2*u)
            component_sum = math.fsum(terms[1:])
            return abs(terms[0]-component_sum) <= gamma2*component_sum + 1e-10
    return math.isclose(terms[0], sum(terms[1:]), rel_tol=1e-9, abs_tol=1e-10)


def analyze(path, allow_incomplete=False):
    manifest, plan, conditions, repetitions, rows, issues = load_archive(path)
    exp = manifest["experiment_id"]
    fixed, seeds = plan["fixed_parameters"], plan["seeds"]
    budget, labels = fixed["epochs"], fixed["letters"]
    require(fixed["evaluation_metric"] == "expected_accuracy" and fixed["validation"]
            and not fixed.get("early_stop_epochs"), "Expected full-budget expected-accuracy grid")
    require(isinstance(budget, int) and budget > 0 and len(labels) >= 2
            and len(set(labels)) == len(labels) and seeds and len(set(seeds)) == len(seeds),
            "Invalid planned budget, classes or seeds")
    by_trial = {c["trial_id"]: c for c in conditions}
    require(len(by_trial) == len(conditions) == manifest["condition_count"], "Duplicate/missing conditions")
    joint = any("reg_spikes" in c for c in conditions)
    def l1(c):
        return c.get("reg_spikes", fixed.get("reg_spikes"))
    if joint:
        require("reg_spikes" not in fixed and all(number(c.get("reg_spikes")) and c["reg_spikes"] >= 0
                for c in conditions), "Invalid joint L1 factor")
    require(len({(c["learning_rate"], l1(c), c["reg_neurons"]) for c in conditions}) == len(conditions),
            "Duplicate factor cells")
    require(plan["planned_epochs"] == len(conditions)*len(seeds)*budget
            and plan["planned_repetitions"] == len(conditions)*len(seeds), "Plan totals inconsistent")
    require(len(rows) == manifest["observed_epochs"] and len(repetitions) == manifest["observed_repetitions"],
            "Manifest observation counts inconsistent")
    groups, seen = defaultdict(list), set()
    for r in rows:
        t, rep, ep = r["trial_id"], r["repetition"], r["epoch"]
        require(t in by_trial and isinstance(rep, int) and 1 <= rep <= len(seeds)
                and isinstance(ep, int) and 1 <= ep <= budget, "Unknown trial/repetition/epoch")
        rid, eid = identity(exp,t,rep), identity(exp,t,rep,ep)
        require(r["experiment_id"] == exp and r["repetition_id"] == rid and r["epoch_id"] == eid
                and eid not in seen and r["seed"] == seeds[rep-1], f"Identity conflict: {eid}")
        require(r.get("learning_rate") == by_trial[t]["learning_rate"]
                and r.get("reg_neurons") == by_trial[t]["reg_neurons"], f"Factor mismatch: {eid}")
        if joint:
            require(r.get("reg_spikes") == l1(by_trial[t]), f"L1 factor mismatch: {eid}")
            if r.get("source") in EXACT:
                require(r.get("reg_spikes_coefficient") == l1(by_trial[t])
                        and r.get("reg_neurons_coefficient") == by_trial[t]["reg_neurons"],
                        f"Executed regularization coefficient mismatch: {eid}")
        seen.add(eid)
        groups[rid].append(r)
    declared = {r["repetition_id"]: r for r in repetitions}
    require(len(declared) == len(repetitions) and declared.keys() == groups.keys(),
            "Repetition index does not match epochs")
    accepted, exclusions, per_class, curves = [], [], [], []
    loss_residuals, gaps = [], []
    for rid, curve in sorted(groups.items()):
        curve.sort(key=lambda r:r["epoch"])
        first = curve[0]
        trial, seed = first["trial_id"], first["seed"]
        declaration = declared[rid]
        require(declaration["trial_id"] == trial and declaration["seed"] == seed
                and declaration["observed_epochs"] == len(curve)
                and declaration["planned_epochs"] == budget, f"Repetition metadata mismatch: {rid}")
        exact = ([r["epoch"] for r in curve] == list(range(1,budget+1))
                 and all(r.get("source") in EXACT and not r.get("exact_conflict")
                         and number(exact_value(r,"acc_validation")) for r in curve))
        require(bool(declaration["exact_full_budget"]) == exact, f"Completeness flag mismatch: {rid}")
        if declaration.get("repetition_status") == "FAILED" or any(r.get("repetition_failed") for r in curve):
            exclusions.append({"repetition_id":rid,"reason":"failed repetition","epochs":len(curve)})
            continue
        if not exact:
            exclusions.append({"repetition_id":rid,"reason":"incomplete or nonexact","epochs":len(curve)})
            continue
        for r in curve:
            a = exact_value(r,"acc_validation")
            expected = exact_value(r,"validation_accuracy_expected")
            require(0 <= a <= 1 and number(expected) and math.isclose(a, expected, abs_tol=1e-12),
                    f"Expected accuracy disagreement: {r['epoch_id']}")
            require(r.get("class_labels") == labels and r.get("evaluation_metric") == "expected_accuracy"
                    and r.get("loss_objective_version") == plan["loss_objective_version"],
                    f"Metric semantics mismatch: {r['epoch_id']}")
            loss_keys = ("loss_train","loss_train_classification","loss_train_reg_spikes","loss_train_reg_neurons")
            terms = [exact_value(r,k) for k in loss_keys]
            require(all(number(v) for v in terms), f"Missing loss decomposition: {r['epoch_id']}")
            residual = abs(terms[0]-sum(terms[1:]))
            require(loss_decomposition_matches(r, terms),
                    f"Loss decomposition mismatch: {r['epoch_id']}")
            loss_residuals.append(residual)
            online, frozen = (exact_value(r,k) for k in ("train_online_accuracy_expected","train_epoch_accuracy_expected"))
            if number(online) and number(frozen):
                gaps.append(frozen-online)
            counts = exact_value(r,"validation_class_sample_count")
            acc = exact_value(r,"validation_accuracy_expected_per_class")
            require(isinstance(counts,list) and isinstance(acc,list) and len(counts)==len(acc)==len(labels)
                    and all(isinstance(n,int) and n>=0 for n in counts) and sum(counts)>0,
                    f"Invalid class coverage: {r['epoch_id']}")
            require(all(number(v) and 0<=v<=1 for n,v in zip(counts,acc) if n)
                    and math.isclose(sum(n*v for n,v in zip(counts,acc) if n)/sum(counts),a,abs_tol=1e-12),
                    f"Class accuracy disagreement: {r['epoch_id']}")
            totals = spike_totals(r, fixed)
            if joint:
                require(all(number(v) for v in totals.values()), "Joint grid requires exact full-window spike totals")
            curves.append({"trial_id":trial,"seed":seed,"epoch":r["epoch"],
                           "learning_rate":by_trial[trial]["learning_rate"], "reg_spikes":l1(by_trial[trial]),
                           "reg_neurons":by_trial[trial]["reg_neurons"], **totals,
                           **{k:exact_value(r,k) for k in SCALARS},
                           **{k:exact_value(r,k) for k in GRADIENT_FIELDS if k in r}})
        best = max(curve,key=lambda r:(r["acc_validation"],r["epoch"]))
        final = curve[-1]
        first_best = next(r["epoch"] for r in curve if r["acc_validation"]==best["acc_validation"])
        result = {"repetition_id":rid,"trial_id":trial,"seed":seed,"gpu":by_trial[trial].get("gpu"),
                  "learning_rate":by_trial[trial]["learning_rate"],"reg_spikes":l1(by_trial[trial]),"reg_neurons":by_trial[trial]["reg_neurons"],
                  "first_best_epoch":first_best,"selected_epoch":best["epoch"],"budget":budget}
        for phase,r in (("selected",best),("final",final)):
            result.update({phase+"_"+k:exact_value(r,k) for k in SCALARS})
            result.update({phase+"_"+k:v for k,v in spike_totals(r, fixed).items()})
            for i,label in enumerate(labels):
                record = {"trial_id":trial,"seed":seed,"phase":phase,"label":label,
                          "learning_rate":by_trial[trial]["learning_rate"],"reg_spikes":l1(by_trial[trial]),"reg_neurons":by_trial[trial]["reg_neurons"]}
                for key in CLASS_METRICS:
                    values = exact_value(r,key)
                    require(values is None or isinstance(values,list) and len(values)==len(labels),
                            f"Class vector shape mismatch: {rid}/{key}")
                    record[key]=values[i] if values is not None else None
                per_class.append(record)
        accepted.append(result)
    by_cell = defaultdict(dict)
    for r in accepted:
        by_cell[r["trial_id"]][r["seed"]]=r
    summaries, contrasts = [], []
    for t,c in sorted(by_trial.items()):
        reps = by_cell[t]
        complete = set(reps)==set(seeds) and c["status"]=="SUCCEEDED"
        summary={"trial_id":t,"learning_rate":c["learning_rate"],"reg_spikes":l1(c),"reg_neurons":c["reg_neurons"],
                 "gpu":c.get("gpu"),"condition_status":c["status"],"exact_seeds":sorted(reps),
                 "complete_condition":complete}
        for field in ("selected_acc_validation","final_acc_validation","selected_epoch","first_best_epoch",
                      "selected_validation_hidden_spikes_mean","final_validation_hidden_spikes_mean",
                      "selected_validation_margin_mean","final_validation_margin_mean",
                      "selected_loss_validation_classification","final_loss_validation_classification",
                      "final_loss_train_reg_neurons","final_loss_train_classification","final_loss_train_reg_spikes",
                      *(phase+"_"+k for phase in ("selected","final") for k in SPIKE_FIELDS)):
            stats=describe(r.get(field) for r in reps.values())
            summary.update({field+"_"+k:v for k,v in stats.items()})
        summary["validation_objective"]=summary["selected_acc_validation_mean"] if complete else None
        summaries.append(summary)
    for a,b in itertools.combinations(summaries,2):
        differences = [k for k in ("learning_rate","reg_spikes","reg_neurons") if a[k] != b[k]]
        if len(differences) != 1:
            continue
        factor = differences[0]
        if a[factor]>b[factor]:
            a,b=b,a
        left,right=by_cell[a["trial_id"]],by_cell[b["trial_id"]]
        shared=sorted(left.keys() & right.keys())
        for field in ("selected_acc_validation","final_acc_validation","selected_validation_hidden_spikes_mean",
                      "final_validation_hidden_spikes_mean","selected_validation_margin_mean","final_validation_margin_mean",
                      "selected_loss_validation_classification","final_loss_validation_classification",
                      *(phase+"_"+k for phase in ("selected","final") for k in SPIKE_FIELDS)):
            pairs=[(s,left[s].get(field),right[s].get(field)) for s in shared]
            pairs=[(s,x,y) for s,x,y in pairs if number(x) and number(y)]
            delta=[y-x for _,x,y in pairs]
            contrasts.append({"factor":factor,"reference":a["trial_id"],"comparison":b["trial_id"],
                              "metric":field,"seeds":[s for s,_,_ in pairs],
                              "seed_deltas":delta,"cross_gpu_or_unknown":[s for s,_,_ in pairs
                              if left[s]["gpu"] is None or right[s]["gpu"] is None or left[s]["gpu"]!=right[s]["gpu"]],
                              **describe(delta)})
    complete = all(c["complete_condition"] for c in summaries) and not issues
    require(allow_incomplete or complete, "Grid incomplete or export issues present; use --allow-incomplete for exploratory analysis")
    rank=sorted((c for c in summaries if c["complete_condition"]),
                key=lambda c:(-c["validation_objective"],c["trial_id"])) if complete else []
    gradient_interval = fixed.get("gradient_sample_interval", 0)
    require(type(gradient_interval) is int and gradient_interval >= 0, "Invalid gradient sample interval")
    if gradient_interval:
        # Only accepted exact full-budget histories are inspected. Missing values
        # on frozen matrices and undefined cosines are expected, not zeros.
        for r in curves:
            sampled = r["epoch"] == 1 or r["epoch"] % gradient_interval == 0 or r["epoch"] == budget
            require(r.get("gradient_sampled") is sampled, "Gradient sample mask mismatch")
            require(number(r.get("gradient_measurement_seconds")) and r["gradient_measurement_seconds"] >= 0,
                    "Missing gradient measurement duration")
            if sampled:
                require(r.get("gradient_batch_index") == 1 and number(r.get("gradient_batch_size"))
                        and r["gradient_batch_size"] > 0, "Invalid sampled gradient batch")
                matrices = 0
                for matrix in ("input","recurrent","output"):
                    prefix = f"gradient_{matrix}_"
                    norms = [r.get(prefix+s) for s in ("classification_l2_norm","l1_l2_norm","l2_l2_norm",
                                                       "total_l2_norm","sum_residual_l2_norm")]
                    cosines = [r.get(prefix+s) for s in ("classification_l1_cosine","classification_l2_cosine","l1_l2_cosine")]
                    if all(v is None for v in norms):
                        require(all(v is None for v in cosines), "Frozen gradient matrix has alignment")
                        continue
                    matrices += 1
                    require(all(number(v) and v >= 0 for v in norms), "Invalid component gradient norms")
                    require(all(v is None or number(v) and -1 <= v <= 1 for v in cosines),
                            "Invalid component gradient cosine")
                    for cosine, pair in zip(cosines, ((0,1),(0,2),(1,2))):
                        require((cosine is None) == (norms[pair[0]] == 0 or norms[pair[1]] == 0),
                                "Undefined gradient alignment mismatch")
                require(matrices > 0, "No sampled trainable matrix")
            else:
                require(r["gradient_measurement_seconds"] == 0 and
                        all(r.get(k) is None for k in GRADIENT_FIELDS if k not in
                            {"gradient_sampled","gradient_measurement_seconds"}),
                        "Unexpected measurement on unsampled epoch")
    report={"experiment_id":exp,"exported_at":manifest["exported_at"],"complete_grid":complete,
            "observed_epochs":len(rows),"planned_epochs":plan["planned_epochs"],
            "exact_full_budget_repetitions":len(accepted),"planned_repetitions":plan["planned_repetitions"],
            "excluded_repetitions":exclusions,"issues":issues,"max_loss_decomposition_residual":max(loss_residuals,default=None),
            "timing_coverage":dict(Counter(r.get("timing_source","unavailable") for r in rows)),
            "gradient_sample_interval":gradient_interval,
            "gradient_sampled_epochs":sum(r.get("gradient_sampled") is True for r in curves),
            "gradient_measurement_seconds":describe(r.get("gradient_measurement_seconds") for r in curves if r.get("gradient_sampled") is True),
            "training_accuracy_gap_fixed_minus_online":describe(gaps),
            "training_accuracy_absolute_gap":describe(abs(x) for x in gaps),
            "conditions":summaries,"ranking":[c["trial_id"] for c in rank],
            "spike_efficiency":{phase:pareto_summary(summaries,phase,complete) for phase in ("selected","final")},
            "limitations":["Seeds share one split; descriptive sample SD/ranges are not independent-data confidence intervals.",
                           "Cross-GPU contrasts are confounded. Activity is not measured energy; loss share is not gradient share.",
                           "Selected epoch is the last exact validation maximum; no test outcomes or stopping replay.",
                           "Partial grid has no overall ranking or Pareto selection. Missing optional diagnostics stay null.",
                           "Full-window emitted spikes exclude external input events; tolerances are descriptive sensitivity analysis, not a new checkpoint rule."]}
    return report,accepted,per_class,contrasts,curves


def write_csv(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows({k:json.dumps(v,allow_nan=False) if isinstance(v,(list,dict)) else v
                              for k,v in row.items()} for row in rows)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--allow-incomplete",action="store_true")
    args=parser.parse_args(argv)
    report,reps,classes,contrasts,curves=analyze(args.archive,args.allow_incomplete)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for name,rows in (("conditions",report["conditions"]),("repetitions",reps),("per_class",classes),
                      ("paired_contrasts",contrasts),("curves",curves)):
        write_csv(args.output/(name+".csv"),rows)
    print(f"Exact full-budget repetitions: {len(reps)}/{report['planned_repetitions']}")
    print(f"Complete grid: {report['complete_grid']}; ranking: {report['ranking']}")
    print(f"Analysis: {args.output}")


if __name__=="__main__":
    main()
