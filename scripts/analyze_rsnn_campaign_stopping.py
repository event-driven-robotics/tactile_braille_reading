"""Offline replay of the R07A-W campaign using the pinned research-only ES engine.

Run on the workstation. No training, sample-level data, test data, or live
scheduler integration. Outputs are compact derived evidence only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pandas as pd

from analyze_rsnn_campaign import CELLS, FACTORS, STAGES, PIN, DATA_SHA, cell_id

ROOT = Path(__file__).resolve().parents[1]
ENGINE_REV = "c4b82cd83d6e68657a49bf0ee80b9b48b563fcc0"
ENGINE_BLOB = "21d15ad4e3dc022a83d1605dc961f62fa1f08d2a"
ENGINE_PATH = "utils/early_stopping.py"
KEY = ["cell_id", "seed"]
IDENTITY = KEY + ["stage", "experiment_id", "trial_id", *FACTORS]
ACC = "acc_validation"
SPIKES = "validation_emitted_spikes_total_mean"
DIAGNOSTICS = {
    "nll": "loss_validation_classification",
    "margin": "validation_margin_mean",
    "tie": "validation_tie_fraction",
    "entropy": "validation_predictive_entropy_normalized",
    "hidden": "validation_hidden_spikes_mean",
    "silence": "validation_output_silent_fraction",
    "macro": "validation_accuracy_expected_macro",
}
SEEDS = (42, 43, 44)
BUDGET = 30
EPS = 1e-12
PRUNING = {
    "late_20_keep60": ((20, 60),),
    "moderate_15_keep90_25_keep60": ((15, 90), (25, 60)),
    "aggressive_10_keep60_20_keep30": ((10, 60), (20, 30)),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_engine():
    """Load exact reviewed pure Python engine from a local Git object.

    git fetch the early-stopping branch first. No checkout switch, no
    working-tree modifications, and no use of an unpinned policy module.
    """
    try:
        raw = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"{ENGINE_REV}:{ENGINE_PATH}"],
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError("Pinned ES object unavailable; fetch origin feature/rsnn-early-stopping") from exc
    actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    require(actual == ENGINE_BLOB, "Pinned early-stopping engine blob mismatch")
    module = types.ModuleType("_rsnn_pinned_es_" + ENGINE_REV[:12])
    sys.modules[module.__name__] = module
    exec(compile(raw, f"{ENGINE_REV}:{ENGINE_PATH}", "exec"), module.__dict__)
    return module


def policies(engine):
    """Same expected-accuracy grid as candidates() on the ES branch."""
    yield "full", engine.Policy("full")
    for t in (10, 15, 20, 24, 25):
        yield f"fixed_{t}", engine.Policy("fixed", warmup=t)
    for warmup, patience in ((10, 10), (15, 10), (20, 8), (25, 5)):
        for kind in ("patience", "dual", "margin"):
            yield f"{kind}_{warmup}_{patience}", engine.Policy(kind, warmup=warmup, patience=patience)
    yield "uniform", engine.Policy("uniform")


def read_campaign(source):
    summary = json.loads((source / "summary.json").read_text())
    require(summary["complete_primary_grid"] is True and
            summary["primary_repetitions"] == 360 and summary["bridge_repetitions"] == 12 and
            summary["epochs"] == 11160 and summary["training_revision"] == PIN and
            summary["recorded_dataset_sha256"] == DATA_SHA, "Unexpected campaign provenance")
    require(set(summary["stages"]) == set(STAGES), "Unexpected stages")
    # Explicit allowlist: do not read raw scores, sample IDs, or test fields.
    rcols = IDENTITY + ["role", "budget", "first_best_epoch", "selected_epoch",
                         "selected_" + ACC, "final_" + ACC, "selected_" + SPIKES, "final_" + SPIKES]
    ccols = IDENTITY + ["role", "epoch", ACC, SPIKES, *DIAGNOSTICS.values()]
    r = pd.read_csv(source / "repetitions.csv", usecols=rcols, float_precision="round_trip")
    c = pd.read_csv(source / "curves.csv", usecols=ccols, float_precision="round_trip")
    require(r.role.value_counts().to_dict() == {"primary": 360, "bridge": 12} and
            c.role.value_counts().to_dict() == {"primary": 10800, "bridge": 360}, "Role coverage")
    r, c = r[r.role == "primary"].copy(), c[c.role == "primary"].copy()
    require(not r.duplicated(KEY).any() and not c.duplicated(KEY + ["epoch"]).any(), "Duplicate primary identity")
    expected = {(cell_id(f), seed) for f in CELLS for seed in SEEDS}
    require(set(r[KEY].itertuples(index=False, name=None)) == expected, "Primary coverage")
    require(len(c[IDENTITY].drop_duplicates()) == 360 and
            len(c[IDENTITY].drop_duplicates().merge(r[IDENTITY], on=IDENTITY)) == 360, "Curve identity mismatch")
    require(r.budget.eq(BUDGET).all() and c.groupby(KEY).epoch.apply(
        lambda x: set(x) == set(range(1, BUDGET + 1))).all(), "Budget or epoch coverage")
    require(set(c[KEY].itertuples(index=False, name=None)) == expected, "Missing curves")
    for row in r.to_dict("records"):
        f = tuple(row[k] for k in FACTORS)
        require(f in CELLS and row["cell_id"] == cell_id(f), "Cell/factor mismatch")
        stage = STAGES[row["stage"]]
        require(row["experiment_id"] == stage[0] and row["seed"] in stage[2] and
                f in stage[3] and not (row["stage"] == "initial" and row["seed"] == 44),
                "Stage identity mismatch")
    required = [ACC, SPIKES, *DIAGNOSTICS.values()]
    require(np.isfinite(c[required]).all().all(), "Missing or nonfinite campaign diagnostics")
    for k in [ACC, "validation_accuracy_expected_macro", "validation_tie_fraction",
              "validation_predictive_entropy_normalized", "validation_output_silent_fraction"]:
        require(c[k].between(0, 1).all(), "Out-of-range metric: " + k)
    for k in [SPIKES, "loss_validation_classification", "validation_hidden_spikes_mean"]:
        require(c[k].ge(0).all(), "Negative metric: " + k)
    histories = {}
    for key, d in c.groupby(KEY, sort=True):
        histories[key] = d.sort_values("epoch").reset_index(drop=True)
    for row in r.to_dict("records"):
        d = histories[(row["cell_id"], row["seed"])]
        first, best = best_indices(d[ACC].to_numpy())
        require(row["selected_epoch"] == best + 1 and row["first_best_epoch"] == first + 1,
                "Checkpoint mismatch")
        for phase, ix in (("selected", best), ("final", BUDGET - 1)):
            for field in (ACC, SPIKES):
                require(math.isclose(float(row[phase + "_" + field]), float(d.iloc[ix][field]),
                                     rel_tol=0, abs_tol=1e-9), "Phase value mismatch")
    return r, histories, summary


def best_indices(a):
    """First and last exact maximum, matching existing checkpoint semantics."""
    ties = np.flatnonzero(a == np.max(a))
    return int(ties[0]), int(ties[-1])


def top_set(scores, k):
    """Include every exact tie at the kth boundary; deterministic, no arbitrary IDs."""
    require(0 < k <= len(scores), "Invalid top-k")
    cutoff = scores.nlargest(k).iloc[-1]
    return set(scores.index[scores >= cutoff])


def observations(engine, d):
    return tuple(engine.Observation(epoch=int(row["epoch"]), accuracy=float(row[ACC]),
                 **{k: float(row[v]) for k, v in DIAGNOSTICS.items()})
                 for row in d.to_dict("records"))


def compare_prefix(d, stop, reason, policy):
    require(1 <= stop <= len(d), "Stop outside history")
    a = d[ACC].to_numpy()
    first, full = best_indices(a)
    _, kept = best_indices(a[:stop])
    x, y = d.iloc[kept], d.iloc[full]
    return dict(policy=policy, cell_id=x.cell_id, seed=int(x.seed), **{k: x[k] for k in FACTORS},
                stop_epoch=stop, reason=reason, saved_epochs=len(d) - stop,
                first_best_epoch=first + 1, full_selected_epoch=full + 1, retained_epoch=kept + 1,
                full_accuracy=y[ACC], retained_accuracy=x[ACC], regret=max(0., y[ACC] - x[ACC]),
                full_spikes=y[SPIKES], retained_spikes=x[SPIKES], spike_delta=x[SPIKES] - y[SPIKES],
                macro_regret=y[DIAGNOSTICS["macro"]] - x[DIAGNOSTICS["macro"]],
                nll_delta=x[DIAGNOSTICS["nll"]] - y[DIAGNOSTICS["nll"]],
                margin_delta=x[DIAGNOSTICS["margin"]] - y[DIAGNOSTICS["margin"]])


def summarize_repetitions(d):
    stops = d[d.saved_epochs > 0]
    def fraction(mask, n):
        return float(mask.sum()/n) if n else np.nan
    result = dict(repetitions=len(d), stopped=len(stops), saved_epochs=int(d.saved_epochs.sum()),
                  saved_fraction=d.saved_epochs.sum()/(BUDGET*len(d)),
                  mean_regret_pp=100*d.regret.mean(), p95_regret_pp=100*d.regret.quantile(.95),
                  max_regret_pp=100*d.regret.max(), mean_spike_delta=d.spike_delta.mean(),
                  mean_macro_regret_pp=100*d.macro_regret.mean(),
                  mean_nll_delta=d.nll_delta.mean(), mean_margin_delta=d.margin_delta.mean())
    for name, threshold in (("any", 0), ("gt1pp", .01), ("gt2pp", .02), ("gt5pp", .05)):
        result[name + "_count"] = int((d.regret > threshold + EPS).sum())
        result[name + "_fraction_all"] = fraction(d.regret > threshold + EPS, len(d))
        result[name + "_fraction_stopped"] = fraction(stops.regret > threshold + EPS, len(stops))
    return result


def rankings(d):
    counts = d.groupby("cell_id").seed.agg(list)
    require(counts.apply(lambda x: sorted(x) == list(SEEDS)).all(), "Need all three seeds for ranking")
    q = d.groupby("cell_id").agg(full_accuracy=("full_accuracy", "mean"),
                                prefix_accuracy=("retained_accuracy", "mean"),
                                full_spikes=("full_spikes", "mean"),
                                prefix_spikes=("retained_spikes", "mean")).reset_index()
    f, p = q.set_index("cell_id")["full_accuracy"], q.set_index("cell_id")["prefix_accuracy"]
    require(len(q) >= 10, "Ranking needs at least ten cells")
    f10, p10, winners = top_set(f, 10), top_set(p, 10), top_set(p, 1)
    rho = f.rank().corr(p.rank()) if f.nunique() > 1 and p.nunique() > 1 else np.nan
    # All tied winners are included; use worst full accuracy to avoid optimistic ties.
    result = dict(spearman=rho, full_top10_size=len(f10), prefix_top10_size=len(p10),
                  top10_recovered=len(f10 & p10), top10_recovery=len(f10 & p10)/len(f10),
                  prefix_winners=";".join(sorted(winners)),
                  winner_full_regret_pp=100*(f.max() - f.loc[sorted(winners)].min()))
    q["full_rank"] = q.full_accuracy.rank(ascending=False, method="average")
    q["prefix_rank"] = q.prefix_accuracy.rank(ascending=False, method="average")
    return result, q


def replay_pruning(histories, schedule):
    """Synchronous cohort pruning, not ASHA/TPE; all seeds reach each rung."""
    cells = {key[0] for key in histories}
    require(all((cell, seed) in histories for cell in cells for seed in SEEDS), "Incomplete pruning cohort")
    active = set(cells)
    stopped = {cell: BUDGET for cell in cells}
    rung_rows = []
    previous = 0
    for epoch, keep in schedule:
        require(previous < epoch < BUDGET and keep >= 1, "Invalid pruning schedule")
        scores = pd.Series({cell: float(np.mean([histories[cell, s][ACC].iloc[:epoch].max()
                                                for s in SEEDS])) for cell in sorted(active)})
        retained = top_set(scores, min(keep, len(scores)))
        for cell, score in scores.items():
            rung_rows.append(dict(epoch=epoch, nominal_keep=keep, cell_id=cell,
                                  prefix_mean_best=score, retained=cell in retained))
        for cell in active - retained:
            stopped[cell] = epoch
        active = retained
        previous = epoch
    return stopped, active, rung_rows


def markdown_table(df):
    cols = list(df.columns)
    def fmt(x):
        if pd.isna(x):
            return "N/A"
        if isinstance(x, (float, np.floating)):
            return f"{x:.4f}"
        return str(x)
    return "\n".join(["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"]*len(cols)) + " |"] +
                     ["| " + " | ".join(fmt(x) for x in row) + " |" for row in df.itertuples(index=False, name=None)])


def run(source, output, engine=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    require(source != output and source not in output.parents and not output.exists(),
            "Use a fresh output directory outside analysis source")
    engine = load_engine() if engine is None else engine
    _, histories, summary = read_campaign(source)
    obs = {key: observations(engine, d) for key, d in histories.items()}
    policy_rows, summary_rows, condition_rows, subgroup_rows, config = [], [], [], [], {}
    for name, policy in policies(engine):
        config[name] = dict(vars(policy))
        rows = []
        for key, d in histories.items():
            stop, reason = engine.replay(obs[key], policy, 6, score_type="output_spike_count",
                                         metric="expected_accuracy")
            rows.append(compare_prefix(d, stop, reason, name))
        d = pd.DataFrame(rows)
        metrics, q = rankings(d)
        summary_rows.append(dict(policy=name, **summarize_repetitions(d), **metrics))
        condition_rows.append(q.assign(policy=name))
        policy_rows.append(d)
        for factor in [*FACTORS, "seed"]:
            for level, group in d.groupby(factor):
                subgroup_rows.append(dict(policy=name, factor=factor, level=level,
                                          **summarize_repetitions(group)))
    runs = pd.concat(policy_rows, ignore_index=True)
    results = pd.DataFrame(summary_rows)
    # First-best oracle is hindsight only and not a policy candidate.
    oracle = pd.DataFrame([compare_prefix(d, best_indices(d[ACC].to_numpy())[0]+1,
                                          "noncausal_first_best", "oracle")
                           for d in histories.values()])
    oracle_summary = summarize_repetitions(oracle)
    base = runs[runs.policy == "full"].groupby("cell_id").full_accuracy.mean()
    full_top = top_set(base, 10)
    shortlist = {"cell_030", "cell_034", "cell_035", "cell_055", "cell_069"}
    pruning_results, pruning_rungs, pruning_cells = [], [], []
    for name, schedule in PRUNING.items():
        stopped, active, rungs = replay_pruning(histories, schedule)
        pruning_rungs.extend(dict(schedule=name, **row) for row in rungs)
        winners = top_set(base.loc[sorted(active)], 1)
        saved = sum((BUDGET - epoch)*len(SEEDS) for epoch in stopped.values())
        pruning_results.append(dict(schedule=name, survivors=len(active), saved_epochs=saved,
                                    saved_fraction=saved/(len(histories)*BUDGET),
                                    full_top10_size=len(full_top), top10_survived=len(full_top & active),
                                    top10_recovery=len(full_top & active)/len(full_top),
                                    best_full_cell_survived=bool(top_set(base, 1) & active),
                                    winner_full_regret_pp=100*(base.max()-base.loc[sorted(winners)].min()),
                                    winners=";".join(sorted(winners)),
                                    shortlist_lost=";".join(sorted(shortlist - active))))
        for cell, epoch in sorted(stopped.items()):
            pruning_cells.append(dict(schedule=name, cell_id=cell, stop_epoch=epoch,
                                      survived=cell in active, full_mean_best=base[cell]))
    pr = pd.DataFrame(pruning_results)
    # These are screening targets from the existing ES plan, not activation criteria.
    results["screening_targets_met"] = (
        (results.saved_fraction >= .25) & (results.mean_regret_pp <= 1+EPS) &
        (results.spearman >= .95-EPS) & (results.top10_recovery >= .9-EPS))
    tables = {"policy_summary": results, "policy_repetitions": runs,
              "policy_conditions": pd.concat(condition_rows, ignore_index=True),
              "policy_subgroups": pd.DataFrame(subgroup_rows),
              "false_stops": runs[(runs.saved_epochs > 0) & (runs.regret > EPS)],
              "first_best_oracle": oracle, "pruning_summary": pr,
              "pruning_rungs": pd.DataFrame(pruning_rungs),
              "pruning_cells": pd.DataFrame(pruning_cells)}
    output.mkdir(parents=True)
    (output / "tables").mkdir()
    for name, d in tables.items():
        d.to_csv(output / "tables" / (name + ".csv"), index=False)
    display = results[["policy", "saved_fraction", "mean_regret_pp", "p95_regret_pp",
                       "max_regret_pp", "gt5pp_count", "spearman", "top10_recovery",
                       "winner_full_regret_pp", "mean_spike_delta", "screening_targets_met"]].copy()
    display["saved_pct"] = 100*display.pop("saved_fraction")
    lines = ["# R07A-W retrospective stopping and pruning replay", "",
             "> Exploratory recorded indexing; no policy activation, no new training.", "",
             "360 complete primary repetitions, 120 cells, 10,800 epochs; 12 bridges excluded.",
             "One validation split, three seeds, seed/device confounded outside bridges.", "",
             "## Repetition-level stopping", "",
             "Original checkpoint = last exact validation-accuracy maximum. Replay observes only a prefix, "
             "then selects its last maximum. Regret = full maximum minus prefix maximum; pp = percentage points. "
             "Spike delta is retained checkpoint minus original checkpoint, not a guarantee of savings. "
             "All three seeds are retained per condition; rankings use their mean best expected accuracy.", "",
             markdown_table(display), "",
             f"Noncausal first-best oracle: {oracle_summary['saved_epochs']} epochs "
             f"({100*oracle_summary['saved_fraction']:.2f}%) could be omitted with zero observed accuracy regret. "
             "Its earlier tied checkpoint can differ in activity and is not a deployable policy.", "",
             "## Synchronous configuration pruning (separate counterfactual)", "",
             "At each rung, rank by mean of all three seed prefix maxima; keep nominal top N plus all exact "
             "boundary ties. Eliminated cells never resume. Survivors run 30 epochs. "
             "Not a replay of asynchronous scheduler/TPE proposals, and not an approved HPO policy.", "",
             markdown_table(pr), "",
             "## Screening and interpretation", "",
             "Existing ES screening targets: >=25% saved epochs, <=1 pp mean regret, Spearman >=.95, "
             ">=90% tie-aware top-ten recall. Targets are descriptive and not sufficient for activation; "
             "review tail regret, severe false stops, subgroup/shortlist harm, and activity changes.", "",
             "Top-ten recall includes all exact ties at each kth boundary; both set sizes are recorded. "
             "Winner regret uses worst full accuracy among tied prefix winners. "
             "False-stop fractions are reported both over all runs and over actual early stops. "
             "A missing stopped denominator is N/A.", "",
             "No per-epoch timing or per-class vectors in the derived curve table. "
             "Saved epochs are not measured worker time or parallel makespan; "
             "macro regret is available but cannot establish class-level safety. "
             "The 30-epoch horizon cannot determine behavior in longer runs. "
             "No independent split, held-out test data, prospective validation, "
             "or verification of target semantics. Source archive validation is upstream.", "",
             "## Supporting evidence", ""]
    lines += [f"- [{name}](tables/{name}.csv)" for name in tables]
    (output / "report.md").write_text("\n".join(lines)+"\n")
    provenance = dict(engine_commit=ENGINE_REV, engine_blob=ENGINE_BLOB, policy_grid=config,
                      pruning_schedules=PRUNING, training_revision=summary["training_revision"],
                      recorded_dataset_sha256=summary["recorded_dataset_sha256"],
                      source_sha256={n: digest(source/n) for n in ("summary.json","curves.csv","repetitions.csv")},
                      script_sha256=digest(Path(__file__)), pandas=pd.__version__, numpy=np.__version__,
                      primary_repetitions=360, primary_epochs=10800, bridges_excluded=12,
                      oracle_summary=oracle_summary)
    # Undefined stop-conditional fractions are null, never non-standard JSON.
    provenance["oracle_summary"] = {k: (None if pd.isna(v) else v.item() if isinstance(v, np.generic) else v)
                                    for k, v in oracle_summary.items()}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False)+"\n")
    (output / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(output)}\n"
                                           for p in sorted(output.rglob("*")) if p.is_file()))
    return results, pr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results, pruning = run(args.analysis, args.output)
    print(results[["policy", "saved_fraction", "mean_regret_pp", "spearman", "top10_recovery"]].to_string(index=False))
    print(pruning.to_string(index=False))
    print("Report:", args.output / "report.md")


if __name__ == "__main__":
    main()
