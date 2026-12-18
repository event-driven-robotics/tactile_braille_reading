"""Operator-local follow-up of A06: class safety, timing and pruning efficiency."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_controlled_rsnn as a
import analyze_rsnn_campaign as campaign
import analyze_rsnn_campaign_stopping as es


def check(ok, message):
    if not ok:
        raise ValueError(message)


def frontier(frame, benefit, cost):
    x, y = frame[benefit].to_numpy(), frame[cost].to_numpy()
    dominates = ((x[None, :] >= x[:, None]) & (y[None, :] <= y[:, None]) &
                 ((x[None, :] > x[:, None]) | (y[None, :] < y[:, None])))
    return set(frame.index[~dominates.any(axis=1)])


def protected_keep(scores, keep):
    """Retain the entire prefix mean-accuracy/spike frontier, then fill by accuracy.

    Cap is nominal: a large frontier or exact cutoff tie may exceed it.
    No future values or full-budget ranks are used.
    """
    retained = frontier(scores, "accuracy", "spikes")
    remaining = scores.loc[~scores.index.isin(retained), "accuracy"]
    slots = min(max(keep - len(retained), 0), len(remaining))
    if slots:
        retained |= es.top_set(remaining, slots)
    return retained


def load_replay(path, source):
    prov = json.loads((path / "provenance.json").read_text())
    check(prov["engine_commit"] == es.ENGINE_REV and prov["engine_blob"] == es.ENGINE_BLOB,
          "Replay engine mismatch")
    check(set(prov["source_sha256"]) == {"summary.json", "curves.csv", "repetitions.csv"},
          "Replay source manifest mismatch")
    for n, digest in prov["source_sha256"].items():
        check(es.digest(source/n) == digest, "Replay source mismatch: " + n)
    manifest = {}
    for line in (path/"SHA256SUMS").read_text().splitlines():
        digest, n = line.split("  ", 1)
        p = (path/n).resolve()
        check(path in p.parents and p.is_file() and n not in manifest, "Invalid manifest entry")
        check(es.digest(p) == digest, "Replay checksum mismatch: " + n)
        manifest[n] = digest
    required = {"provenance.json", "tables/policy_repetitions.csv", "tables/pruning_cells.csv"}
    check(required <= set(manifest), "Incomplete replay manifest")
    runs = pd.read_csv(path/"tables/policy_repetitions.csv", float_precision="round_trip")
    check(len(runs) == 6840 and runs.policy.nunique() == 19 and
          not runs.duplicated(["policy", *es.KEY]).any(), "Replay policy coverage")
    prune = pd.read_csv(path/"tables/pruning_cells.csv", float_precision="round_trip")
    check(len(prune) == 360 and not prune.duplicated(["schedule", "cell_id"]).any() and
          set(prune.schedule) == set(es.PRUNING), "Pruning coverage")
    return prov, runs, prune


def load_local_epochs(root, summary, histories):
    """Read only local verified aggregates; no sample companion payload or test fields."""
    inventory = json.loads((root/"inventory.json").read_text())
    paths = campaign.stage_paths(inventory, root)
    epochs, seen, identities, hashes = {}, set(), set(), {}
    for name, (archive, _) in paths.items():
        check(es.digest(archive) == summary["stages"][name]["aggregate_sha256"],
              "Archive no longer matches derived analysis: " + name)
        report, _, _, _, _ = a.analyze(archive)
        manifest, plan, conditions, _, rows, issues = a.load_archive(archive)
        campaign.validate_stage(name, manifest, plan, conditions, rows)
        check(report["complete_grid"] and not issues, "Incomplete stage")
        hashes[name] = es.digest(archive)
        for raw in rows:
            check(raw["epoch_id"] not in seen, "Duplicate canonical epoch")
            seen.add(raw["epoch_id"])
            identities.add((raw["split_fingerprint"], raw["dataset_identifier"]))
            if campaign.role(name, raw["seed"]) != "primary":
                continue
            key = (campaign.cell_id(campaign.cell(raw)), raw["seed"], raw["epoch"])
            check(key not in epochs, "Duplicate primary epoch")
            d = histories[key[:2]].iloc[key[2]-1]
            check(d.stage == name and d.trial_id == raw["trial_id"] and
                  np.isclose(d[es.ACC], a.exact_value(raw, es.ACC), rtol=0, atol=1e-12) and
                  np.isclose(d[es.SPIKES], a.spike_totals(raw, plan["fixed_parameters"])[es.SPIKES],
                             rtol=0, atol=1e-9), "Derived/archive disagreement")
            values = a.exact_value(raw, "validation_accuracy_expected_per_class")
            check(isinstance(values, list) and len(values) == 6 and
                  all(a.number(v) and 0 <= v <= 1 for v in values), "Invalid recorded class accuracy")
            seconds = a.exact_value(raw, "timing_epoch_seconds")
            measured = raw.get("timing_source") == "measured_epoch" and a.number(seconds) and seconds >= 0
            epochs[key] = (np.array(values), float(seconds) if measured else np.nan)
    check(len(seen) == 11160 and len(epochs) == 10800 and len(identities) == 1, "Archive coverage")
    return epochs, hashes


def prefix_scores(histories, cells, epoch):
    rows = []
    for cell in sorted(cells):
        acc, spikes = [], []
        for seed in es.SEEDS:
            d = histories[cell, seed].iloc[:epoch]
            _, ix = es.best_indices(d[es.ACC].to_numpy())
            acc.append(d.iloc[ix][es.ACC])
            spikes.append(d.iloc[ix][es.SPIKES])
        rows.append(dict(cell_id=cell, accuracy=np.mean(acc), spikes=np.mean(spikes),
                         worst_seed=min(acc)))
    return pd.DataFrame(rows).set_index("cell_id")


def prune_protected(histories, schedule):
    active = {cell for cell, _ in histories}
    stops = dict.fromkeys(active, 30)
    for epoch, keep in schedule:
        selected = protected_keep(prefix_scores(histories, active, epoch), keep)
        for cell in active - selected:
            stops[cell] = epoch
        active = selected
    return stops, active


def run(root, replay, output):
    root, replay, output = (Path(p).resolve() for p in (root, replay, output))
    source = root/"analysis"
    check(not output.exists() and output != root and root not in output.parents
          or not output.exists() and output.parent == root,
          "Output must be new and outside source or a direct campaign child")
    check(output != replay and replay not in output.parents and output != source and source not in output.parents,
          "Output must be outside inputs")
    prov, runs, prune = load_replay(replay, source)
    _, histories, summary = es.read_campaign(source)
    epochs, hashes = load_local_epochs(root, summary, histories)
    times = {key: np.array([epochs[(*key, i)][1] for i in range(1,31)]) for key in histories}
    check(set(runs[es.KEY].itertuples(index=False, name=None)) == set(histories), "Replay keys")
    engine = es.load_engine()
    policy_map = dict(es.policies(engine))
    check(set(runs.policy) == set(policy_map) and prov["policy_grid"] ==
          {n: dict(vars(p)) for n,p in policy_map.items()}, "Replay policy config mismatch")
    observations = {key: es.observations(engine, d) for key,d in histories.items()}
    class_rows, timing_rows = [], []
    for row in runs.itertuples(index=False):
        key = (row.cell_id, row.seed)
        d = histories[key]
        stop, reason = engine.replay(observations[key], policy_map[row.policy], 6,
                                      score_type="output_spike_count", metric="expected_accuracy")
        check(stop == row.stop_epoch and reason == row.reason, "Replay stop/reason mismatch")
        expected = es.compare_prefix(d, stop, reason, row.policy)
        check(all(np.isclose(getattr(row, n), expected[n], rtol=0, atol=1e-9)
                  for n in ("retained_epoch", "full_selected_epoch", "regret", "spike_delta")),
              "Replay outcome mismatch")
        x = epochs[(*key, row.retained_epoch)][0]
        y = epochs[(*key, row.full_selected_epoch)][0]
        for label, old, new in zip("GHIJKL", y, x):
            class_rows.append(dict(policy=row.policy, cell_id=row.cell_id, seed=row.seed,
                                   recorded_class=label, full_accuracy=old, retained_accuracy=new,
                                   regret_pp=100*(old-new)))
        t = times[key]
        skipped = t[stop:]
        timing_rows.append(dict(policy=row.policy, cell_id=row.cell_id, seed=row.seed,
                                measured_epochs=int(np.isfinite(t).sum()),
                                measured_skipped_epochs=int(np.isfinite(skipped).sum()),
                                planned_skipped_epochs=len(skipped),
                                measured_epoch_seconds=np.nansum(t),
                                measured_skipped_seconds=np.nansum(skipped)))
    classes, timing = pd.DataFrame(class_rows), pd.DataFrame(timing_rows)
    cs = classes.groupby(["policy", "recorded_class"]).regret_pp.agg(
        mean_regret_pp="mean", max_regret_pp="max", p95_regret_pp=lambda x:x.quantile(.95),
        count_gt5pp=lambda x:int((x>5+1e-9).sum())).reset_index()
    worst = classes.groupby(["policy", "cell_id", "seed"]).regret_pp.max().reset_index()
    cw = worst.groupby("policy").regret_pp.agg(
        mean_worst_class_regret_pp="mean", max_class_regret_pp="max",
        repetitions_any_class_gt5pp=lambda x:int((x>5+1e-9).sum())).reset_index()
    ts = timing.groupby("policy").sum(numeric_only=True).drop(columns="seed").reset_index()
    ts["measured_epoch_core_saved_fraction"] = (
        ts.measured_skipped_seconds / ts.measured_epoch_seconds.replace(0, np.nan))
    full = prefix_scores(histories, {cell for cell,_ in histories},30)
    final = pd.DataFrame([dict(cell_id=cell,accuracy=np.mean([histories[cell,s].iloc[-1][es.ACC] for s in es.SEEDS]),
                               spikes=np.mean([histories[cell,s].iloc[-1][es.SPIKES] for s in es.SEEDS]),
                               worst_seed=min(histories[cell,s].iloc[-1][es.ACC] for s in es.SEEDS))
                          for cell in full.index]).set_index("cell_id")
    fronts = {(phase, benefit): frontier(frame, benefit, "spikes")
              for phase,frame in (("selected",full),("final",final)) for benefit in ("accuracy","worst_seed")}
    full_top = es.top_set(full.accuracy,10)
    detail, results = [], []
    for name,schedule in es.PRUNING.items():
        baseline, active, _ = es.replay_pruning(histories,schedule)
        stored = prune[prune.schedule==name].set_index("cell_id")
        check(set(stored.index) == set(baseline) and all(stored.loc[c,"stop_epoch"]==e for c,e in baseline.items()),
              "Stored pruning schedule mismatch")
        for rule, stops, survivors in (("accuracy",baseline,active),
                                       ("protect_prefix_frontier",*prune_protected(histories,schedule))):
            skipped = [times[c,s][e:] for c,e in stops.items() for s in es.SEEDS]
            total = sum(np.nansum(t) for t in times.values())
            saved = sum(np.nansum(t) for t in skipped)
            row = dict(schedule=name, rule=rule, survivors=len(survivors),
                       saved_epochs=sum((30-e)*3 for e in stops.values()),
                       top10_survived=len(full_top & survivors),
                       top10_size=len(full_top),
                       winner_regret_pp=100*(full.accuracy.max()-full.loc[sorted(survivors),"accuracy"].max()),
                       measured_skipped_seconds=saved, measured_skipped_epochs=sum(np.isfinite(t).sum() for t in skipped),
                       measured_epoch_core_saved_fraction=saved/total if total else np.nan)
            for (phase,benefit), f in fronts.items():
                stem=phase+"_"+benefit
                row[stem+"_frontier_size"]=len(f)
                row[stem+"_frontier_survived"]=len(f & survivors)
                row[stem+"_frontier_lost"]=";".join(sorted(f-survivors))
            results.append(row)
            detail.extend(dict(schedule=name,rule=rule,cell_id=c,stop_epoch=e,survived=c in survivors)
                          for c,e in sorted(stops.items()))
    ps = pd.DataFrame(results)
    tables = {"class_regret":cs, "worst_class_regret":cw, "class_regret_repetitions":classes,
              "timing_summary":ts, "pruning_efficiency":ps, "pruning_details":pd.DataFrame(detail)}
    output.mkdir(parents=True)
    (output/"tables").mkdir()
    for name,d in tables.items():
        d.to_csv(output/"tables"/(name+".csv"),index=False)
    lines = ["# A06 follow-up: class safety, recorded time and efficiency-aware pruning","",
             "> Exploratory recorded indexing, not policy activation. No training.","",
             "Local aggregate archives rechecked against derived source hashes and all replay decisions reproduced with the pinned engine.",
             "Primary 360 repetitions/10,800 epochs; bridges excluded. No sample IDs, raw trajectories or test data in output.","",
             "## Recorded class regret","",
             "Positive regret is deterioration from full selected to retained checkpoint. Recorded labels are not semantically verified. Worst-class regret is the maximum per repetition; not a new selection rule.","",
             es.markdown_table(cw),"","## Measured epoch-core timing","",
             "Sum only measured_epoch host durations, not GPU kernel time or makespan. Missing durations are excluded, not imputed. Compare coverage with planned skipped epochs; fraction is over measured epoch-core time only.","",
             es.markdown_table(ts),"","## Pruning tradeoffs","",
             "Accuracy baseline and prefix-frontier protection use the same three schedules. Protection keeps all nondominated prefix mean-best accuracy/mean spikes points (latest tied checkpoint), then fills by accuracy. Nominal cap can be exceeded by frontier size or boundary ties. No future information is used; final/selected frontiers are evaluated retrospectively only.","",
             es.markdown_table(ps),"",
             "No independent validation, 30-epoch horizon, seed/device confounded, unresolved indexing. No deployment tolerance or pruning policy approved.","",
             "## Evidence tables",""]
    lines += [f"- [{n}](tables/{n}.csv)" for n in tables]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    provenance = dict(source_sha256=prov["source_sha256"], replay_manifest_sha256=es.digest(replay/"SHA256SUMS"),
                      original_aggregate_sha256=hashes, engine_commit=es.ENGINE_REV,
                      engine_blob=es.ENGINE_BLOB, script_sha256=es.digest(Path(__file__)),
                      pruning_schedules=es.PRUNING, measured_epoch_count=sum(np.isfinite(t).sum() for t in times.values()))
    provenance["measured_epoch_count"]=int(provenance["measured_epoch_count"])
    (output/"provenance.json").write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n")
    (output/"SHA256SUMS").write_text("".join(f"{es.digest(p)}  {p.relative_to(output)}\n"
                                           for p in sorted(output.rglob("*")) if p.is_file()))
    print(output/"report.md")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign-dir",type=Path,required=True)
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run(args.campaign_dir,args.replay,args.output)
