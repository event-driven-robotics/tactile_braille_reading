"""Export and analyze validation sample histories beside a complete controlled ZIP.

The aggregate research ZIP remains unchanged. This companion format is opt-in,
validation only, and deliberately refuses incomplete grids or missing samples.
No PyTorch, training, raw tactile signals, or held-out test data are needed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import re
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_controlled_rsnn as aggregate

FIELDS = {"sample_schema_version", "split", "split_fingerprint", "dataset_identifier",
          "class_labels", "repetition", "seed", "repository_commit", "score_type",
          "sample_ids", "targets", "epoch", "scores", "expected_correctness",
          "margin", "nll", "hidden_spikes_mean"}
FIELDS_V2 = FIELDS | {"sample_id_kind", "preprocessing_identifier", "classification_window_steps"}
IDENTITY = {"experiment_id", "trial_id", "epoch_id", "repetition_id"}


def record_fields(record):
    version = record.get("sample_schema_version")
    require(type(version) is int and version in (1, 2), "Unknown validation sample schema")
    return FIELDS if version == 1 else FIELDS_V2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_aggregate(path):
    report, reps, *_ = aggregate.analyze(path)
    manifest, plan, _, _, rows, _ = aggregate.load_archive(path)
    require(report["complete_grid"] and plan["fixed_parameters"].get("validation_samples") is True,
            "Expected complete opt-in validation-sample grid")
    require(plan["fixed_parameters"].get("eprop") is False,
            "Companion analysis currently supports controlled BPTT grids only")
    return manifest, {r["epoch_id"]: r for r in rows}, reps


def validate_record(record, row):
    eid = row["epoch_id"]
    require(set(record) == record_fields(record) | IDENTITY, f"Unexpected sample record fields: {eid}")
    require(record["split"] == "validation" and record["score_type"] == "output_spike_count",
            f"Sample semantics mismatch (offline analysis supports BPTT spike counts only): {eid}")
    if record["sample_schema_version"] == 2:
        require(record["sample_id_kind"] == "encoded_source_row"
                and isinstance(record["dataset_identifier"], str)
                and re.fullmatch(r"sha256:[0-9a-f]{64}", record["dataset_identifier"])
                and isinstance(record["preprocessing_identifier"], str)
                and re.fullmatch(r"[0-9a-f]{64}", record["preprocessing_identifier"])
                and isinstance(record["split_fingerprint"], str)
                and re.fullmatch(r"ordered-source-membership-v2:[0-9a-f]{64}", record["split_fingerprint"]),
                f"Invalid v2 sample identity: {eid}")
        for key in ("preprocessing_identifier", "classification_window_steps"):
            require(record[key] == row.get(key), f"Sample identity/metadata mismatch: {eid}/{key}")
        require(type(record["classification_window_steps"]) is int and record["classification_window_steps"] >= 0,
                f"Invalid classification window: {eid}")
    for key in ("experiment_id", "trial_id", "epoch_id", "repetition_id", "repetition", "epoch",
                "seed", "repository_commit", "split_fingerprint", "dataset_identifier",
                "class_labels", "score_type"):
        require(record[key] == row.get(key), f"Sample identity/metadata mismatch: {eid}/{key}")
    require(isinstance(record["split_fingerprint"], str) and record["split_fingerprint"],
            f"Missing split identity: {eid}")
    labels, ids, targets = record["class_labels"], record["sample_ids"], record["targets"]
    n, c = len(ids), len(labels)
    require(n > 0 and len(targets) == n and len(set(ids)) == n
            and all(type(i) is int and i >= 0 for i in ids)
            and all(type(t) is int and 0 <= t < c for t in targets),
            f"Invalid sample IDs or targets: {eid}")
    scores = np.asarray(record["scores"], dtype=np.float64)
    expected, margin, nll, hidden = (np.asarray(record[k], dtype=np.float64) for k in
                                      ("expected_correctness", "margin", "nll", "hidden_spikes_mean"))
    require(scores.shape == (n, c) and all(a.shape == (n,) for a in (expected, margin, nll, hidden))
            and all(np.isfinite(a).all() for a in (scores, expected, margin, nll, hidden)),
            f"Invalid sample dimensions or non-finite values: {eid}")
    require((scores >= 0).all() and (scores == np.floor(scores)).all()
            and (hidden >= 0).all() and (nll >= 0).all(), f"Invalid count or loss: {eid}")
    y = np.asarray(targets)
    winners = scores == scores.max(1, keepdims=True)
    probability = winners / winners.sum(1, keepdims=True)
    correct = scores[np.arange(n), y]
    competitors = scores.copy()
    competitors[np.arange(n), y] = -np.inf
    computed_margin = correct - competitors.max(1)
    require(np.allclose(expected, probability[np.arange(n), y], rtol=0, atol=1e-12)
            and np.allclose(margin, computed_margin, rtol=1e-3, atol=1e-6)
            and np.array_equal(np.sign(margin), np.sign(computed_margin)),
            f"Sample expected correctness or margin disagrees with scores: {eid}")
    # Recompute NLL in stable float64, allowing low-precision original score arithmetic.
    shifted = scores - scores.max(1, keepdims=True)
    computed_nll = np.log(np.exp(shifted).sum(1)) - shifted[np.arange(n), y]
    require(np.allclose(nll, computed_nll, rtol=5e-3, atol=5e-3),
            f"Sample NLL disagrees with scores: {eid}")
    counts = np.bincount(y, minlength=c).tolist()
    require(counts == aggregate.exact_value(row, "validation_class_sample_count"),
            f"Sample class counts mismatch: {eid}")
    class_acc = aggregate.exact_value(row, "validation_accuracy_expected_per_class")
    for j in range(c):
        require((counts[j] == 0 and class_acc[j] is None) or
                (counts[j] > 0 and np.isclose(expected[y == j].mean(), class_acc[j], rtol=0, atol=1e-12)),
                f"Sample class accuracy mismatch: {eid}/{j}")
    for key, value in {
        "acc_validation": expected.mean(),
        "validation_accuracy_expected": expected.mean(),
        "validation_margin_mean": margin.mean(),
        "validation_tie_fraction": (winners.sum(1) > 1).mean(),
        "validation_output_silent_fraction": (scores == 0).all(1).mean(),
        "loss_validation_classification": nll.mean(),
        "validation_hidden_spikes_mean": hidden.mean(),
    }.items():
        stored = aggregate.exact_value(row, key)
        require(aggregate.number(stored) and np.isclose(value, stored, rtol=1e-12, atol=1e-12),
                f"Sample aggregate mismatch: {eid}/{key}")
    return probability


def validate_records(records, rows):
    seen, memberships = set(), {}
    version_set = {r.get('sample_schema_version') for r in records}
    require(len(version_set) == 1, 'Mixed or missing sample schema versions')
    scope_by_repetition = {}
    for record in records:
        eid = record["epoch_id"]
        require(eid in rows and eid not in seen, f"Missing/duplicate aggregate identity: {eid}")
        validate_record(record, rows[eid])
        seen.add(eid)
        membership = dict(zip(record["sample_ids"], record["targets"]))
        split = record["split_fingerprint"]
        if record["sample_schema_version"] == 2:
            scope = (record["dataset_identifier"], record["preprocessing_identifier"], split)
            rid = record["repetition_id"]
            require(scope_by_repetition.setdefault(rid, scope) == scope,
                    f"Sample identity changed within repetition: {eid}")
            # Include order: exchanging rows with identical targets is not benign.
            membership = tuple(zip(record["sample_ids"], record["targets"]))
            split = scope
        if split in memberships:
            require(membership == memberships[split], f"Sample membership/labels changed: {eid}")
        else:
            memberships[split] = membership
    require(seen == set(rows), "Incomplete sample epoch coverage")
    return memberships


def collect_records(run, manifest, rows):
    groups = defaultdict(list)
    for row in rows.values():
        groups[(row["trial_id"], row["repetition"])].append(row)
    result = []
    for (trial, repetition), curve in sorted(groups.items()):
        require(Path(trial).name == trial and trial not in (".", ".."), "Unsafe trial identity")
        path = run / trial / f"validation_samples_rep_{repetition:03d}.jsonl"
        require(run in path.resolve().parents, "Sample journal outside source directory")
        data = path.read_bytes()
        require(data.endswith(b"\n"), f"Incomplete sample journal: {path.name}")
        samples = [aggregate.strict_json(line) for line in data.splitlines()]
        curve.sort(key=lambda r:r["epoch"])
        require(len(samples) == len(curve), f"Sample epoch count mismatch: {trial}/{repetition}")
        for sample, row in zip(samples, curve):
            require(set(sample) == record_fields(sample), "Unexpected local sample journal fields")
            result.append({**sample, **{k: row[k] for k in IDENTITY}})
    return result


def export_samples(run, research, output):
    run, research, output = run.resolve(), research.resolve(), output.resolve()
    require(run not in output.parents and output != run, "Export must be outside source experiment")
    if output.exists():
        raise FileExistsError(output)
    manifest, rows, _ = read_aggregate(research)
    require(run.name == manifest["experiment_id"], "Source experiment identity mismatch")
    records = collect_records(run, manifest, rows)
    validate_records(records, rows)
    payload = "".join(json.dumps(r, allow_nan=False, separators=(",", ":"))+"\n" for r in records).encode()
    companion = {"sample_export_schema_version": records[0]["sample_schema_version"], "experiment_id": run.name,
                 "aggregate_archive_sha256": digest(research.read_bytes()),
                 "observed_epochs": len(records), "observed_samples": sum(len(r["sample_ids"]) for r in records),
                 "sha256": {"validation_samples.jsonl": digest(payload)}}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(companion, indent=2, allow_nan=False))
        z.writestr("validation_samples.jsonl", payload)
    return companion


def read_samples(research, companion):
    manifest, rows, reps = read_aggregate(research)
    with zipfile.ZipFile(companion) as z:
        require(sorted(z.namelist()) == ["manifest.json", "validation_samples.jsonl"],
                "Unexpected or duplicate companion members")
        header = aggregate.strict_json(z.read("manifest.json"))
        payload = z.read("validation_samples.jsonl")
    require(type(header["sample_export_schema_version"]) is int and header["sample_export_schema_version"] in (1, 2)
            and header["experiment_id"] == manifest["experiment_id"]
            and header["aggregate_archive_sha256"] == digest(research.read_bytes())
            and header["sha256"] == {"validation_samples.jsonl": digest(payload)},
            "Companion archive checksum or identity mismatch")
    records = [aggregate.strict_json(line) for line in payload.splitlines()]
    require(all(r.get("sample_schema_version") == header["sample_export_schema_version"] for r in records),
            "Companion manifest and sample schema differ")
    require(header["observed_epochs"] == len(records)
            and header["observed_samples"] == sum(len(r["sample_ids"]) for r in records),
            "Companion observation counts mismatch")
    validate_records(records, rows)
    return header, records, reps


def analyze_samples(research, companion, output):
    header, records, reps = read_samples(research, companion)
    chosen = {r["repetition_id"]: (r["selected_epoch"], r["budget"]) for r in reps}
    _, plan, _, _, epoch_rows, _ = aggregate.load_archive(research)
    epoch_index = {row["epoch_id"]: row for row in epoch_rows}
    factors = {r["repetition_id"]: {k:r.get(k) for k in ("learning_rate","reg_spikes","reg_neurons")} for r in reps}
    curves, phase_rows, confusions, spike_stats = defaultdict(list), [], [], []
    scope_fields = (("dataset_identifier", "preprocessing_identifier", "sample_id_kind")
                    if header["sample_export_schema_version"] == 2 else ())
    for r in records:
        scores = np.asarray(r["scores"])
        winners = scores == scores.max(1, keepdims=True)
        probabilities = winners / winners.sum(1, keepdims=True)
        base = {**{k:r[k] for k in ("trial_id", "repetition_id", "seed", "split_fingerprint")},
                **factors[r["repetition_id"]], **{k:r[k] for k in scope_fields}}
        epoch_row = epoch_index[r["epoch_id"]]
        totals = aggregate.spike_totals(epoch_row, plan["fixed_parameters"])
        emitted = None
        if totals["validation_emitted_spikes_total_mean"] is not None:
            hidden = np.asarray(r["hidden_spikes_mean"]) * epoch_row.get("nb_hidden",plan["fixed_parameters"].get("nb_hidden"))
            output_spikes = scores.sum(1)
            emitted = hidden + output_spikes
            for values, key in zip((hidden, output_spikes, emitted),aggregate.SPIKE_FIELDS):
                require(np.isclose(values.mean(), totals[key], rtol=1e-12, atol=1e-12),
                        f"Sample spike total mismatch: {r['epoch_id']}/{key}")
        labels = r["class_labels"]
        selected, final = chosen[r["repetition_id"]]
        phases = [phase for phase, epoch in (("selected", selected), ("final", final)) if r["epoch"] == epoch]
        for i, sample_id in enumerate(r["sample_ids"]):
            y = r["targets"][i]
            vals = {k:r[k][i] for k in ("expected_correctness", "margin", "nll", "hidden_spikes_mean")}
            row = {**base, "sample_id": sample_id, "true_class": labels[y], "epoch":r["epoch"],
                   "tie_count": int(winners[i].sum()), **vals}
            if emitted is not None:
                row.update(hidden_spikes_total=float(hidden[i]), output_spikes_total=float(output_spikes[i]),
                           emitted_spikes_total=float(emitted[i]))
            curves[(r["repetition_id"], sample_id)].append(row)
            for phase in phases:
                phase_rows.append({**row, "phase":phase, "max_tied_classes":
                                   [labels[j] for j in np.flatnonzero(winners[i])],
                                   "scores":r["scores"][i]})
        for phase in phases:
            if emitted is not None:
                y = np.asarray(r["targets"])
                expected = np.asarray(r["expected_correctness"])
                partitions = [("all","all",np.ones(len(y),dtype=bool))]
                partitions += [("class", label, y==j) for j,label in enumerate(labels)]
                partitions += [("correctness","unique_correct",expected==1),
                               ("correctness","zero_correctness",expected==0),
                               ("correctness","fractional_correctness",(expected>0)&(expected<1))]
                for group, label, mask in partitions:
                    if not mask.any():
                        continue
                    spike_stats.append({**base,"phase":phase,"group":group,"label":label,"n":int(mask.sum()),
                                        "accuracy_expected":float(expected[mask].mean()),
                                        "hidden_spikes_mean":float(hidden[mask].mean()),
                                        "output_spikes_mean":float(output_spikes[mask].mean()),
                                        "emitted_spikes_mean":float(emitted[mask].mean()),
                                        **{f"emitted_spikes_p{p}":float(np.percentile(emitted[mask],p)) for p in (50,90,95)}})
            for j, label in enumerate(labels):
                mask = np.asarray(r["targets"]) == j
                for k, predicted in enumerate(labels):
                    mass = float(probabilities[mask,k].sum())
                    confusions.append({**base,"phase":phase,"true_class":label,"predicted_class":predicted,
                                       "class_count":int(mask.sum()),"expected_count":mass,
                                       "expected_fraction":mass/int(mask.sum()) if mask.any() else None})
    persistence = []
    for curve in curves.values():
        curve.sort(key=lambda r:r["epoch"])
        first = curve[0]
        acc = np.asarray([r["expected_correctness"] for r in curve])
        margins = np.asarray([r["margin"] for r in curve])
        persistence.append({**{k:first[k] for k in ("trial_id","repetition_id","seed","split_fingerprint",
                                                     "sample_id","true_class",*scope_fields)},
                            "epochs":len(curve),"mean_expected_correctness":float(acc.mean()),
                            "zero_expected_correctness_fraction":float((acc==0).mean()),
                            "unique_correct_fraction":float((acc==1).mean()),
                            "mean_margin":float(margins.mean()),"min_margin":float(margins.min()),
                            "first_unique_correct_epoch":next((r["epoch"] for r in curve if r["expected_correctness"]==1),None),
                            "final_expected_correctness":float(acc[-1])})
    # Compare persistent difficult examples across paired initialization seeds,
    # never pooling different dataset/split identities or selected/final phases.
    groups = defaultdict(list)
    for row in phase_rows:
        key = tuple(row[k] for k in ("trial_id","split_fingerprint","sample_id","true_class","phase",*scope_fields))
        groups[key].append(row)
    across_seeds = []
    for key, items in sorted(groups.items()):
        seeds = [r["seed"] for r in items]
        require(len(set(seeds)) == len(seeds), "Duplicate seed in sample phase")
        acc = [r["expected_correctness"] for r in items]
        margins = [r["margin"] for r in items]
        across_seeds.append({
            **dict(zip(("trial_id","split_fingerprint","sample_id","true_class","phase",*scope_fields),key)),
            "seeds": sorted(seeds), "seed_count":len(seeds),
            "mean_expected_correctness":float(np.mean(acc)),
            "zero_correctness_seed_count":sum(a==0 for a in acc),
            "unique_correct_seed_count":sum(a==1 for a in acc),
            "mean_margin":float(np.mean(margins)), "min_margin":float(np.min(margins)),
            "mean_nll":float(np.mean([r["nll"] for r in items])),
        })
    output.mkdir(parents=True, exist_ok=False)
    for name, items in (("sample_persistence",persistence), ("sample_selected_final",phase_rows),
                        ("expected_confusion",confusions), ("sample_across_seeds",across_seeds),
                        ("sample_spike_summary",spike_stats)):
        aggregate.write_csv(output/(name+".csv"), items)
    report = {**header, "sample_repetition_count":len(persistence),
              "phase_sample_count":len(phase_rows), "across_seed_sample_count":len(across_seeds), "spike_summary_count":len(spike_stats),
              "notes":["Expected confusion assigns 1/k mass to every exact maximum winner; not sampled predictions.",
                       ("Sample identity is encoded source row plus dataset, preprocessing and split; do not pool across identities."
                        if scope_fields else "Sample identity is split fingerprint plus filtered index; do not compare across different splits."),
                       "Persistence summarizes epochs within a repetition, not independent observations.",
                       "Total emitted spike counts require explicit full-window BPTT metadata; unavailable totals are omitted.",
                       "Validation only; no new stop policy or test selection."]}
    (output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    export = sub.add_parser("export")
    export.add_argument("run",type=Path)
    export.add_argument("research",type=Path)
    export.add_argument("--output",type=Path,required=True)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("research",type=Path)
    analyze.add_argument("companion",type=Path)
    analyze.add_argument("--output",type=Path,required=True)
    args = p.parse_args(argv)
    result = (export_samples(args.run,args.research,args.output) if args.action=="export" else
              analyze_samples(args.research,args.companion,args.output))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
