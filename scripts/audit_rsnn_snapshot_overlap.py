"""E02: local audit of genuine overlapping schema-v1 export snapshots.

No raw records, source paths, sample IDs or test fields in the evidence bundle.
Uses the pinned early-stopping reader and audits its reconciliation invariants.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from audit_rsnn_consumer import verify_checkout, READER_BLOB
from analyze_rsnn_campaign_stopping import ENGINE_REV, digest

EXACT = {"npz", "journal"}
PRIORITY = {"unavailable": 0, "log_rounded": 1, "journal": 2, "npz": 3}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_reader(checkout):
    verify_checkout(checkout)
    path = checkout / "scripts/research_export_reader.py"
    raw = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    require(blob == READER_BLOB, "Reader working-tree blob mismatch")
    spec = importlib.util.spec_from_file_location("_rsnn_pinned_reader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reconciliation(snapshots, merged, metrics):
    """Check independent union and source priority from normalized input rows."""
    by_epoch = defaultdict(list)
    for _, _, _, _, epochs, _ in snapshots:
        for eid, row in epochs.items():
            by_epoch[eid].append(row)
    received = {}
    mismatches = Counter()
    checks = Counter()
    stats = Counter()
    conflict_reps = set()
    producer_rejected = set()
    def check(name, ok):
        checks[name] += 1
        if not ok:
            mismatches[name] += 1
    for rid, rows in merged["groups"].items():
        for row in rows:
            check("unique_merged_epoch", row["epoch_id"] not in received)
            check("merged_repetition_identity", row["repetition_id"] == rid)
            received[row["epoch_id"]] = row
    check("epoch_union", set(received) == set(by_epoch))
    for _, _, _, reps, epochs, warnings in snapshots:
        local = defaultdict(list)
        for row in epochs.values():
            local[row["repetition_id"]].append(row)
            if row.get("exact_conflict"):
                conflict_reps.add(row["repetition_id"])
        if any("duplicate journal epoch" in str(w).lower() for w in warnings):
            producer_rejected.update(reps)
        for rid, rep in reps.items():
            budget = rep.get("planned_epochs")
            rows = local[rid]
            exact = (type(budget) is int and budget > 0 and
                     sorted(r["epoch"] for r in rows) == list(range(1, budget+1)) and
                     all(r.get("acc_validation") is not None and
                         r.get("metric_sources",{}).get("acc_validation") in EXACT for r in rows))
            if exact and not rep.get("exact_full_budget"):
                producer_rejected.add(rid)
    for eid, rows in by_epoch.items():
        stats["unique_input_epochs"] += 1
        stats["input_epoch_occurrences"] += len(rows)
        if len(rows) > 1:
            stats["overlapping_epochs"] += 1
        if eid not in received:
            continue
        out = received[eid]
        check("canonical_identity", all(out.get(k)==rows[0].get(k)
              for k in ("epoch_id","repetition_id","trial_id","epoch","experiment_id","repetition")))
        for key in metrics:
            candidates = [(r.get("metric_sources",{}).get(key,"unavailable"),r[key])
                          for r in rows if r.get(key) is not None]
            if not candidates:
                check("missing_not_imputed",out.get(key) is None)
                continue
            best = max(PRIORITY[s] for s,_ in candidates)
            top = [(s,v) for s,v in candidates if PRIORITY[s]==best]
            exact = [v for s,v in candidates if s in EXACT]
            conflict = bool(exact and any(v!=exact[0] for v in exact[1:]))
            if conflict:
                conflict_reps.add(rows[0]["repetition_id"])
                stats["conflicting_exact_fields"] += 1
            if len(rows)>1 and any(s=="log_rounded" for s,_ in candidates) and best>=2:
                stats["rounded_to_exact_fields"] += 1
            if len(rows)>1 and any(r.get(key) is None for r in rows):
                stats["missing_to_available_fields"] += 1
            check("source_priority",PRIORITY.get(out.get("metric_sources",{}).get(key,"unavailable"),-1)==best)
            check("value_from_top_priority",any(out.get(key)==v for _,v in top))
            if key=="timing_epoch_seconds":
                check("timing_provenance",out.get("timing_source")==
                      ("measured_epoch" if best>=2 else "log_interval"))
    for rid in conflict_reps | producer_rejected:
        rep = merged["repetitions"].get(rid,{})
        check("conflict_quarantined",not rep.get("exact_full_budget") and bool(rep.get("exact_conflicts")))
    stats["conflict_repetitions"] = len(conflict_reps)
    stats["producer_rejection_repetitions"] = len(producer_rejected)
    for rid, rep in merged["repetitions"].items():
        rows = merged["groups"].get(rid,[])
        budget = rep.get("planned_epochs")
        exact = (type(budget) is int and budget>0 and
                 [r["epoch"] for r in rows] == list(range(1,budget+1)) and
                 all(r.get("acc_validation") is not None and
                     r.get("metric_sources",{}).get("acc_validation") in EXACT for r in rows))
        # Additional provenance conflicts detected by the consumer also exclude a run.
        check("eligibility_invariant",rep.get("exact_full_budget") ==
              bool(exact and not rep.get("exact_conflicts")))
    return dict(counts=dict(stats), checks=dict(checks), mismatches=dict(mismatches),
                merged_epochs=len(received), merged_repetitions=len(merged["repetitions"]),
                eligible_repetitions=sum(bool(r.get("exact_full_budget")) for r in merged["repetitions"].values()),
                consumer_issues=len(merged["issues"]))


def run(paths, checkout, output):
    paths = [Path(p).resolve() for p in paths]
    output = Path(output).resolve()
    require(len(paths)>=2 and len(set(paths))==len(paths),"Provide at least two distinct snapshot paths")
    require(not output.exists() and all(output!=p and p not in output.parents for p in paths),
            "Use a new output directory outside input archives")
    require(all(p.is_file() for p in paths),"Snapshot path missing")
    hashes = [digest(p) for p in paths]
    require(len(set(hashes))==len(hashes),"Identical archive bytes are E01, not genuine snapshot overlap")
    reader = load_reader(Path(checkout).resolve())
    snapshots = [reader.read_archive(p) for p in paths]
    scopes = {(s[0]["experiment_id"],s[0]["kind"]) for s in snapshots}
    require(len(scopes)==1,"Provide only snapshots of the same experiment and export scope")
    sets = [set(s[4]) for s in snapshots]
    require(sum(map(len,sets))>len(set.union(*sets)),"No shared canonical epoch IDs")
    # Require actual progress in epochs or distinct source/value information.
    # Distinct archives alone could differ only in timestamp/metadata.
    progress = len({frozenset(x) for x in sets})>1
    for i, snap in enumerate(snapshots):
        for other in snapshots[:i]:
            for eid in set(snap[4]) & set(other[4]):
                x,y = snap[4][eid], other[4][eid]
                if any(x.get(k)!=y.get(k) or
                       x.get("metric_sources",{}).get(k)!=y.get("metric_sources",{}).get(k)
                       for k in reader.METRICS):
                    progress = True
                    break
            if progress:
                break
        if progress:
            break
    require(progress,"No epoch or metric-source evolution; duplicate-like evidence only")
    info = []
    for h,s in zip(hashes,snapshots):
        manifest,_,conditions,reps,epochs,warnings = s
        source_counts = Counter(r.get("metric_sources",{}).get("acc_validation","unavailable") for r in epochs.values())
        provenance_counts = {k:sum(r.get(k) is not None for r in epochs.values())
                             for k in ("repository_commit","split_fingerprint","dataset_identifier",
                                       "metrics_schema_version","evaluation_metric","score_type")}
        info.append(dict(sha256=h, exported_at=manifest.get("exported_at"),
                         epochs=len(epochs), repetitions=len(reps),
                         exact_full_budget=sum(bool(r.get("exact_full_budget")) for r in reps.values()),
                         condition_statuses=dict(Counter(c.get("status","UNKNOWN") for c in conditions.values())),
                         validation_sources=dict(source_counts), provenance_coverage=provenance_counts,
                         producer_issue_count=len(warnings)))
    # The reader canonicalizes path order itself. Reversal must not alter results.
    try:
        merged = reader.read_research(paths)
        reverse = reader.read_research(list(reversed(paths)))
        audit = reconciliation(snapshots,merged,reader.METRICS)
        audit["order_invariant"] = merged==reverse
        audit["scoped_audit_passed"] = not audit["mismatches"] and audit["order_invariant"]
    except (ValueError, KeyError, TypeError) as exc:
        # Keep raw source paths and possibly sensitive diagnostics off the evidence.
        audit = {"scoped_audit_passed":False,"consumer_error_type":type(exc).__name__}
        print("Consumer error (local diagnostic):",exc,file=sys.stderr)
    experiment, kind = next(iter(scopes))
    evidence = dict(consumer_commit=ENGINE_REV,reader_blob=READER_BLOB,
                    script_sha256=digest(Path(__file__)), experiment_id=experiment,
                    kind=kind,snapshots=info,reconciliation=audit)
    output.mkdir(parents=True)
    (output/"audit.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    lines = ["# E02 genuine snapshot overlap audit","",
             f"Experiment: {experiment}; scope: {kind}.","",
             "| Snapshot | Observed epochs | Repetitions | Exact full budgets | Producer issues |",
             "|---|---:|---:|---:|---:|"]
    for i,s in enumerate(info,1):
        lines.append(f"| {i} | {s['epochs']} | {s['repetitions']} | {s['exact_full_budget']} | {s['producer_issue_count']} |")
    lines += ["",f"Scoped audit passed: {audit['scoped_audit_passed']}.",""]
    if "counts" in audit:
        lines += [f"- {k}: {v}" for k,v in sorted(audit["counts"].items())]
        lines += ["",f"Merged epochs: {audit['merged_epochs']}; eligible repetitions: {audit['eligible_repetitions']}.",
                  f"Consumer issues: {audit['consumer_issues']}; mismatches: {audit['mismatches']}.",
                  f"Reversed argument order invariant: {audit['order_invariant']}."]
    else:
        lines += ["Consumer rejected the combination; see local terminal diagnostic."]
    lines += ["","See audit.json for source hashes, provenance coverage, field checks and exclusions counts.",
              "The audit checks normalized allowlisted metrics and explicit source priority; it does not prove producer metadata correctness.",
              "Order check uses the consumer's deterministic path ordering, not arbitrary merge commutativity.",
              "No new training, test fields or raw records shared. Non-v1 historical NNI exports require a separate audit."]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    (output/"SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in sorted(output.iterdir()) if p.is_file()))
    print(output/"report.md")
    print("Scoped audit passed:",audit["scoped_audit_passed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",nargs="+",required=True,type=Path)
    p.add_argument("--es-checkout",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    run(args.snapshot,args.es_checkout,args.output)
