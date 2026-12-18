"""E02/R03: audit completed ordinary/grouped historical HPO export scope locally."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import monitor_controlled_rsnn as exporter
from audit_rsnn_snapshot_overlap import load_reader
from audit_rsnn_consumer import READER_BLOB
from analyze_rsnn_campaign_stopping import ENGINE_REV, digest

PROVENANCE = ("repository_commit", "repository_dirty", "split_fingerprint",
              "dataset_identifier", "gpu_model", "metrics_schema_version",
              "evaluation_metric", "score_type", "class_labels", "loss_objective_version")
EXACT = {"journal", "npz"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(snapshot):
    manifest, _, conditions, reps, epochs, issues = snapshot
    rows = list(epochs.values())
    return dict(kind=manifest["kind"], epochs=len(rows), repetitions=len(reps),
                conditions=len(conditions),
                declared_exact_full_budget=sum(bool(r.get("exact_full_budget")) for r in reps.values()),
                validation_sources=dict(Counter(r.get("metric_sources",{}).get("acc_validation","unavailable")
                                                for r in rows)),
                timing_sources=dict(Counter(r.get("timing_source","unavailable") for r in rows)),
                provenance_present={k:sum(r.get(k) is not None for r in rows) for k in PROVENANCE},
                known_epoch_seeds=sum(r.get("seed") is not None for r in rows),
                known_repetition_seeds=sum(r.get("seed") is not None for r in reps.values()),
                condition_statuses=dict(Counter(c.get("status","UNKNOWN") for c in conditions.values())),
                producer_issue_count=len(issues))


def compare_aliases(group, direct, trial, metrics):
    """Compare same trial/repetition/epoch across scopes, never merge aliases."""
    def index(rows):
        result = {}
        for r in rows:
            key = (r["trial_id"], r["repetition"], r["epoch"])
            require(key not in result, "Duplicate physical trial epoch")
            result[key] = r
        return result
    a = index(r for r in group.values() if r["trial_id"] == trial)
    b = index(direct.values())
    require(all(k[0] == trial for k in b), "Unexpected direct trial identity")
    shared = set(a) & set(b)
    checks, conflicts, source_differences, exact_only = Counter(), Counter(), Counter(), Counter()
    for k in sorted(shared):
        x,y = a[k],b[k]
        checks["distinct_canonical_epoch_ids"] += int(x["epoch_id"] != y["epoch_id"])
        for name in metrics:
            sx,sy = (r.get("metric_sources",{}).get(name,"unavailable") for r in (x,y))
            vx,vy = x.get(name),y.get(name)
            if sx != sy:
                source_differences[name] += 1
            if sx in EXACT and sy in EXACT and vx is not None and vy is not None:
                checks["shared_exact_fields"] += 1
                if vx != vy:
                    conflicts[name] += 1
            elif (sx in EXACT and vx is not None) != (sy in EXACT and vy is not None):
                exact_only[name] += 1
    return dict(group_trial_epochs=len(a),direct_epochs=len(b),shared_physical_epochs=len(shared),
                group_only_epochs=len(set(a)-set(b)),direct_only_epochs=len(set(b)-set(a)),
                checks=dict(checks),exact_conflicts=dict(conflicts),
                metric_source_differences=dict(source_differences),
                exact_available_in_one_scope_only=dict(exact_only))


def run(group,checkout,output,trial=None):
    group,checkout,output = (Path(p).resolve() for p in (group,checkout,output))
    require(group.is_dir() and not output.exists() and group not in output.parents and output != group,
            "Use completed source group and new external output directory")
    require(not (group/"experiment_plan.json").exists(), "Expected non-controlled HPO group")
    reader = load_reader(checkout)
    with tempfile.TemporaryDirectory(prefix="rsnn_hpo_scope_") as folder:
        temp = Path(folder)
        group_zip, direct_zip = temp/"group.zip", temp/"trial.zip"
        exporter.export_research(group,group_zip)
        grouped = reader.read_archive(group_zip)
        require(grouped[0]["kind"] == "ordinary_or_grouped_hpo" and len(grouped[2]) >= 2,
                "Need genuine grouped HPO root containing at least two trials")
        require(bool(grouped[4]), "No grouped epochs")
        # Prefer a trial with an exact validation observation; otherwise use the
        # first nonempty trial. Selection deterministic, not a ranking.
        candidates = sorted({r["trial_id"] for r in grouped[4].values()
                             if reader.exact_value(r,"acc_validation") is not None})
        if not candidates:
            candidates = sorted({r["trial_id"] for r in grouped[4].values()})
        chosen = trial if trial is not None else candidates[0]
        require(chosen in grouped[2] and Path(chosen).name == chosen, "Unknown trial")
        trial_root = (group/chosen).resolve()
        require(trial_root.parent == group and trial_root.is_dir(), "Not a direct child trial")
        exporter.export_research(trial_root,direct_zip)
        direct = reader.read_archive(direct_zip)
        g,d = reader.read_research([group_zip]), reader.read_research([direct_zip])
        audit = compare_aliases(grouped[4],direct[4],chosen,reader.METRICS)
        mixed_rejected = False
        try:
            reader.read_research([group_zip,direct_zip])
        except ValueError as exc:
            mixed_rejected = "Different experiment identities/scopes" in str(exc)
        coverage = {}
        for label,snapshot,merged,path in (("grouped",grouped,g,group_zip),("direct_trial",direct,d,direct_zip)):
            coverage[label] = summarize(snapshot)
            coverage[label].update(export_sha256=digest(path),
                                   consumer_eligible_repetitions=sum(bool(r["exact_full_budget"])
                                                                       for r in merged["repetitions"].values()),
                                   consumer_issue_count=len(merged["issues"]))
        passed = bool(audit["shared_physical_epochs"] and
                      audit["checks"].get("distinct_canonical_epoch_ids",0)==audit["shared_physical_epochs"] and
                      not audit["exact_conflicts"] and mixed_rejected)
    output.mkdir(parents=True)
    evidence = dict(reader_commit=ENGINE_REV,reader_blob=READER_BLOB,
                    audit_script_sha256=digest(Path(__file__)),
                    exporter_script_sha256=digest(Path(exporter.__file__)),
                    scopes=coverage,scope_alias_comparison=audit,
                    mixed_scope_rejected=mixed_rejected,scoped_checks_passed=passed)
    (output/"audit.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    lines = ["# E02/R03 — historical HPO export scope audit","",
             "| Scope | Conditions | Epochs | Repetitions | Consumer exact full budgets | Producer issues | Consumer issues |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label,v in coverage.items():
        lines.append(f"| {label} | {v['conditions']} | {v['epochs']} | {v['repetitions']} | "
                     f"{v['consumer_eligible_repetitions']} | {v['producer_issue_count']} | {v['consumer_issue_count']} |")
    lines += ["",f"Shared physical trial epochs: {audit['shared_physical_epochs']}.",
              f"Exact field disagreements: {sum(audit['exact_conflicts'].values())}.",
              f"Mixed canonical scopes rejected: {mixed_rejected}.",
              f"Scoped alias checks passed: {passed}.","",
              "See audit.json for missing provenance, exact and rounded metric sources, "
              "producer/consumer issues counts, and group/direct coverage differences. "
              "The scoped pass does not imply all historical repetitions are eligible. "
              "A trial exported directly and through its group is an alias, not independent evidence. "
              "Different epoch IDs are expected by the v1 scope contract. "
              "Log discovery may differ by scope; the report retains these differences. "
              "No NNI manager/SQLite status is inferred; final-summary presence is not authoritative status. "
              "Raw exports were temporary and are not shared. No new training or test data."]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    (output/"SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in sorted(output.iterdir()) if p.is_file()))
    print(output/"report.md")
    print("Scoped alias checks passed:",passed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group",type=Path,required=True,help="Completed original HPO result group")
    p.add_argument("--trial",help="Optional direct child trial name; otherwise deterministic selection")
    p.add_argument("--es-checkout",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run(args.group,args.es_checkout,args.output,args.trial)
