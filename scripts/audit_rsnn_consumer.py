"""R02: operator-local cross-workstream audit of the pinned schema-v1 consumer."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import analyze_controlled_rsnn as strict
import analyze_rsnn_campaign as campaign
import analyze_rsnn_campaign_stopping as es

READER_BLOB = "32c1650d6eab8acfca5c13723e9c648d737639f9"
ADAPTER_BLOB = "78ebdce81ef941a6715b6ad0c2ff255969836e60"
FIELDS = ["acc_validation", "validation_accuracy_expected",
          "validation_accuracy_expected_per_class", "validation_class_sample_count",
          *es.DIAGNOSTICS.values(), "timing_epoch_seconds"]
META = ["metrics_schema_version", "evaluation_metric", "score_type", "class_labels",
        "repository_commit", "repository_dirty", "split_fingerprint", "dataset_identifier",
        "training_accuracy_aggregation", "loss_objective_version", "classification_window_steps",
        "learning_rate", "reg_spikes_coefficient", "reg_neurons_coefficient"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(x, y):
    if isinstance(x, list) or isinstance(y, list):
        return isinstance(x, list) and isinstance(y, list) and len(x) == len(y) and all(equal(a,b) for a,b in zip(x,y))
    if type(x) is bool or type(y) is bool:
        return type(x) is type(y) and x == y
    if isinstance(x, (int,float)) and isinstance(y, (int,float)):
        return math.isclose(x,y,rel_tol=0,abs_tol=1e-10)
    return x == y


def verify_checkout(path):
    def git(*args):
        return subprocess.check_output(["git","-C",str(path),*args],text=True).strip()
    require(git("rev-parse","HEAD") == es.ENGINE_REV, "ES checkout must be at pinned revision")
    require(not git("status","--porcelain","--untracked-files=normal"), "ES checkout must be clean")
    for name, blob in (("scripts/research_export_reader.py", READER_BLOB),
                       ("scripts/analyze_early_stopping.py", ADAPTER_BLOB),
                       (es.ENGINE_PATH, es.ENGINE_BLOB)):
        require(git("rev-parse", "HEAD:"+name) == blob, "Pinned consumer mismatch: "+name)


def invoke(checkout, paths, output):
    cmd = [sys.executable, str(checkout/"scripts/analyze_early_stopping.py"), "--research",
           *map(str,paths), "--output", str(output)]
    result = subprocess.run(cmd,cwd=checkout,capture_output=True,text=True)
    if result.returncode:
        # Keep raw stderr/stdout local; report bounded diagnostic only.
        return None, None, {"returncode":result.returncode,
                            "last_error":(result.stderr or result.stdout).strip().splitlines()[-1][:500]
                            if (result.stderr or result.stdout).strip() else "No diagnostic"}
    return (json.loads((output/"replay.json").read_text()),
            json.loads((output/"research_inputs.json").read_text()), None)


def inspect_stage(raw_rows, snapshot, replay, engine):
    groups = defaultdict(list)
    for row in raw_rows:
        groups[row["repetition_id"]].append(row)
    for rows in groups.values():
        rows.sort(key=lambda r:r["epoch"])
    seen = set()
    mismatches = Counter()
    coverage = Counter()
    def compare(field, x,y):
        coverage[field] += 1
        if not equal(x,y):
            mismatches[field] += 1
    compare("repetition_ids", sorted(groups), sorted(snapshot["groups"]))
    compare("eligible_repetitions", sorted(groups),
            sorted(r for r,v in snapshot["repetitions"].items() if v["exact_full_budget"]))
    for rid, rows in groups.items():
        incoming = {r["epoch_id"]:r for r in snapshot["groups"].get(rid,[])}
        compare("epoch_ids", sorted(r["epoch_id"] for r in rows), sorted(incoming))
        for raw in rows:
            consumer = incoming.get(raw["epoch_id"])
            if consumer is None:
                continue
            seen.add(raw["epoch_id"])
            compare("epoch.seed",raw["seed"],consumer.get("seed"))
            compare("epoch.timing_source",raw.get("timing_source"),consumer.get("timing_source"))
            for key in FIELDS:
                expected = strict.exact_value(raw,key)
                actual = consumer.get(key) if consumer.get("metric_sources",{}).get(key) in strict.EXACT else None
                compare("exact."+key, expected, actual)
            for key in META:
                if raw.get(key) is not None:
                    compare("meta."+key,raw[key],consumer.get(key))
            compare("no_test_fields",False,any("test" in k.lower() for k in consumer))
    by_config = {json.dumps(p["policy"],sort_keys=True):p for p in replay["policies"]}
    policies = list(es.policies(engine))
    compare("policy_configs", sorted(by_config), sorted(json.dumps(vars(p),sort_keys=True) for _,p in policies))
    for name,policy in policies:
        got = by_config.get(json.dumps(vars(policy),sort_keys=True))
        if got is None:
            continue
        rows_by_id = {r["repetition_id"]:r for r in got["repetitions"]}
        compare("policy.repetition_ids",sorted(groups),sorted(rows_by_id))
        compare("policy.unique_repetitions",len(got["repetitions"]),len(rows_by_id))
        for rid, rows in groups.items():
            value = rows_by_id.get(rid)
            if value is None:
                continue
            obs = tuple(engine.Observation(epoch=r["epoch"],accuracy=strict.exact_value(r,"acc_validation"),
                        **{n:strict.exact_value(r,k) for n,k in es.DIAGNOSTICS.items()}) for r in rows)
            stop,reason = engine.replay(obs,policy,6,score_type="output_spike_count",metric="expected_accuracy")
            full = max(obs,key=lambda o:(o.accuracy,o.epoch))
            kept = max(obs[:stop],key=lambda o:(o.accuracy,o.epoch))
            check = {"seed":rows[0]["seed"],"stop_epoch":stop,"reason":reason,
                     "full_selected_epoch":full.epoch,"retained_selected_epoch":kept.epoch,
                     "full_best":full.accuracy,"retained_best":kept.accuracy,
                     "regret":full.accuracy-kept.accuracy,"macro_regret":full.macro-kept.macro}
            old = strict.exact_value(rows[full.epoch-1],"validation_accuracy_expected_per_class")
            new = strict.exact_value(rows[kept.epoch-1],"validation_accuracy_expected_per_class")
            check["per_class_regret"] = [x-y for x,y in zip(old,new)]
            for k,v in check.items():
                compare("policy."+k,v,value.get(k))
    return dict(observed_epochs=len(seen), observed_repetitions=len(groups),
                consumer_eligible=sum(r["exact_full_budget"] for r in snapshot["repetitions"].values()),
                policy_outcomes=sum(len(p["repetitions"]) for p in replay["policies"]),
                reported_issues=len(replay["exclusions"]), checks=dict(sorted(coverage.items())),
                mismatches=dict(sorted(mismatches.items())))


def same_replay(left,right):
    # Input manifests and file lists differ, but outcomes must be identical.
    return left["policies"] == right["policies"] and left["exclusions"] == right["exclusions"]


def run(root, checkout, output):
    root,checkout,output = (Path(p).resolve() for p in (root,checkout,output))
    require(not output.exists() and output.parent == root,
            "Output must be a new direct child of the preserved campaign")
    verify_checkout(checkout)
    engine = es.load_engine()
    summary = json.loads((root/"analysis/summary.json").read_text())
    require(summary["training_revision"] == campaign.PIN and summary["recorded_dataset_sha256"] == campaign.DATA_SHA,
            "Unexpected campaign identity")
    paths = campaign.stage_paths(json.loads((root/"inventory.json").read_text()),root)
    stages = {}
    overlap = {}
    with tempfile.TemporaryDirectory(prefix="rsnn_r02_") as temporary:
        temp = Path(temporary)
        for name,(archive,_) in paths.items():
            digest = es.digest(archive)
            require(digest == summary["stages"][name]["aggregate_sha256"],"Source archive mismatch: "+name)
            report,_,_,_,_ = strict.analyze(archive)
            manifest,plan,conditions,_,rows,issues = strict.load_archive(archive)
            campaign.validate_stage(name,manifest,plan,conditions,rows)
            require(report["complete_grid"] and not issues,"Incomplete producer evidence")
            replay,snapshot,error = invoke(checkout,[archive],temp/name)
            stages[name] = dict(archive_sha256=digest, expected_epochs=len(rows),
                                expected_repetitions=report["exact_full_budget_repetitions"],error=error)
            if error is not None:
                continue
            stages[name].update(inspect_stage(rows,snapshot,replay,engine))
            if name == "initial":
                duplicate,dup_snapshot,err = invoke(checkout,[archive,archive],temp/"duplicate")
                overlap = dict(test="identical archive repeated (not independent snapshots)",error=err)
                if err is None:
                    overlap.update(outcomes_identical=same_replay(replay,duplicate),
                                   epochs_identical=snapshot["groups"]==dup_snapshot["groups"],
                                   eligibility_identical=all(
                                       v["exact_full_budget"]==dup_snapshot["repetitions"][k]["exact_full_budget"]
                                       for k,v in snapshot["repetitions"].items()))
        names = list(paths)
        _,_,err = invoke(checkout,[paths[names[0]][0],paths[names[1]][0]],temp/"mixed_scope")
        mixed = dict(rejected=err is not None, error=err,
                     expected_reason=bool(err and "Different experiment identities/scopes" in err["last_error"]))
    passed = all(v["error"] is None and not v["mismatches"] and not v["reported_issues"]
                 for v in stages.values())
    passed = bool(passed and overlap.get("outcomes_identical") and overlap.get("epochs_identical")
                  and overlap.get("eligibility_identical") and mixed["expected_reason"])
    output.mkdir()
    evidence = dict(consumer_commit=es.ENGINE_REV, reader_blob=READER_BLOB,adapter_blob=ADAPTER_BLOB,
                    engine_blob=es.ENGINE_BLOB, source_summary_sha256=es.digest(root/"analysis/summary.json"),
                    script_sha256=es.digest(Path(__file__)),stage_results=stages,
                    duplicate_archive=overlap,mixed_scope=mixed,all_scoped_checks_passed=passed)
    (output/"audit.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    lines = ["# R02 consumer acceptance audit","",
             "Historical input-channel-defective campaign; class identity operator-confirmed. No training or raw transfer.","",
             "| Stage | Expected epochs | Consumer epochs | Expected repetitions | Eligible repetitions | Policy outcomes | Mismatches | Issues |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,s in stages.items():
        lines.append("| "+" | ".join(map(str,[name,s["expected_epochs"],s.get("observed_epochs","N/A"),
                     s["expected_repetitions"],s.get("consumer_eligible","N/A"),s.get("policy_outcomes","N/A"),
                     sum(s["mismatches"].values()) if "mismatches" in s else "N/A",s.get("reported_issues","N/A")]))+" |")
        if s["error"]:
            lines += ["",f"Consumer rejected {name}; see audit.json for bounded diagnostic.",""]
    lines += ["",f"Scoped audit passed: {passed}.",
              "",f"Duplicate archive idempotence: {overlap.get('outcomes_identical','N/A')}.",
              f"Mixed experiment scope correctly rejected: {mixed['expected_reason']}.",
              "", "See audit.json for per-field comparison counts, mismatches and source hashes.",
              "", "Identical-archive duplication is not real overlapping partial/final snapshot reconciliation.",
              "Historical NNI/grouped scope, producer issue structure, companion acceptance, and new input-channel provenance remain separate.",
              "The consumer's temporary raw-derived snapshots and replay outputs were not included in this report.",
              "No new stopping policy, training, or test data."]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    (output/"SHA256SUMS").write_text("".join(f"{es.digest(p)}  {p.name}\n" for p in sorted(output.iterdir()) if p.is_file()))
    print(output/"report.md")
    print("Scoped audit passed:",passed)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign-dir",required=True,type=Path)
    p.add_argument("--es-checkout",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    run(args.campaign_dir,args.es_checkout,args.output)
