"""E06: describe measured timing and instrumentation cost on the preserved campaign.

CPU-only, no new training. Output grouped statistics, not epoch records.
Gradient measurement time is nested within optimization, not additive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_controlled_rsnn as strict
import analyze_rsnn_campaign as campaign
import analyze_rsnn_campaign_stopping as es

TIMES = {
    "epoch_seconds": "timing_epoch_seconds",
    "optimization_seconds": "timing_optimization_seconds",
    "validation_seconds": "timing_validation_seconds",
    "train_evaluation_seconds": "timing_train_evaluation_seconds",
    "gradient_seconds": "gradient_measurement_seconds",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def duration(row, key):
    value = strict.exact_value(row, key)
    if value is None:
        return np.nan
    require(strict.number(value) and value >= 0, "Invalid exact duration: " + key)
    return float(value)


def share(frame, numerator, denominator):
    """Ratio of sums on rows with both observed durations; no imputation."""
    pair = frame[[numerator, denominator]].dropna()
    total = pair[denominator].sum()
    return len(pair), float(pair[numerator].sum()/total) if total > 0 else np.nan


def describe(frame):
    result = {"epochs": len(frame),
              "sampled_epochs": int(frame.gradient_sampled.sum())}
    for name in TIMES:
        values = frame[name].dropna()
        result[name+"_n"] = len(values)
        result[name+"_sum"] = values.sum() if len(values) else np.nan
        result[name+"_mean"] = values.mean()
        result[name+"_median"] = values.median()
        result[name+"_p95"] = values.quantile(.95)
    sampled = frame.loc[frame.gradient_sampled,"gradient_seconds"].dropna()
    result["sampled_gradient_n"] = len(sampled)
    result["sampled_gradient_mean_seconds"] = sampled.mean()
    result["sampled_gradient_p95_seconds"] = sampled.quantile(.95)
    for name, numerator, denominator in (
        ("optimization_share","optimization_seconds","epoch_seconds"),
        ("validation_share","validation_seconds","epoch_seconds"),
        ("gradient_epoch_share","gradient_seconds","epoch_seconds"),
        ("gradient_optimization_share","gradient_seconds","optimization_seconds"),
    ):
        result[name+"_paired_n"], result[name] = share(frame,numerator,denominator)
    return result


def group(frame, keys):
    rows = []
    for values, part in frame.groupby(keys,sort=True):
        if not isinstance(values,tuple):
            values = (values,)
        rows.append(dict(zip(keys,values),**describe(part)))
    return pd.DataFrame(rows)


def run(root,output):
    root,output = (Path(x).resolve() for x in (root,output))
    require(output.parent == root and not output.exists(),
            "Use a new direct child of the preserved campaign")
    summary = json.loads((root/"analysis/summary.json").read_text())
    require(summary["training_revision"] == campaign.PIN and
            summary["recorded_dataset_sha256"] == campaign.DATA_SHA and
            summary["complete_primary_grid"] is True and summary["sample_analysis"] is True,
            "Unexpected campaign identity")
    paths = campaign.stage_paths(json.loads((root/"inventory.json").read_text()),root)
    rows, seen, reps, stage_info = [],set(),set(),[]
    hashes = {}
    for name,(archive,companion) in paths.items():
        ag,co = es.digest(archive),es.digest(companion)
        s = summary["stages"][name]
        require(ag==s["aggregate_sha256"] and co==s["companion_sha256"],
                "Archive hash mismatch: "+name)
        hashes[name] = {"aggregate_sha256":ag,"companion_sha256":co}
        report,_,_,_,_ = strict.analyze(archive)
        manifest,plan,conditions,_,epochs,issues = strict.load_archive(archive)
        campaign.validate_stage(name,manifest,plan,conditions,epochs)
        require(report["complete_grid"] and not issues, "Incomplete stage")
        timing = plan["scheduler_timing"]
        require(timing == s["scheduler_timing"] and timing.get("timing_source")=="measured_grid"
                and strict.number(timing.get("wall_seconds")) and timing["wall_seconds"]>0,
                "Invalid scheduler timing")
        stage_info.append(dict(stage=name,epochs=len(epochs),
                               repetitions=report["exact_full_budget_repetitions"],
                               grid_wall_seconds=timing["wall_seconds"],
                               epochs_per_minute=60*len(epochs)/timing["wall_seconds"],
                               aggregate_bytes=archive.stat().st_size,
                               companion_bytes=companion.stat().st_size))
        for raw in epochs:
            eid = raw["epoch_id"]
            require(eid not in seen,"Duplicate epoch")
            seen.add(eid)
            reps.add(raw["repetition_id"])
            sampled = raw["gradient_sampled"]
            require(type(sampled) is bool and raw.get("timing_source")=="measured_epoch",
                    "Expected measured epoch and gradient mask")
            d = {name:duration(raw,key) for name,key in TIMES.items()}
            require(np.isfinite(d["epoch_seconds"]) and d["epoch_seconds"]>0 and
                    np.isfinite(d["gradient_seconds"]) and
                    (sampled or d["gradient_seconds"]==0), "Epoch or gradient duration mismatch")
            rows.append(dict(stage=name,role=campaign.role(name,raw["seed"]),
                             gpu=str(raw["gpu"]),epoch=raw["epoch"],
                             gradient_sampled=sampled,**d))
    frame = pd.DataFrame(rows)
    require(len(frame)==11160 and len(reps)==372 and
            frame.role.value_counts().to_dict()=={"primary":10800,"bridge":360} and
            int(frame.gradient_sampled.sum())==2604,"Unexpected campaign timing coverage")
    primary = frame[frame.role=="primary"].copy()
    require(int(primary.gradient_sampled.sum())==2520,"Primary gradient coverage")
    primary["window"] = pd.cut(primary.epoch,[0,10,20,30],labels=["early","middle","late"])
    # Convert categorical values to strings to avoid unobserved group rows.
    primary["window"] = primary.window.astype("string")
    tables = {
        "stage_storage_throughput":pd.DataFrame(stage_info),
        "role_timing":group(frame,["role"]),
        "stage_role_timing":group(frame,["stage","role"]),
        "sampled_vs_unsampled":group(frame,["stage","role","gradient_sampled"]),
        "primary_window_timing":group(primary,["stage","window","gradient_sampled"]),
    }
    output.mkdir()
    (output/"tables").mkdir()
    for name,d in tables.items():
        d.to_csv(output/"tables"/(name+".csv"),index=False)
    overall = describe(primary)
    lines = ["# E06 — measured campaign cost and instrumentation timing","",
             "Historical incomplete input-channel representation; no new training.","",
             f"Primary epoch-core worker time: {overall['epoch_seconds_sum']/3600:.3f} h over 10,800 epochs.",
             f"Gradient instrumentation timer: {overall['gradient_seconds_sum']/3600:.3f} h, "
             f"{overall['gradient_epoch_share']*100:.3f}% of measured primary epoch-core time; "
             f"{overall['sampled_gradient_mean_seconds']:.3f} s per sampled epoch (2,520 measurements).",
             "", "## Measured stage throughput and storage","",
             es.markdown_table(tables["stage_storage_throughput"]),"",
             "## Stage/role timing","",
             es.markdown_table(tables["stage_role_timing"][["stage","role","epochs","sampled_epochs",
                 "epoch_seconds_mean","optimization_seconds_mean","validation_seconds_mean",
                 "sampled_gradient_mean_seconds","gradient_epoch_share","gradient_optimization_share"]]),"",
             "Gradient measurement duration is included within optimization duration; do not add it again. "
             "All times are host elapsed measurements, not GPU kernel time or energy. "
             "Ratios use only rows with both durations available, and paired counts are recorded. "
             "Stage wall durations overlap across devices; do not sum them as campaign makespan. "
             "Stage throughput depends on workload, device and concurrency. "
             "Sampled/unsampled and training-window contrasts are observational, not causal overhead estimates. "
             "Sample and weight telemetry cost is not separately timed; archive sizes are observed storage, not marginal runtime cost. "
             "No GPU utilization, allocator peaks or temperature inference from these timing fields.","",
             "## Supporting tables",""]
    lines += [f"- [{name}](tables/{name}.csv)" for name in tables]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    evidence = dict(training_revision=summary["training_revision"],
                    recorded_dataset_sha256=summary["recorded_dataset_sha256"],
                    source_summary_sha256=es.digest(root/"analysis/summary.json"),
                    source_archives=hashes,script_sha256=es.digest(Path(__file__)),
                    primary_epochs=10800,bridge_epochs=360,primary_gradient_samples=2520,
                    primary_timing={k:(None if pd.isna(v) else v.item() if isinstance(v,np.generic) else v)
                                    for k,v in overall.items()})
    (output/"provenance.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    (output/"SHA256SUMS").write_text("".join(f"{es.digest(p)}  {p.relative_to(output)}\n"
                                           for p in sorted(output.rglob("*")) if p.is_file()))
    print(output/"report.md")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run(args.campaign_dir,args.output)
