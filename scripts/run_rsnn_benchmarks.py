"""Run explicitly approved, sequential RSNN benchmark arms in a pinned worktree.

No shell evaluation of plan commands. Default is preview, not launch.
Requires a successfully completed pilot and its original encoded dataset.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import signal
from statistics import median
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_controlled_rsnn_experiment as runner
from scripts import monitor_controlled_rsnn as monitor

STAGES = {
    "cadence": ["interval_0", "interval_1", "interval_5", "enabled"],
    "concurrency": ["0:1_1:1", "0:2_1:2", "0:4_1:2"],
    "all": ["interval_0", "interval_1", "interval_5", "enabled",
            "0:1_1:1", "0:2_1:2", "0:4_1:2"],
}
PHASES = ("timing_epoch_seconds", "timing_optimization_seconds",
          "timing_train_evaluation_seconds", "timing_validation_seconds")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_checkout(expected):
    require(git("rev-parse","HEAD") == expected, "Worktree HEAD differs from --expected-commit")
    require(not git("status","--porcelain","--untracked-files=normal"), "Worktree must be clean")


def verify_legacy_pilot(pilot, plan, status):
    """Schema v3 predates scheduler timing; final ranking proves scheduler completion."""
    require(plan.get("metrics_schema_version")==3,
            "Missing scheduler timing for a non-legacy pilot")
    ranking_path=pilot/"validation_ranking.json"
    require(ranking_path.is_file(), "Legacy pilot has no final validation ranking")
    ranking=read(ranking_path)
    require(ranking==sorted(status,key=lambda r:-r["validation_objective"]["default"]),
            "Legacy final ranking disagrees with condition results")
    _,conditions,rows,issues=monitor.collect(pilot)
    reps=monitor.repetition_summary(rows,plan)
    expected={(c["trial_id"],s) for c in plan["conditions"] for s in plan["seeds"]}
    require(not issues and len(rows)==plan["planned_epochs"] and
            len(reps)==plan["planned_repetitions"] and
            {(r["trial_id"],r["seed"]) for r in reps}==expected and
            all(r["exact_full_budget"] for r in reps),
            "Legacy pilot has incomplete or conflicting exact histories")
    require(all(math.isfinite(r["acc_validation"]) and 0<=r["acc_validation"]<=1 for r in rows),
            "Invalid legacy validation history")
    for condition in status:
        scores=[r["best_validation"] for r in reps if r["trial_id"]==condition["trial_id"]]
        objective=condition["validation_objective"]["default"]
        require(math.isclose(sum(scores)/len(scores),objective,rel_tol=0,abs_tol=1e-12),
                "Legacy validation objective disagrees with exact histories")
    print("Verified completed schema-v3 pilot using final ranking and exact histories; "
          "scheduler wall timing unavailable.",flush=True)


def pilot_dataset(pilot):
    plan = read(pilot/"experiment_plan.json")
    status = read(pilot/"condition_results.json")
    require(status and len(status)==len(plan["conditions"]) and
            {r["trial_id"] for r in status} == {r["trial_id"] for r in plan["conditions"]} and
            all(r["status"] == "SUCCEEDED" for r in status),
            "Pilot has not successfully finished; refusing benchmark launch")
    timing_path=pilot/"scheduler_timing.json"
    if timing_path.exists():
        require(read(timing_path)["status"]=="SUCCEEDED",
                "Pilot has not successfully finished; refusing benchmark launch")
    else:
        verify_legacy_pilot(pilot,plan,status)
    dataset = Path(plan["encoded_data"]).expanduser().resolve()
    require(dataset.is_file(), f"Original encoded dataset missing: {dataset}")
    return dataset, plan


def dataset_fingerprint(path):
    before=path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    s = path.stat()
    require((before.st_size,before.st_mtime_ns)==(s.st_size,s.st_mtime_ns),
            "Dataset changed while fingerprinting")
    return {"path":str(path),"sha256":digest.hexdigest(),"size":s.st_size,"mtime_ns":s.st_mtime_ns}


def selected_arms(plan, stage, include_5_3):
    require(plan["status"] == "PROPOSED_NOT_LAUNCHED", "Expected proposed benchmark plan")
    names = STAGES[stage] + (["0:5_1:3"] if include_5_3 and stage != "cadence" else [])
    require(not include_5_3 or stage != "cadence", "5+3 is only for concurrency/all")
    arms = {a["arm"]:a for a in plan["arms"]}
    require(len(arms) == len(plan["arms"]), "Duplicate arm names")
    return [arms[name] for name in names]


def prepare_arm(arm, dataset, pilot):
    tokens = shlex.split(arm["command"])
    require(len(tokens)>2 and tokens[1]=="scripts/run_controlled_rsnn_experiment.py",
            "Only the controlled runner is supported")
    args = runner.parse_arguments(tokens[2:])
    require(not args.dry_run and not args.cpu, "Expected GPU training arm")
    require("--encoded-data" not in tokens or args.encoded_data.resolve()==dataset,
            "Plan dataset differs from pilot dataset")
    args.encoded_data = dataset
    planned = runner.build_plan(args)
    require(planned["planned_epochs"]==arm["planned_epochs"], "Arm budget mismatch")
    for key in ("letters","nb_hidden","batch_size","quantize_weights","reg_spikes","eprop"):
        require(planned["fixed_parameters"][key]==pilot["fixed_parameters"][key],
                f"Benchmark differs from pilot: {key}")
    require(planned["split_seed"]==pilot["split_seed"], "Split seed mismatch")
    require(set(planned["seeds"]).issubset(pilot["seeds"]), "Unexpected training seed")
    require(planned["fixed_parameters"]["epochs"]>=6, "Benchmark requires >=6 epochs")
    name = arm["arm"]
    fixed = planned["fixed_parameters"]
    require(not fixed.get("validation_samples") and not fixed.get("gradient_sample_interval"),
            "Cadence/concurrency benchmarks exclude sample and gradient instrumentation")
    if name in STAGES["cadence"]:
        interval = 0 if name=="enabled" else int(name.split("_")[1])
        require(fixed["train_eval_interval"]==interval and fixed["weight_telemetry"]==(name=="enabled"),
                "Cadence/telemetry arm mismatch")
        require(len(planned["conditions"])==1 and
                list(planned["scheduler"]["device_slots"].values())==[1] and
                planned["conditions"][0]["learning_rate"]==.01 and
                planned["conditions"][0]["reg_neurons"]==.001, "Single-condition arm mismatch")
    else:
        slots = {part.split(":")[0]:int(part.split(":")[1]) for part in name.split("_")}
        require(planned["scheduler"]["device_slots"]==slots and fixed["train_eval_interval"]==0
                and not fixed["weight_telemetry"] and len(planned["conditions"])==9,
                "Concurrency arm mismatch")
        require({(c["learning_rate"],c["reg_neurons"]) for c in planned["conditions"]}==
                {(c["learning_rate"],c["reg_neurons"]) for c in pilot["conditions"]},
                "Concurrency grid differs from pilot")
    # Replace the executable and dataset with trusted, locally resolved values.
    argv = [sys.executable,str(ROOT/"scripts/run_controlled_rsnn_experiment.py"),*tokens[2:]]
    if "--encoded-data" not in tokens:
        argv += ["--encoded-data",str(dataset)]
    return {"name":name,"study":arm["study"],"argv":argv,"plan":planned}


def verify_matching(arms):
    if not arms:
        return
    first=arms[0]["plan"]
    for arm in arms:
        plan=arm["plan"]
        require(plan["seeds"]==first["seeds"] and plan["split_seed"]==first["split_seed"],
                "Benchmark seeds differ")
        require({k:v for k,v in plan["fixed_parameters"].items()
                 if k not in {"train_eval_interval","weight_telemetry"}} ==
                {k:v for k,v in first["fixed_parameters"].items()
                 if k not in {"train_eval_interval","weight_telemetry"}}, "Fixed parameters differ")
        require(plan["scheduler"]["threads_per_job"]==first["scheduler"]["threads_per_job"],
                "Thread counts differ")
    single=[a["plan"]["scheduler"]["device_slots"] for a in arms if a["name"] in STAGES["cadence"]]
    require(not single or all(s==single[0] for s in single), "Cadence/telemetry GPU differs")


def gpu_inventory(arms):
    require(os.environ.get("CUDA_DEVICE_ORDER","PCI_BUS_ID")=="PCI_BUS_ID",
            "Set CUDA_DEVICE_ORDER=PCI_BUS_ID before running numeric GPU plans")
    raw=subprocess.check_output(
        ["nvidia-smi","--query-gpu=index,pci.bus_id,uuid,name","--format=csv,noheader,nounits"],
        text=True,timeout=10)
    devices=[dict(zip(("index","pci_bus_id","uuid","name"),[x.strip() for x in line.split(",",3)]))
             for line in raw.splitlines() if line.strip()]
    require(devices and all(len(d)==4 for d in devices),"Could not read GPU inventory")
    ordered=sorted(devices,key=lambda d:d["pci_bus_id"])
    require([d["index"] for d in ordered]==[str(i) for i in range(len(ordered))],
            "nvidia-smi indices differ from PCI ordering; numeric device plan is ambiguous")
    requested={device for a in arms for device in a["plan"]["scheduler"]["device_slots"]}
    require(requested.issubset({d["index"] for d in devices}),"Requested GPU not present")
    return devices


def gpu_snapshot(path):
    """Best-effort GPU and process context; no device settings changed."""
    queries=[
        ["nvidia-smi","--query-gpu=index,uuid,name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
         "--format=csv,noheader,nounits"],
        ["nvidia-smi","--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory","--format=csv,noheader,nounits"],
    ]
    record={"timestamp":now(),"loadavg":list(os.getloadavg()) if hasattr(os,"getloadavg") else None}
    for key,argv in zip(("gpu","compute_processes"),queries):
        try:
            result=subprocess.run(argv,capture_output=True,text=True,timeout=10)
            record[key]=result.stdout.splitlines() if result.returncode==0 else None
            if result.returncode:
                record[key+"_error"]=result.stderr.strip()
        except (OSError,subprocess.TimeoutExpired) as exc:
            record[key]=None
            record[key+"_error"]=str(exc)
    with path.open("a") as f:
        f.write(json.dumps(record,allow_nan=False)+"\n")


def find_run(log):
    prefix="Controlled experiment results: "
    matches=[line[len(prefix):].strip() for line in log.read_text(errors="replace").splitlines()
             if line.startswith(prefix)]
    require(len(matches)==1,"Could not uniquely identify controlled result directory")
    path=Path(matches[0]).resolve()
    require(path.parent==ROOT/"results" and path.name.startswith("controlled_rsnn_"),
            "Unexpected controlled result path")
    return path


def summarize(run, expected, archive):
    require(read(run/"experiment_plan.json")==expected, "Executed plan differs from approved plan")
    timing=read(run/"scheduler_timing.json")
    status=read(run/"condition_results.json")
    require(timing["status"]=="SUCCEEDED" and status and all(c["status"]=="SUCCEEDED" for c in status),
            "Benchmark grid did not succeed")
    monitor.export_research(run,archive)
    with zipfile.ZipFile(archive) as z:
        rows=[json.loads(line) for line in z.read("epochs.jsonl").splitlines()]
        repetitions=json.loads(z.read("repetitions.json"))
        issues=json.loads(z.read("issues.json"))
    require(not issues and len(rows)==expected["planned_epochs"] and
            len(repetitions)==expected["planned_repetitions"] and
            all(r["exact_full_budget"] for r in repetitions),"Benchmark export incomplete or conflicting")
    require(all(r.get("timing_source")=="measured_epoch" for r in rows),
            "Measured epoch timing missing")
    require(math.isfinite(timing["wall_seconds"]) and timing["wall_seconds"]>0,
            "Invalid scheduler wall time")
    result={"run":str(run),"research_zip":archive.name,"epochs":len(rows),
            "scheduler_wall_seconds":timing["wall_seconds"],
            "epochs_per_minute":60*len(rows)/timing["wall_seconds"],
            "summed_worker_seconds":sum(c["duration_seconds"] for c in status),
            "devices":{c["trial_id"]:c["device"] for c in status},
            "timing_coverage":len(rows),"grid_status":timing["status"]}
    for key in PHASES:
        values=[r.get(key) for r in rows]
        require(all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in values),
                f"Missing or invalid timing: {key}")
        result[key+"_sum"]=sum(values)
        result[key+"_mean"]=sum(values)/len(values)
    fixed=expected["fixed_parameters"]
    budget=fixed["epochs"]
    interval=fixed["train_eval_interval"]
    require(all(r.get("train_epoch_evaluated")==bool(interval and (r["epoch"]%interval==0 or r["epoch"]==budget)) for r in rows),
            "Unexpected fixed-weight training evaluation cadence")
    head=git("rev-parse","HEAD")
    require(all(r.get("repository_commit")==head and r.get("repository_dirty") is False for r in rows),
            "Benchmark artifact source revision is not the clean pinned checkout")
    if fixed["weight_telemetry"]:
        require(all(r.get("weight_input_effective_changed_fraction") is not None for r in rows),
                "Enabled weight telemetry missing")
    result["train_eval_epochs"]=sum(bool(r["train_epoch_evaluated"]) for r in rows)
    result["trajectory"]=[{k:r.get(k) for k in ("trial_id","seed","epoch","acc_validation",
                           "loss_train","split_fingerprint","repository_commit")}
                          for r in rows]
    return result


def compare_trajectory(reference, candidate):
    keys=("trial_id","seed","epoch")
    index=lambda rows:{tuple(r[k] for k in keys):r for r in rows}
    left,right=index(reference),index(candidate)
    if left.keys()!=right.keys() or not left:
        return {"comparable":False}
    provenance=all(left[k].get("split_fingerprint") is not None and
                   left[k].get("split_fingerprint")==right[k].get("split_fingerprint") and
                   left[k].get("repository_commit") is not None and
                   left[k].get("repository_commit")==right[k].get("repository_commit") for k in left)
    return {"comparable":provenance,
            "max_validation_delta":max(abs(left[k]["acc_validation"]-right[k]["acc_validation"]) for k in left),
            "max_loss_delta":max(abs(left[k]["loss_train"]-right[k]["loss_train"]) for k in left)}


def persist(output, records):
    write(output/"benchmark_results.json",records)
    fields=list(dict.fromkeys(k for r in records for k in r if k!="trajectory"))
    with (output/"benchmark_results.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows({k:json.dumps(v,allow_nan=False) if isinstance(v,(dict,list)) else v
                              for k,v in r.items() if k!="trajectory"} for r in records)


def package_report(output, records, preview):
    completed=[r for r in records if r["status"]=="SUCCEEDED"]
    summary=[]
    for arm in sorted({r["arm"] for r in completed}):
        rows=[r for r in completed if r["arm"]==arm]
        rates=[r["epochs_per_minute"] for r in rows]
        durations=[r["scheduler_wall_seconds"] for r in rows]
        summary.append({"arm":arm,"completed_rounds":len(rows),
                        "median_epochs_per_minute":median(rates),
                        "min_epochs_per_minute":min(rates),"max_epochs_per_minute":max(rates),
                        "median_scheduler_wall_seconds":median(durations)})
    complete=len(completed)==len(preview["arms"])*preview["rounds"]
    write(output/"benchmark_summary.json",{"status":"SUCCEEDED" if complete else "INCOMPLETE",
          "finished_at":now(),"completed_arms":len(completed),"planned_arms":len(preview["arms"])*preview["rounds"],
          "arms":summary,"limitations":["Host wall-clock timings, not GPU kernel timings.",
          "Repeated matched rounds needed for robust comparisons; concurrency GPU assignment can vary.",
          "GPU samples record observed background load, not a reservation or guarantee of isolation."]})
    # Explicit archive allowlist; never copy worker logs, checkpoints or test metrics.
    target=output/"benchmark_report.zip"
    with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("benchmark_manifest.json","benchmark_results.json","benchmark_results.csv","benchmark_summary.json"):
            path=output/name
            if path.exists():
                z.write(path,name)
        for record in records:
            for name in ("gpu_samples.jsonl","research.zip"):
                path=output/record["folder"]/name
                if path.exists():
                    z.write(path,str(path.relative_to(output)))
    return target


def run_arm(arm, folder, interval):
    folder.mkdir()
    log=folder/"scheduler.log"
    telemetry=folder/"gpu_samples.jsonl"
    gpu_snapshot(telemetry)
    started=time.monotonic()
    with log.open("w") as stream:
        process=subprocess.Popen(arm["argv"],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            while True:
                try:
                    code=process.wait(timeout=interval)
                    break
                except subprocess.TimeoutExpired:
                    gpu_snapshot(telemetry)
        except BaseException:
            # Scheduler owns worker groups and handles SIGTERM cleanup.
            if process.poll() is None:
                process.terminate()
            process.wait()
            raise
    elapsed=time.monotonic()-started
    gpu_snapshot(telemetry)
    require(code==0,f"Scheduler failed ({code}); inspect {log}")
    result=summarize(find_run(log),arm["plan"],folder/"research.zip")
    result["orchestrator_wall_seconds"]=elapsed
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("--pilot-run",type=Path,required=True)
    p.add_argument("--expected-commit",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=STAGES,default="cadence")
    p.add_argument("--include-5-3",action="store_true")
    p.add_argument("--rounds",type=int,default=1)
    p.add_argument("--sample-seconds",type=float,default=20)
    p.add_argument("--execute",action="store_true",help="Explicitly launch selected benchmark arms")
    args=p.parse_args(argv)
    require(args.rounds>=1 and math.isfinite(args.sample_seconds) and args.sample_seconds>=5,
            "Invalid round count or sample interval")
    verify_checkout(args.expected_commit)
    dataset,pilot=pilot_dataset(args.pilot_run.resolve())
    arms=[prepare_arm(a,dataset,pilot) for a in selected_arms(read(args.plan),args.stage,args.include_5_3)]
    verify_matching(arms)
    preview={"commit":args.expected_commit,"dataset":str(dataset),"stage":args.stage,"rounds":args.rounds,
             "arms":[{"name":a["name"],"argv":a["argv"],"planned_epochs":a["plan"]["planned_epochs"]} for a in arms],
             "planned_epochs":args.rounds*sum(a["plan"]["planned_epochs"] for a in arms)}
    print(json.dumps(preview,indent=2),flush=True)
    if not args.execute:
        print("PREVIEW ONLY: no experiments launched.")
        return
    devices=gpu_inventory(arms)
    output=args.output.resolve()
    require(not output.is_relative_to(ROOT),"Use an output directory outside the clean benchmark worktree")
    output.mkdir(parents=True,exist_ok=False)
    fingerprint=dataset_fingerprint(dataset)
    write(output/"benchmark_manifest.json",{**preview,"dataset_fingerprint":fingerprint,"gpu_inventory":devices,"started_at":now()})
    records=[]
    def interrupt(signum,frame):
        raise SystemExit(128+signum)
    previous=signal.signal(signal.SIGTERM,interrupt)
    try:
        for round_idx in range(1,args.rounds+1):
            order=arms if round_idx%2 else list(reversed(arms))
            for arm in order:
                verify_checkout(args.expected_commit)
                stat=dataset.stat()
                require((stat.st_size,stat.st_mtime_ns)==(fingerprint["size"],fingerprint["mtime_ns"]),
                        "Dataset changed during benchmark")
                folder=output/f"round_{round_idx:02d}_{arm['name'].replace(':','-')}"
                record={"round":round_idx,"arm":arm["name"],"study":arm["study"],"status":"RUNNING",
                        "folder":folder.name,"started_at":now()}
                records.append(record)
                persist(output,records)
                print(f"Starting {record['folder']}; log: {folder/'scheduler.log'}",flush=True)
                try:
                    record.update(run_arm(arm,folder,args.sample_seconds))
                    record["status"]="SUCCEEDED"
                except BaseException as exc:
                    record.update(status="FAILED_OR_INTERRUPTED",error=str(exc))
                    raise
                finally:
                    record["finished_at"]=now()
                    persist(output,records)
                print(f"Finished {record['folder']}: {record['epochs_per_minute']:.3f} epochs/min",flush=True)
            baseline=next((r for r in records if r["round"]==round_idx and r["arm"]=="interval_0"),None)
            if baseline:
                for r in records:
                    if r["round"]==round_idx and r["arm"] in STAGES["cadence"]:
                        r["trajectory_comparison"]=compare_trajectory(baseline["trajectory"],r["trajectory"])
                        r["scheduler_speedup_vs_interval_0"]=baseline["scheduler_wall_seconds"]/r["scheduler_wall_seconds"]
                persist(output,records)
    finally:
        signal.signal(signal.SIGTERM,previous)
        # Preserve partial measurements on failure without replacing the original exception.
        try:
            persist(output,records)
            report=package_report(output,records,preview)
            print(f"Benchmark report: {report}",flush=True)
        except (OSError,ValueError) as exc:
            print(f"Report packaging failed: {exc}; inspect {output}",file=sys.stderr,flush=True)
        print(f"Benchmark records: {output}",flush=True)


if __name__=="__main__":
    main()
