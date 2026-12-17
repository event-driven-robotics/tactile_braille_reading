"""Print proposed matched benchmark commands; never launch a process."""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path


def build_plan(args):
    # A single condition on one GPU isolates evaluation cadence and telemetry.
    # A nine-condition grid is identical across concurrency configurations.
    base = [sys.executable, "scripts/run_controlled_rsnn_experiment.py",
            "--letters", *args.letters, "--epochs", str(args.epochs),
            "--seeds", *map(str,args.seeds), "--split-seed",str(args.split_seed),
            "--nb-hidden",str(args.nb_hidden), "--batch-size",str(args.batch_size),
            "--quantize-weights",str(args.quantize_weights),
            "--reg-spikes",str(args.reg_spikes), "--threads-per-job",str(args.threads)]
    if args.encoded_data:
        base += ["--encoded-data", str(args.encoded_data)]
    arms=[]
    def add(study,name,extra,conditions):
        argv=base+extra
        arms.append({"study":study,"arm":name,"command":shlex.join(argv),
                     "dry_run_command":shlex.join(argv+["--dry-run"]),
                     "planned_epochs":conditions*len(args.seeds)*args.epochs})
    single=["--learning-rates","0.01","--reg-neurons","0.001",
            "--gpu-slots",f"{args.gpu}:1"]
    for interval in (0,1,5):
        add("cadence",f"interval_{interval}",single+["--train-eval-interval",str(interval)],1)
    # Reuse interval_0 as a baseline only if environmental conditions are matched.
    add("telemetry","enabled",single+["--train-eval-interval","0","--weight-telemetry"],1)
    grid=["--learning-rates","0.00191660247","0.01","0.07944159",
          "--reg-neurons","0","0.001","0.01","--train-eval-interval","0"]
    for slots in (("0:1","1:1"),("0:2","1:2"),("0:4","1:2"),("0:5","1:3")):
        add("concurrency","_".join(slots),grid+["--gpu-slots",*slots],9)
    return {"status":"PROPOSED_NOT_LAUNCHED",
            "arms":arms,"planned_epochs_if_all_run":sum(a["planned_epochs"] for a in arms),
            "notes":["Run from a verified clean checkout only after the active grid finishes and approval is obtained.",
                     "Cadence/telemetry compare the same single condition, same GPU and seed; use repeated interleaved arms for reliable timings.",
                     "Default 6 epochs covers a periodic interval-5 evaluation plus final epoch; pilot timings do not establish full-length scientific equivalence.",
                     "Concurrency compares the identical nine-condition workload; record GPU assignment, simulator/background load, temperatures, and full-grid makespan.",
                     "Do not launch every arm automatically. Choose a staged subset with the user; 5+3 is optional."]}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--letters",nargs="+",default=list("GHIJKL"))
    p.add_argument("--epochs",type=int,default=6)
    p.add_argument("--seeds",nargs="+",type=int,default=[42])
    p.add_argument("--split-seed",type=int,default=42)
    p.add_argument("--gpu",type=int,choices=[0,1],default=1)
    p.add_argument("--nb-hidden",type=int,default=12)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--quantize-weights",type=int,default=8)
    p.add_argument("--reg-spikes",type=float,default=.0015)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--encoded-data",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args(argv)
    if args.epochs < 6 or min(args.nb_hidden,args.batch_size,args.threads)<1:
        p.error("Use at least six epochs and positive network/batch/thread counts.")
    if len(set(args.letters))!=len(args.letters) or len(args.letters)<2 or len(set(args.seeds))!=len(args.seeds):
        p.error("Distinct classes and seeds required.")
    plan=build_plan(args)
    payload=json.dumps(plan,indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x") as f:
            f.write(payload)
    print(payload,end="")


if __name__=="__main__":
    main()
