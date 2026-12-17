"""Run a prespecified multiclass learning-rate x L1 x L2 experiment, without NNI."""
from __future__ import annotations

import argparse
from datetime import datetime
import itertools
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from utils.run_ids import generate_run_id


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--letters", nargs="+", required=True,
                        help="Explicit class order; choose at least three letters for the primary experiment.")
    parser.add_argument("--encoded-data", type=Path,
                        default=REPO_ROOT / "data/100Hz/mechanoreceptor_encoded.pkl")
    parser.add_argument("--learning-rates", nargs="+", type=float,
                        default=[0.00191660247, 0.01, 0.07944159])
    parser.add_argument("--reg-neurons", nargs="+", type=float, default=[0., .001, .01])
    l1 = parser.add_mutually_exclusive_group()
    l1.add_argument("--reg-spikes", type=float, default=.0015)
    l1.add_argument("--reg-spikes-grid", nargs="+", type=float,
                    help="Explicit L1 grid; mutually exclusive with scalar --reg-spikes.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--nb-hidden", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--quantize-weights", type=int, default=8)
    parser.add_argument("--gradient-sample-interval", type=int, default=0,
                        help="First training batch at epoch 1, multiples of N, and final scheduled epoch; 0 disables")
    parser.add_argument("--weight-telemetry", action="store_true",
                        help="Opt-in epoch master/effective weight-change diagnostics")
    parser.add_argument("--train-eval-interval", type=int, default=5,
                        help="Full training-set evaluation every N epochs; 0 disables it")
    parser.add_argument("--cpu", action="store_true")
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--gpu-indices", nargs="+", type=int,
                     help="Physical CUDA device indices (PCI bus order).")
    gpu.add_argument("--gpu-slots", nargs="+", metavar="GPU:COUNT",
                     help="Asymmetric capacity, e.g. 0:4 1:2.")
    parser.add_argument("--trials-per-gpu", type=int, default=1,
                        help="Concurrent conditions per selected GPU (with --gpu-indices).")
    parser.add_argument("--cpu-jobs", type=int, default=1)
    parser.add_argument("--threads-per-job", type=int, default=2,
                        help="Limit numerical-library/PyTorch CPU threads per process.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if len(args.letters) < 2 or len(set(args.letters)) != len(args.letters):
        parser.error("Provide at least two distinct letters.")
    if any(not math.isfinite(x) or x <= 0 for x in args.learning_rates):
        parser.error("Learning rates must be finite and positive.")
    l1_values = args.reg_spikes_grid if args.reg_spikes_grid is not None else [args.reg_spikes]
    if any(not math.isfinite(x) or x < 0 for x in [*l1_values, *args.reg_neurons]):
        parser.error("Regularization coefficients must be finite and nonnegative.")
    if (len(set(args.learning_rates)) != len(args.learning_rates) or
            len(set(args.reg_neurons)) != len(args.reg_neurons) or len(set(l1_values)) != len(l1_values)):
        parser.error("Do not duplicate grid conditions.")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= s < 2**32 for s in [*args.seeds, args.split_seed]):
        parser.error("Provide distinct valid uint32 seeds.")
    if min(args.epochs, args.nb_hidden, args.batch_size) < 1:
        parser.error("Epochs, hidden size and batch size must be positive.")
    if not 1 <= args.quantize_weights <= 64:
        parser.error("Quantization must be 1-64 bits.")
    if args.gradient_sample_interval < 0:
        parser.error('Gradient sample interval must be nonnegative.')
    if args.train_eval_interval < 0:
        parser.error('Training evaluation interval must be nonnegative.')
    if min(args.trials_per_gpu, args.cpu_jobs, args.threads_per_job) < 1:
        parser.error("Scheduling counts must be positive.")
    if args.cpu and (args.gpu_indices is not None or args.gpu_slots is not None or args.trials_per_gpu != 1):
        parser.error("GPU scheduling flags cannot be combined with --cpu.")
    if not args.cpu and args.cpu_jobs != 1:
        parser.error("--cpu-jobs requires --cpu.")
    if args.gpu_slots is not None and args.trials_per_gpu != 1:
        parser.error("Use --gpu-slots or --trials-per-gpu, not both.")
    try:
        args.device_slots = resolve_slots(args)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def resolve_slots(args):
    """Honor inherited CUDA visibility; explicit indices never escape a mask."""
    if args.cpu:
        return {"cpu": args.cpu_jobs}
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = None if mask is None else [x.strip() for x in mask.split(",") if x.strip() and x.strip() != "-1"]
    if args.gpu_slots is not None:
        slots = {}
        for spec in args.gpu_slots:
            device, sep, capacity = spec.partition(":")
            if not sep or not device.isdecimal() or not capacity.isdecimal() or int(capacity) < 1:
                raise ValueError("GPU slots must be nonnegative index:positive count pairs.")
            device = str(int(device))
            if device in slots:
                raise ValueError("Duplicate GPU index.")
            slots[device] = int(capacity)
    elif args.gpu_indices is not None:
        if min(args.gpu_indices) < 0 or len(set(args.gpu_indices)) != len(args.gpu_indices):
            raise ValueError("GPU indices must be distinct and nonnegative.")
        slots = {str(i): args.trials_per_gpu for i in args.gpu_indices}
    else:
        if visible == []:
            raise ValueError("No GPU visible; use --cpu for CPU execution.")
        # Preserve the old single-GPU default, including inherited UUID masks.
        slots = {(visible[0] if visible is not None else "0"): args.trials_per_gpu}
    if visible is not None and not set(slots).issubset(visible):
        raise ValueError("Requested GPUs are outside inherited CUDA_VISIBLE_DEVICES; adjust the mask explicitly.")
    return slots


def build_plan(args):
    fixed = {
        "letters": args.letters, "epochs": args.epochs, "nb_hidden": args.nb_hidden,
        "batch_size": args.batch_size, "quantize_weights": args.quantize_weights,
        "reg_spikes": args.reg_spikes, "evaluation_metric": "expected_accuracy",
        "train_eval_interval": args.train_eval_interval, "weight_telemetry": args.weight_telemetry,
        "gradient_sample_interval": args.gradient_sample_interval,
        "random_tie_breaking": True, "early_stop_epochs": 0, "validation": True,
        "eprop": False, "linear_decay": True, "lower_bound": -1.0,
        "save_artifacts_for": "none", "cuda": not args.cpu,
    }
    conditions = [
        {"trial_id": f"fixed_{i:03d}", "learning_rate": lr, "reg_neurons": l2}
        for i, (lr, l2) in enumerate(itertools.product(args.learning_rates, args.reg_neurons), 1)
    ]
    if args.reg_spikes_grid is not None:
        del fixed["reg_spikes"]
        conditions = [
            {"trial_id": f"fixed_{i:03d}", "learning_rate": lr, "reg_spikes": l1, "reg_neurons": l2}
            for i, (lr, l1, l2) in enumerate(itertools.product(args.learning_rates, args.reg_spikes_grid, args.reg_neurons), 1)
        ]
    return {
        "encoded_data": str(args.encoded_data.expanduser().resolve()),
        "seeds": args.seeds, "split_seed": args.split_seed,
        "fixed_parameters": fixed, "conditions": conditions,
        "planned_repetitions": len(conditions) * len(args.seeds),
        "planned_epochs": len(conditions) * len(args.seeds) * args.epochs,
        "selection_rule": "mean_of_seed_max_expected_validation_accuracy",
        "loss_objective_version": "bptt_batch_mean_l2_v2",
        # Version of the current epoch producer, not the aggregate ZIP schema.
        "metrics_schema_version": 5,
        "scheduler": {"device_slots": args.device_slots, "threads_per_job": args.threads_per_job,
                      "max_concurrent_conditions": min(sum(args.device_slots.values()), len(conditions))},
    }


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def worker(plan_path, trial_id):
    """Execute one full condition in a fresh process, with CUDA mask set before imports."""
    plan = json.loads(plan_path.read_text())
    condition, = [c for c in plan["conditions"] if c["trial_id"] == trial_id]
    # Until the observational hooks are integrated, reject historical plans
    # requesting them rather than silently running with missing diagnostics.
    if plan["fixed_parameters"].get("validation_samples"):
        raise ValueError("Research instrumentation is not integrated in this checkout")
    import torch
    torch.set_num_threads(plan["scheduler"]["threads_per_job"])
    torch.set_num_interop_threads(1)
    if plan["fixed_parameters"]["cuda"] and torch.cuda.device_count() != 1:
        raise RuntimeError("Each GPU worker must see exactly one CUDA device.")
    from utils.nni_training_param_optimization_backbone import train_and_evaluate
    train_and_evaluate(
        learning_rate=condition["learning_rate"], encoded_data=Path(plan["encoded_data"]),
        repo_root=REPO_ROOT, group=plan_path.parent.name, trial_id=trial_id,
        seeds=tuple(plan["seeds"]), split_seed=plan["split_seed"],
        overrides={**plan["fixed_parameters"], "reg_neurons": condition["reg_neurons"],
                   **({"reg_spikes": condition["reg_spikes"]} if "reg_spikes" in condition else {})},
    )


def worker_environment(device, threads):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "" if device == "cpu" else str(device)
    # When no ordering was inherited, use PCI ordering for numeric indices.
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(threads)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def launch_condition(plan_path, row, device, threads):
    log = plan_path.parent / "worker_logs" / (row["trial_id"] + ".log")
    with log.open("w") as stream:
        return subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()),
             "--worker", str(plan_path), row["trial_id"]],
            cwd=REPO_ROOT, env=worker_environment(device, threads),
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        )


def terminate_workers(active):
    """Terminate only subprocess groups owned by this scheduler, including loader workers."""
    for process, _, _ in active.values():
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    for process, _, _ in active.values():
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    # A worker may have exited before its DataLoader descendants. Clean up
    # the remaining owned groups, not any unrelated GPU processes.
    for process, _, _ in active.values():
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def load_objective(output, trial_id, plan):
    summary = json.loads((output / trial_id / "hpo_summary.json").read_text())
    if summary["seeds"] != plan["seeds"] or summary["split_seed"] != plan["split_seed"]:
        raise ValueError("Worker summary does not match planned seeds.")
    if summary["evaluation_metric"] != plan["fixed_parameters"]["evaluation_metric"]:
        raise ValueError("Worker summary does not match planned evaluation metric.")
    condition, = [c for c in plan["conditions"] if c["trial_id"] == trial_id]
    if not math.isclose(summary["learning_rate"], condition["learning_rate"], rel_tol=1e-12):
        raise ValueError("Worker summary does not match planned learning rate.")
    if len(summary["repetitions"]) != len(plan["seeds"]):
        raise ValueError("Incomplete worker repetitions.")
    objective = summary["objective"]
    score = objective["default"]
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid validation objective.")
    return objective


def schedule(plan, output):
    """Dynamic bounded GPU/CPU slot scheduler. One condition = all paired seeds."""
    plan_path = output / "experiment_plan.json"
    slots = plan["scheduler"]["device_slots"]
    threads = plan["scheduler"]["threads_per_job"]
    # Interleave devices rather than filling the first GPU before using the next.
    free = [device for i in range(max(slots.values())) for device, n in slots.items() if i < n]
    outcomes = [dict(condition, status="QUEUED") for condition in plan["conditions"]]
    pending = list(outcomes)
    active = {}
    status_path = output / "condition_results.json"
    write_json(status_path, outcomes)
    (output / "worker_logs").mkdir()
    try:
        while pending or active:
            while free and pending:
                device, row = free.pop(0), pending.pop(0)
                trial = row["trial_id"]
                row.update(status="RUNNING", device=device,
                           started_at=datetime.now().astimezone().isoformat(),
                           log=f"worker_logs/{trial}.log")
                try:
                    process = launch_condition(plan_path, row, device, threads)
                except OSError as exc:
                    row.update(status="FAILED", error=str(exc), finished_at=datetime.now().astimezone().isoformat())
                    free.append(device)
                else:
                    active[trial] = (process, row, time.monotonic())
                    row["pid"] = process.pid
                    print(f"{trial} started on {device} (PID {process.pid})", flush=True)
                write_json(status_path, outcomes)
            for trial, (process, row, started) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                row.update(exit_code=code, duration_seconds=time.monotonic() - started,
                           finished_at=datetime.now().astimezone().isoformat())
                if code != 0:
                    row.update(status="FAILED", error=f"Worker exit code {code}; see {row['log']}")
                else:
                    try:
                        objective = load_objective(output, trial, plan)
                        row.update(status="SUCCEEDED", validation_objective=objective)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        row.update(status="FAILED", error=str(exc))
                del active[trial]
                free.append(row["device"])
                write_json(status_path, outcomes)
                print(f"{trial}: {row['status']} ({len(active)} active, {len(pending)} queued)", flush=True)
            if active and not (free and pending):
                time.sleep(0.5)
    except BaseException:
        terminate_workers(active)
        for _, row, started in active.values():
            row.update(status="CANCELED", duration_seconds=time.monotonic() - started,
                       finished_at=datetime.now().astimezone().isoformat())
        for row in outcomes:
            if row["status"] in {"QUEUED", "RUNNING"}:
                row["status"] = "CANCELED"
        write_json(status_path, outcomes)
        raise
    if any(row["status"] != "SUCCEEDED" for row in outcomes):
        raise RuntimeError(f"Incomplete grid; inspect {status_path} and worker logs. No final ranking written.")
    ranked = sorted(outcomes, key=lambda row: -row["validation_objective"]["default"])
    write_json(output / "validation_ranking.json", ranked)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--worker":
        if len(argv) != 3:
            raise ValueError("Worker requires plan path and trial ID.")
        worker(Path(argv[1]).resolve(), argv[2])
        return
    args = parse_arguments(argv)
    plan = build_plan(args)
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    if not Path(plan["encoded_data"]).is_file():
        raise FileNotFoundError(plan["encoded_data"])
    group = "controlled_rsnn_" + generate_run_id()
    output = REPO_ROOT / "results" / group
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "experiment_plan.json", plan)
    print(f"Controlled experiment results: {output}", flush=True)
    # Convert a scheduler SIGTERM into normal cleanup, as for Ctrl-C.
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, interrupted)
    started = time.monotonic()
    timing = {"started_at": datetime.now().astimezone().isoformat(),
              "status": "RUNNING"}
    write_json(output / "scheduler_timing.json", timing)
    try:
        schedule(plan, output)
        timing["status"] = "SUCCEEDED"
    except BaseException:
        timing["status"] = "INCOMPLETE"
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
        timing.update(finished_at=datetime.now().astimezone().isoformat(),
                      wall_seconds=time.monotonic() - started)
        write_json(output / "scheduler_timing.json", timing)


if __name__ == "__main__":
    main()
