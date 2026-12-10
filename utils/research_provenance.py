"""Small, best-effort provenance and repetition wall-clock records."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def capture_runtime_provenance(params):
    """Describe the executing source checkout, never the later exporter."""
    root = Path(__file__).resolve().parents[1]
    try:
        def git(*args):
            return subprocess.run(["git", "-C", str(root), *args], check=True,
                                  capture_output=True, text=True, timeout=5).stdout.strip()
        params["repository_commit"] = git("rev-parse", "HEAD")
        params["repository_dirty"] = bool(git("status", "--porcelain", "--untracked-files=normal"))
    except (OSError, subprocess.SubprocessError):
        params.setdefault("repository_commit", None)
        params["repository_dirty"] = None
    import torch
    device = torch.device(params["device"])
    params["gpu_model"] = torch.cuda.get_device_name(device) if device.type == "cuda" else None


def write_repetition_timing(folder, repetition, started_at, started, setup_seconds,
                            training_seconds, evaluation_seconds, finalization_started,
                            *, seed=None):
    """Atomic sidecar, no test metrics, durations from a monotonic clock."""
    path = Path(folder) / f"repetition_timing_{repetition:03d}.json"
    end = time.perf_counter()
    record = {
        "repetition": repetition, "seed": seed, "started_at": started_at,
        "finished_at": utc_now(), "duration_seconds": end-started,
        "setup_seconds": setup_seconds, "training_call_seconds": training_seconds,
        "selected_model_evaluation_seconds": evaluation_seconds,
        "finalization_seconds": end-finalization_started,
        "timing_source": "measured_repetition",
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2)+"\n")
    tmp.replace(path)
