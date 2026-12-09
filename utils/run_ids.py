"""Allocate experiment artifact directories safely for concurrent training."""

import os
from datetime import datetime


def generate_run_id() -> str:
    """Return a local timestamp (microseconds) followed by the process ID."""
    return f"{datetime.now():%Y%m%d_%H%M%S_%f}_{os.getpid()}"


def create_run_directories(
    params: dict, run_id: str | None = None
) -> tuple[str, str, str, str, str]:
    """Return the run ID and figure, model, result and log directories.

    Reserve the results directory for automatic IDs before creating the other
    artifact directories. mkdir creates shared parents safely and fails rather
    than reusing an existing automatic results directory. Explicit IDs (e.g.
    NNI trial names) keep their caller-defined behavior.
    """
    automatic = not run_id
    run_id = run_id or generate_run_id()
    figures_dir = os.path.join(params["fig_path"], run_id)
    models_dir = os.path.join(params["model_path"], run_id)
    results_dir = os.path.join(params["results_path"], run_id)
    logs_dir = os.path.join(params["log_path"], run_id)

    os.makedirs(results_dir, exist_ok=not automatic)
    for directory in (figures_dir, models_dir, logs_dir):
        os.makedirs(directory, exist_ok=True)

    return run_id, figures_dir, models_dir, results_dir, logs_dir
