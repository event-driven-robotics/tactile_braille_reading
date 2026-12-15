"""Record-only provenance for newly encoded trials (D24)."""
import hashlib
import math
import pickle
from pathlib import Path

import numpy as np


def trusted_raw_source(path):
    """Hash and deserialize the same trusted local raw source stream."""
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        f.seek(0)
        data = pickle.load(f)
    fields = ("letter", "taxel_data", "timestamp")
    n = len(data["letter"])
    for key in fields + ("experiment_name", "repetition", "perturbation"):
        if key in data and len(data[key]) != n:
            raise ValueError(f"Inconsistent raw source length: {key}")
    return data, h.hexdigest()


def json_value(value):
    """Convert NumPy scalars/arrays and paths to JSON-compatible metadata."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        # Preserve nonfinite source metadata explicitly; never feed it to learning.
        return value if math.isfinite(value) else {"nonfinite": str(value)}
    raise TypeError(f"Unsupported source metadata type: {type(value).__name__}")


def trial_record(data, path, checksum, row):
    record = {"source_file": Path(path).name, "source_sha256": checksum,
              "source_row_id": int(row)}
    for key in ("experiment_name", "repetition", "perturbation"):
        if key not in data:
            record[key] = None
        else:
            column = data[key]
            record[key] = json_value(column.iloc[row] if hasattr(column, "iloc") else column[row])
    return record
