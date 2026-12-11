"""Opt-in validation-only, epoch-aligned sample records (no inference passes)."""
import json
from pathlib import Path

import numpy as np


def validation_sample_writer(path, dataset, params, repetition):
    """Write one complete record per epoch, using the existing evaluation order.

    Sample IDs are filtered dataset indices, scoped by the split fingerprint.
    Never pass train/test datasets or use this writer for final model evaluation.
    """
    if (not params.get("validation") or params.get("inference_only") or
            params.get("evaluation_metric") != "expected_accuracy"):
        raise ValueError("Validation samples require expected-accuracy training with validation.")
    if dataset is None or not hasattr(dataset, "validation_sample_ids"):
        raise ValueError("Missing validation membership IDs.")
    ids = list(dataset.validation_sample_ids)
    targets = dataset.tensors[1].detach().cpu().tolist()
    labels = list(params["letters"])
    split = params.get("split_fingerprint")
    if (not isinstance(split, str) or not split or not ids or len(ids) != len(targets)
            or len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids)
            or len(labels) < 2 or len(set(labels)) != len(labels)
            or any(type(y) is not int or not 0 <= y < len(labels) for y in targets)):
        raise ValueError("Invalid validation sample identity or class order.")
    path = Path(path)
    metadata = {
        "sample_schema_version": 1, "split": "validation",
        "split_fingerprint": split, "dataset_identifier": params.get("dataset_identifier"),
        "class_labels": labels, "repetition": repetition,
        "seed": params.get("repetition_seed"),
        "repository_commit": params.get("repository_commit"),
        "score_type": "summed_membrane_softmax" if params.get("eprop") else "output_spike_count",
        "sample_ids": ids, "targets": targets,
    }
    # Exclusive create, like the aggregate journal: no accidental resume append.
    with path.open("x", encoding="utf-8"):
        pass
    next_epoch = 1

    def append(epoch, sample):
        nonlocal next_epoch
        if epoch != next_epoch:
            raise ValueError("Noncontiguous validation sample epoch.")
        if sample["targets"] != targets:
            raise ValueError("Validation evaluation order/labels changed.")
        fields = ("scores", "expected_correctness", "margin", "nll", "hidden_spikes_mean")
        if np.asarray(sample["scores"]).shape != (len(ids), len(labels)):
            raise ValueError("Unexpected validation score shape.")
        if any(np.asarray(sample[k]).shape != (len(ids),) for k in fields[1:]):
            raise ValueError("Unexpected validation statistic shape.")
        record = {**metadata, "epoch": epoch, **{k: sample[k] for k in fields}}
        line = json.dumps(record, allow_nan=False, separators=(",", ":"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
        next_epoch += 1

    return append
