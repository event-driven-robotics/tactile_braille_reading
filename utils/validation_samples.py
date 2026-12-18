"""Validation-only same-forward sample journal, version 2 (encoded source rows)."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from torch.utils.data import Dataset, TensorDataset

from .classification_metrics import resolve_supervision


def validate_sample_configuration(params, *, enabled=None):
    value = params.get("validation_samples", False)
    if type(value) is not bool:
        raise ValueError("validation_samples must be boolean.")
    if enabled is None:
        enabled = value
    if enabled and (not params.get("validation") or params.get("inference_only") or
                    params.get("evaluation_metric") != "expected_accuracy"):
        raise ValueError("Validation samples require expected-accuracy training with validation.")
    return value


def validation_identity(dataset, params):
    """Bind the canonical loader's exact validation membership to the data identity."""
    if type(dataset) is not TensorDataset or not hasattr(dataset, "validation_source_rows"):
        raise ValueError("Missing validation membership IDs from the canonical loader.")
    ids = list(dataset.validation_source_rows)
    targets = dataset.tensors[1].detach().cpu().tolist()
    labels = list(params["letters"])
    ordered = params.get("split_source_rows")
    dataset_id = params.get("dataset_identifier")
    preprocessing = params.get("preprocessing_identifier")
    split = params.get("split_fingerprint")
    if (not isinstance(dataset_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", dataset_id)
            or not isinstance(preprocessing, str) or not re.fullmatch(r"[0-9a-f]{64}", preprocessing)
            or not isinstance(ordered, dict) or set(ordered) != {"train", "validation"}
            or ordered["validation"] != ids or not ids or len(ids) != len(targets)
            or len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids)
            or len(labels) < 2 or len(set(labels)) != len(labels)
            or any(type(y) is not int or not 0 <= y < len(labels) for y in targets)):
        raise ValueError("Invalid validation sample identity or class order.")
    canonical = dict(dataset=dataset_id.removeprefix("sha256:"), classes=labels, ordered=ordered)
    expected = "ordered-source-membership-v2:" + hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if split != expected:
        raise ValueError("Validation split fingerprint does not match ordered source membership.")
    return ids


class IndexedValidationDataset(Dataset):
    """Carry the real encoded source-row ID with each validation example.

    Only used with capture enabled. No changes to the underlying two model tensors.
    """
    def __init__(self, dataset, source_rows):
        self.dataset = dataset
        self.source_rows = tuple(source_rows)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, y = self.dataset[index]
        return x, y, self.source_rows[index]


def validation_sample_writer(path, dataset, params, repetition):
    """One exclusive, contiguous record per validation selection epoch."""
    validate_sample_configuration(params, enabled=True)
    ids = validation_identity(dataset, params)
    targets = dataset.tensors[1].detach().cpu().tolist()
    labels = list(params["letters"])
    metadata = {
        "sample_schema_version": 2, "sample_id_kind": "encoded_source_row",
        "split": "validation", "split_fingerprint": params["split_fingerprint"],
        "dataset_identifier": params["dataset_identifier"],
        "preprocessing_identifier": params["preprocessing_identifier"],
        "classification_window_steps": int(resolve_supervision(params, params["data_steps"]) or 0),
        "class_labels": labels, "repetition": repetition,
        "seed": params.get("repetition_seed"), "repository_commit": params.get("repository_commit"),
        "score_type": "summed_membrane_softmax" if params.get("eprop") else "output_spike_count",
        "sample_ids": ids, "targets": targets,
    }
    path = Path(path)
    with path.open("x", encoding="utf-8"):
        pass
    next_epoch = 1

    def append(epoch, sample):
        nonlocal next_epoch
        if epoch != next_epoch:
            raise ValueError("Noncontiguous validation sample epoch.")
        if sample.get("sample_ids") != ids or sample.get("targets") != targets:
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
