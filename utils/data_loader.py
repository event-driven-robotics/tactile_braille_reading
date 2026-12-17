"""Versioned RSNN event import and deterministic, record-only data identity.

Only trusted local pickle files may be opened. Schema validation is not a
sandbox for pickle deserialization. Canonical physical and feature IDs are
zero-based. Source acquisition information is never returned as model input.
"""
import hashlib
import json
import logging
import pickle
from collections import Counter
from decimal import Decimal
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

from utils.encoding_provenance import json_value
from utils.classification_metrics import resolve_supervision
from utils.rsnn_integrity import require_precision

logger = logging.getLogger("braille_training")

SCHEMA_VERSION = 1
PREPROCESSING_VERSION = "rsnn-event-grid-v1"
AUDITED_FA_SA_HASH = "cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02"
FIELDS = {
    "fa-sa-rows": ("fa_spikes", "sa_spikes"),
    "on-off-rows": ("ON_spikes", "OFF_spikes"),
    "on-off-nested": ("events",),
}
STREAMS = {"fa-sa-rows": ("FA", "SA"),
           "on-off-rows": ("ON", "OFF"),
           "on-off-nested": ("ON", "OFF")}


def content_sha256(path):
    """Streaming SHA256; also used by producers for record-only provenance."""
    with Path(path).open("rb") as f:
        return _hash_stream(f)


def _hash_stream(f):
    digest = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _sequence(value, name):
    if isinstance(value, (str, bytes, dict)):
        raise ValueError(f"{name} must be a sequence")
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence") from exc


def event_schema(layout):
    if layout not in FIELDS:
        raise ValueError(f"Unknown event layout: {layout}")
    return dict(version=SCHEMA_VERSION, layout=layout, channel_base=0,
                time_unit="seconds", time_origin="trial-relative")


def _resolve_schema(data, params, checksum):
    encoding = params["encoding_type"]
    if encoding not in ("mechanoreceptor", "sigma-delta"):
        raise ValueError(f"Unsupported RSNN encoding_type: {encoding}")
    found = [layout for layout, fields in FIELDS.items() if any(k in data for k in fields)]
    if len(found) != 1:
        raise ValueError("Missing or ambiguous event schema")
    layout = found[0]
    if (layout == "fa-sa-rows") != (encoding == "mechanoreceptor"):
        raise ValueError("Event schema does not match encoding_type")
    if not all(k in data for k in FIELDS[layout]):
        raise ValueError("Incomplete event stream pair")
    meta = data.get("encoding_schema")
    explicit = params.get("source_channel_base")
    if explicit is not None:
        explicit = _integer(explicit, "source_channel_base")
        if explicit not in (0, 1):
            raise ValueError("source_channel_base must be 0 or 1")
    provenance = params.get("source_schema_provenance")
    if meta is not None:
        if not isinstance(meta, dict):
            raise ValueError("encoding_schema must be a mapping")
        # Version 1 is canonical. Historical one-based data uses the explicit
        # unversioned import declaration, not a purported canonical v1 file.
        expected = event_schema(layout)
        _integer(meta.get("version"), "encoding schema version", 1)
        _integer(meta.get("channel_base"), "encoding schema channel base")
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Unsupported or contradictory encoding_schema: {meta}")
        base, declaration = 0, "producer-schema-v1"
    elif layout == "on-off-nested":
        base, declaration = 0, "legacy nested zero-based positions"
    elif checksum == AUDITED_FA_SA_HASH and layout == "fa-sa-rows":
        base, declaration = 0, "P2e audited exact SHA256"
    else:
        if explicit is None or not isinstance(provenance, str) or not provenance.strip():
            raise ValueError("Unversioned row schema requires source_channel_base "
                             "and source_schema_provenance; never infer base from IDs")
        base, declaration = explicit, provenance.strip()
    if explicit is not None and explicit != base:
        raise ValueError("Explicit source base contradicts known schema/provenance")
    return layout, base, declaration, meta is None


def _rows(value, legacy_empty):
    a = np.asarray(value)
    if legacy_empty and a.shape == (0,):
        a = a.reshape(0, 2)
    if a.ndim != 2 or a.shape[1] != 2 or a.dtype.kind not in "iuf":
        raise ValueError("Event rows must be numeric (N,2) [time_seconds, taxel_id]")
    return a


def _nested_rows(value, nchan):
    channels = _sequence(value, "nested taxels")
    if len(channels) != nchan:
        raise ValueError("Inconsistent nested taxel count")
    rows = [[], []]
    for ch, pair in enumerate(channels):
        pair = _sequence(pair, "ON/OFF pair")
        if len(pair) != 2:
            raise ValueError("Each nested taxel must have exactly ON and OFF streams")
        for polarity, times in enumerate(pair):
            t = np.asarray(times)
            if t.ndim != 1 or t.dtype.kind not in "iuf":
                raise ValueError("Nested timestamps must be a numeric vector")
            rows[polarity].extend((v, ch) for v in t)
    return [np.asarray(r, dtype=float).reshape(-1, 2) for r in rows]


def _rasterize(streams, nchan, base, selected, layout, duration, dt, legacy_empty):
    num_steps = (duration + dt - 1) // dt
    raster = np.zeros((num_steps, 2 * len(selected)), dtype=np.bool_)
    taxel_to_local_index = {taxel_id: selected_taxel_index for selected_taxel_index, taxel_id in enumerate(selected)}
    counts = Counter(raw_rows=0, excluded_taxel=0, late_rows=0, collisions=0,
                     occupied_bins=0)
    end = Decimal(duration)
    for s, value in enumerate(streams):
        event_rows = _rows(value, legacy_empty)
        if not np.isfinite(event_rows).all():
            raise ValueError("Nonfinite event time or taxel ID")
        ids = event_rows[:, 1]
        if np.any(ids != np.trunc(ids)) or np.any(ids < base) or np.any(ids >= nchan + base):
            raise ValueError("Noninteger or out-of-range event taxel ID")
        if np.any(event_rows[:, 0] < 0):
            raise ValueError("Negative trial-relative event time")
        for t, source_taxel_id in event_rows:
            counts["raw_rows"] += 1
            taxel_id = int(source_taxel_id) - base
            # Decimal shortest round-trip representation of the stored value.
            # No rounding to nearest bin, epsilon snapping or origin shift.
            ms = Decimal(str(float(t))) * 1000
            if ms >= end:
                counts["late_rows"] += 1
                continue
            if taxel_id not in taxel_to_local_index:
                counts["excluded_taxel"] += 1
                continue
            time_bin_index = int(ms // dt)
            feature_index = taxel_to_local_index[taxel_id] + s * len(selected) if layout == "fa-sa-rows" else 2 * taxel_to_local_index[taxel_id] + s
            if raster[time_bin_index, feature_index]:
                counts["collisions"] += 1
            else:
                raster[time_bin_index, feature_index] = True
                counts["occupied_bins"] += 1
    return raster, dict(counts)


def _feature_maps(layout, selected, copies):
    streams = STREAMS[layout]
    pairs = ([(stream, taxel_id) for stream in streams for taxel_id in selected] if layout == "fa-sa-rows"
             else [(stream, taxel_id) for taxel_id in selected for stream in streams])
    feature_map = [dict(feature_id=base_feature_index, stream=stream, taxel_id=taxel_id)
                   for base_feature_index, (stream, taxel_id) in enumerate(pairs)]
    expanded = [dict(feature_id=copy_index * len(pairs) + base_feature_index, copy_id=copy_index, stream=stream, taxel_id=taxel_id)
                for copy_index in range(copies) for base_feature_index, (stream, taxel_id) in enumerate(pairs)]
    return feature_map, expanded


def load_and_extract(params: dict, file_name: str, letter_written: list) -> tuple:
    """Load supported event schemas, rasterize, and retain legacy split ratios.

    Params records content, preprocessing and ordered membership identities
    separately. Original acquisition provenance is optional, record-only and
    never used to change the split or returned samples. D23 supervision is validated against the realized grid.
    """
    require_precision(params, training=not params.get("inference_only", False))
    duration = _integer(params["max_time"], "max_time", 1)
    dt = _integer(params["time_bin_size"], "time_bin_size", 1)
    copies = _integer(params.get("nb_input_copies", 1), "nb_input_copies", 1)
    letters = _sequence(letter_written, "letters")
    if (not letters or any(not isinstance(s, str) or not s for s in letters)
            or len(set(letters)) != len(letters)):
        raise ValueError("Letters must be nonempty unique strings")

    with Path(file_name).open("rb") as f:
        checksum = _hash_stream(f)
        f.seek(0)
        data = pickle.load(f)
    if isinstance(data, pd.DataFrame):
        data = {k: data[k].tolist() for k in data.columns}
    elif isinstance(data, list):
        # Original utils/event_transform.py wrote a list of nested records.
        if not data or not all(isinstance(row, dict) and {"letter", "events"} <= row.keys() for row in data):
            raise ValueError("Invalid historical nested record list")
        fields = set(data[0])
        if any(set(row) != fields for row in data) or "encoding_schema" in fields:
            raise ValueError("Inconsistent historical nested record fields")
        data = {k: [row[k] for row in data] for k in fields}
    if not isinstance(data, dict):
        raise ValueError("Expected encoded mapping or legacy DataFrame")
    layout, base, declaration, legacy_empty = _resolve_schema(data, params, checksum)
    source_letters = _sequence(data["letter"], "source letters")
    n = len(source_letters)
    if not n or any(not isinstance(s, str) or not s for s in source_letters):
        raise ValueError("Invalid source labels")
    required = list(FIELDS[layout])
    if layout != "on-off-nested":
        required.append("taxel_data")
    for field in required + [k for k in ("timestamps", "trial_provenance") if k in data]:
        if len(data[field]) != n:
            raise ValueError(f"Inconsistent per-trial length: {field}")
    if layout == "on-off-nested":
        nchan = len(data["events"][0])
    else:
        shapes = [np.shape(a) for a in data["taxel_data"]]
        if any(len(s) != 2 or min(s) <= 0 for s in shapes):
            raise ValueError("taxel_data must have nonempty (time,taxel) shape")
        nchan = shapes[0][1]
        if any(s[1] != nchan for s in shapes):
            raise ValueError("Inconsistent taxel counts")
        if "timestamps" in data and any(np.shape(t) != (s[0],) for t,s in zip(data["timestamps"],shapes)):
            raise ValueError("Inconsistent timestamp and taxel sample lengths")
    if nchan <= 0:
        raise ValueError("No taxels")
    selection = params.get("selected_channels")
    selected = (list(range(nchan)) if selection is None else
                [_integer(v, "selected taxel") for v in _sequence(selection, "selected_channels")])
    if not selected or len(set(selected)) != len(selected) or max(selected) >= nchan:
        raise ValueError("Selected taxels must be nonempty, unique and in range")
    if not set(letters).issubset(source_letters):
        raise ValueError("Requested class missing from source")
    fmap, expanded = _feature_maps(layout, selected, copies)
    params.update(time_step=dt*.001, data_steps=(duration+dt-1)//dt,
                  nb_inputs=len(fmap), selected_channels=selected)
    params['delayed_output'] = resolve_supervision(params, params['data_steps'])
    data_rows, labels, source_ids = [], [], []
    counts = Counter()
    for row, letter in enumerate(source_letters):
        streams = (_nested_rows(data["events"][row], nchan) if layout == "on-off-nested"
                   else [data[k][row] for k in FIELDS[layout]])
        try:
            x, stats = _rasterize(streams, nchan, base, selected, layout, duration, dt, legacy_empty)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid event record at source row {row}: {exc}") from exc
        if letter in letters:
            data_rows.append(x)
            labels.append(letters.index(letter))
            source_ids.append(row)
            counts.update(stats)
    x = torch.from_numpy(np.stack(data_rows)).to(dtype=params["dtype_torch"])
    y = torch.tensor(labels, dtype=torch.long)
    source_ids = np.asarray(source_ids, dtype=np.int64)
    membership = np.arange(len(y), dtype=np.int64)
    seed = params.get("split_seed")
    if params["validation"]:
        tr, rem = train_test_split(membership, test_size=.30, shuffle=True, stratify=y, random_state=seed)
        va, te = train_test_split(rem, test_size=1/3, shuffle=True, stratify=y[rem], random_state=seed)
    else:
        tr, te = train_test_split(membership, test_size=.20, shuffle=True, stratify=y, random_state=seed)
        va = np.array([], dtype=np.int64)
    ds_train = TensorDataset(x[tr], y[tr])
    ds_validation = TensorDataset(x[va], y[va]) if params["validation"] else None
    ds_test = TensorDataset(x[te], y[te])

    preprocessing = dict(version=PREPROCESSING_VERSION, layout=layout, channel_base=0,
        source_channel_base=base, time_unit="seconds", time_origin="trial-relative",
        time_boundary="decimal-shortest-roundtrip-half-open-floor",
        max_time_ms=duration, bin_ms=dt, steps=params["data_steps"],
        simulation_horizon_ms=params["data_steps"]*dt,
        selected_taxels=selected, feature_map=fmap, expanded_feature_map=expanded,
        class_map=[dict(class_id=i, letter=s) for i,s in enumerate(letters)])
    ordered = {"train": source_ids[tr].tolist(), "validation": source_ids[va].tolist()}
    if params.get("validation_samples") and ds_validation is not None:
        ds_validation.validation_source_rows = tuple(ordered["validation"])
    params.update(dataset_identifier="sha256:"+checksum,
                  preprocessing=preprocessing, preprocessing_identifier=_identity(preprocessing),
                  split_fingerprint="ordered-source-membership-v2:"+_identity(
                      dict(dataset=checksum, classes=letters, ordered=ordered)),
                  split_source_rows=ordered, encoding_import=dict(layout=layout, source_base=base,
                      declaration=declaration, unversioned=legacy_empty),
                  event_counts=dict(counts))
    provenance = data.get("trial_provenance")
    if provenance is not None:
        for record in provenance:
            if not isinstance(record, dict):
                raise ValueError("Invalid trial provenance record")
            _integer(record.get("source_row_id"), "raw source row ID")
            h = record.get("source_sha256")
            if not isinstance(h, str) or len(h) != 64 or any(v not in "0123456789abcdef" for v in h):
                raise ValueError("Invalid raw source SHA256")
        provenance = json_value(provenance)
    params["record_provenance"] = dict(
        encoder_config=json_value(data.get("encoder_config")),
        status="provided" if provenance is not None else "unknown-historical-source",
        # Only train/validation provenance is persisted by this loader.
        train=None if provenance is None else [provenance[i] for i in ordered["train"]],
        validation=None if provenance is None else [provenance[i] for i in ordered["validation"]])
    if params.get("debug", False):
        for name, targets in (("all filtered", y), ("training", y[tr]),
                              ("validation", y[va]), ("test", y[te])):
            if len(targets):
                logger.debug("%s label counts: %s", name,
                             dict(zip(letters, torch.bincount(targets, minlength=len(letters)).tolist())))
    logger.info("Encoded data: %s, %s, %d train/%d validation, %s",
                params["dataset_identifier"], layout, len(tr), len(va), dict(counts))
    return ds_train, ds_validation, ds_test, y


DATA_MANIFEST_FIELDS = ("dataset_identifier", "preprocessing_identifier", "preprocessing",
                        "split_seed", "split_fingerprint", "split_source_rows",
                        "encoding_import", "event_counts", "record_provenance")


def write_data_manifest(params, results_dir, repetition):
    """Persist realized data identity after loading, not just pre-load CLI settings."""
    repetition = _integer(repetition, "repetition")
    manifest = {k: params.get(k) for k in DATA_MANIFEST_FIELDS}
    if not manifest["preprocessing_identifier"] or not manifest["dataset_identifier"]:
        raise ValueError("Cannot persist unrealized data identity")
    path = Path(results_dir) / f"data_manifest_rep_{repetition}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(json_value(manifest), f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    params["data_manifest_file"] = path.name
    return path
