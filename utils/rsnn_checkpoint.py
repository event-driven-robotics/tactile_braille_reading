"""D08/D28/D29: versioned selected-model persistence, not training continuation.

Only primitive metadata and detached CPU master tensors are serialized. Normal
loads explicitly use weights_only=True; legacy executable pickle is not loaded.
A checkpoint is not a security sandbox or an authenticity signature.
"""
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import torch

from .classification_metrics import resolve_supervision
from .data_loader import PREPROCESSING_VERSION, _feature_maps
from .neuron_models import feedforward_layer, recurrent_layer, normalize_quantization_bits
from .rsnn_integrity import POLICY, require_precision
from .rsnn_rng import rng_scope

LEGACY_FORMAT = "tactile-braille-rsnn-selected-model-v1"
LEGACY_CONTRACT = "p3-d25-d27"
FORMAT = "tactile-braille-rsnn-selected-model-v2"
SCIENTIFIC_CONTRACT = "p3-d25-d27-d32"
KEYS = ("rec_ff_weights", "rec_rec_weights", "out_weights")
DTYPES = {"torch.float32": torch.float32, "torch.float64": torch.float64}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _identity(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def _number(value, name, *, optional=False, positive=False):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid {name}: {value!r}")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def _flag(value, name):
    if type(value) is not bool:
        raise ValueError(f"Invalid boolean {name}")
    return value


def _hex(value, prefix=""):
    return (isinstance(value, str) and value.startswith(prefix)
            and len(value) == len(prefix) + 64
            and all(c in "0123456789abcdef" for c in value[len(prefix):]))


def _mapping(params):
    p = params.get("preprocessing")
    if not isinstance(p, dict) or p.get("version") != PREPROCESSING_VERSION:
        raise ValueError("Checkpoint requires realized corrected preprocessing metadata")
    if p.get("channel_base") != 0 or p.get("time_unit") != "seconds" or p.get("time_origin") != "trial-relative":
        raise ValueError("Unsupported channel/time mapping")
    if p.get("time_boundary") != "decimal-shortest-roundtrip-half-open-floor":
        raise ValueError("Unsupported time boundary")
    if type(p.get("source_channel_base")) is not int or p["source_channel_base"] not in (0, 1):
        raise ValueError("Invalid source channel base")
    selected = p.get("selected_taxels")
    if (not isinstance(selected, list) or not selected
            or any(type(x) is not int or x < 0 for x in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("Invalid ordered taxel map")
    copies = _positive_int(params["nb_input_copies"], "input copies")
    try:
        base, expanded = _feature_maps(p["layout"], selected, copies)
    except (KeyError, TypeError) as exc:
        raise ValueError("Unknown feature layout") from exc
    if p.get("feature_map") != base or p.get("expanded_feature_map") != expanded:
        raise ValueError("Invalid feature/copy map")
    letters = list(params["letters"])
    if (len(letters) < 2 or any(not isinstance(x, str) or not x for x in letters)
            or len(set(letters)) != len(letters)
            or p.get("class_map") != [dict(class_id=i, letter=x) for i, x in enumerate(letters)]):
        raise ValueError("Invalid ordered class map")
    steps = _positive_int(params["data_steps"], "data steps")
    dt = _positive_int(p.get("bin_ms"), "bin milliseconds")
    duration = _positive_int(p.get("max_time_ms"), "duration")
    if (p.get("steps") != steps or steps != (duration+dt-1)//dt
            or p.get("simulation_horizon_ms") != steps*dt
            or float(params["time_step"]) != dt*.001
            or params.get("nb_inputs", len(base)) != len(base)
            or list(params.get("selected_channels", selected)) != selected):
        raise ValueError("Contradictory checkpoint grid or input dimensions")
    ident = _identity(p)
    if params.get("preprocessing_identifier") != ident:
        raise ValueError("Preprocessing fingerprint mismatch")
    dataset = params.get("dataset_identifier")
    if not _hex(dataset, "sha256:"):
        raise ValueError("Missing or invalid encoded dataset fingerprint")
    return json.loads(_json(p)), ident, dataset


def scientific_config(params):
    """Canonical realized forward/learning configuration; no mutable run state."""
    dtype = require_precision(dict(params), training=False)
    mapping, ident, dataset = _mapping(params)
    config = dict(
        dtype=str(dtype), nb_hidden=_positive_int(params["nb_hidden"], "hidden neurons"),
        nb_input_copies=params["nb_input_copies"], letters=list(params["letters"]),
        data_steps=params["data_steps"], time_step=float(params["time_step"]),
        preprocessing=mapping, preprocessing_identifier=ident, dataset_identifier=dataset,
        tau_mem=_number(params["tau_mem"], "tau_mem", positive=True),
        tau_mem_rec=_number(params["tau_mem_rec"], "tau_mem_rec", positive=True),
        tau_ratio=_number(params["tau_ratio"], "tau_ratio", positive=True),
        threshold_noise_std=_number(params.get("threshold_noise_std"), "noise", optional=True),
        spike_threshold=_number(params["spike_threshold"], "threshold", positive=True),
        gamma=_number(params.get("gamma"), "gamma", optional=True),
        lower_bound=_number(params.get("lower_bound"), "lower bound", optional=True),
        readout_bias=_number(params.get("readout_bias", 0.0), "readout bias"),
        ref_per_timesteps=params.get("ref_per_timesteps"),
        delayed_output=resolve_supervision(params, params["data_steps"]),
        quantize_weights=normalize_quantization_bits(params.get("quantize_weights")),
        eprop_mode=params.get("eprop_mode", "frenkel"),
    )
    for k in ("eprop", "linear_decay", "soft_reset", "synapse"):
        config[k] = _flag(params[k], k)
    config["allow_autapses"] = _flag(params.get("allow_autapses", False), "allow_autapses")
    for k in ("train_rec_ff", "train_rec_rec", "train_out_ff"):
        config[k] = _flag(params.get(k, True), k)
    if config["threshold_noise_std"] is not None and config["threshold_noise_std"] < 0:
        raise ValueError("Negative threshold noise")
    ref = config["ref_per_timesteps"]
    if ref is not None:
        _positive_int(ref, "refractory timesteps")
    if config["eprop_mode"] not in ("bellec", "frenkel"):
        raise ValueError("Unsupported e-prop mode")
    if config["eprop"] and (config["linear_decay"] or config["synapse"]):
        raise ValueError("Unsupported e-prop dynamics")
    return config


def _decays(config):
    dt = config["time_step"]
    alpha = float(np.exp(-dt/(config["tau_mem"]/config["tau_ratio"]))) if config["synapse"] else 0.0
    if config["linear_decay"]:
        return alpha, float(dt/config["tau_mem_rec"]), float(dt/config["tau_mem"])
    return alpha, float(np.exp(-dt/config["tau_mem_rec"])), float(np.exp(-dt/config["tau_mem"]))


def _layer_contract(config):
    alpha, hidden_beta, output_beta = _decays(config)
    noise = config["threshold_noise_std"]
    std = None if noise is None else config["spike_threshold"]*noise/100
    common = dict(alpha=alpha, use_synapse=alpha > 0, eprop=config["eprop"],
                  linear_decay=config["linear_decay"], gamma=config["gamma"],
                  spike_threshold=config["spike_threshold"], soft_reset=config["soft_reset"],
                  weight_variance=std, ref_per=config["ref_per_timesteps"])
    h = config["nb_hidden"]
    i = len(config["preprocessing"]["expanded_feature_map"])
    o = len(config["letters"])
    return [dict(common, beta=hidden_beta, nb_inputs=i, nb_neurons=h,
                 allow_autapses=config.get("allow_autapses", False)),
            dict(common, beta=output_beta, nb_inputs=h, nb_neurons=o)]


def _validate_layers(layers, config):
    if len(layers) != 2 or type(layers[0]) is not recurrent_layer or type(layers[1]) is not feedforward_layer:
        raise ValueError("Expected exact recurrent/readout layer types")
    for layer, expected in zip(layers, _layer_contract(config)):
        for name, value in expected.items():
            actual = getattr(layer, name, False if name == "allow_autapses" else None)
            if actual != value or (name == "allow_autapses" and type(actual) is not bool):
                raise ValueError(f"Layer configuration mismatch: {name}")
        if layer.dtype != DTYPES[config["dtype"]]:
            raise ValueError("Layer dtype mismatch")
    tensors = (layers[0].ff_weights, layers[0].rec_weights, layers[1].ff_weights)
    flags = [config[k] for k in ("train_rec_ff", "train_rec_rec", "train_out_ff")]
    if [t.requires_grad for t in tensors] != flags:
        raise ValueError("Layer trainability mismatch")
    expected_hidden = config["nb_hidden"]
    shapes = ((expected_hidden, len(config["preprocessing"]["expanded_feature_map"])),
              (expected_hidden, expected_hidden), (len(config["letters"]), expected_hidden))
    for tensor, shape in zip(tensors, shapes):
        if (type(tensor) is not torch.Tensor or tensor.layout != torch.strided
                or tensor.dtype != DTYPES[config["dtype"]] or tuple(tensor.shape) != shape):
            raise ValueError("Destination/master tensor shape or dtype mismatch")
    return tensors


def _validate_weights(weights, config):
    if type(weights) is not dict or set(weights) != set(KEYS):
        raise ValueError("Invalid checkpoint weight keys")
    h = config["nb_hidden"]
    shapes = ((h, len(config["preprocessing"]["expanded_feature_map"])),
              (h, h), (len(config["letters"]), h))
    for k, shape in zip(KEYS, shapes):
        t = weights[k]
        if (type(t) is not torch.Tensor or t.device.type != "cpu"
                or t.layout != torch.strided or t.dtype != DTYPES[config["dtype"]]
                or tuple(t.shape) != shape or t.requires_grad or not t.is_contiguous()):
            raise ValueError(f"Invalid checkpoint master tensor: {k}")
        if not bool(torch.isfinite(t).all()):
            raise FloatingPointError(f"Nonfinite checkpoint master: {k}")


def _weight_hashes(weights):
    return {k: hashlib.sha256(t.numpy().tobytes(order="C")).hexdigest()
            for k, t in weights.items()}


@dataclass(frozen=True)
class ModelCheckpoint:
    metadata: dict
    weights: dict


def _validate(checkpoint):
    if type(checkpoint) is not ModelCheckpoint:
        raise TypeError("Expected a validated selected-model checkpoint")
    m = checkpoint.metadata
    if (type(m) is not dict or set(m) != {"format", "scientific_contract", "integrity_policy",
            "kind", "repetition", "split_fingerprint", "split_seed", "config", "weight_sha256", "origin"}
            or (m["format"], m["scientific_contract"]) not in (
                (FORMAT, SCIENTIFIC_CONTRACT), (LEGACY_FORMAT, LEGACY_CONTRACT))
            or m["integrity_policy"] != POLICY or m["kind"] != "selected-model"):
        raise ValueError("Unknown or incompatible checkpoint schema")
    _positive_int(m["repetition"], "one-based source repetition")
    origin = m["origin"]
    if (type(origin) is not dict or set(origin) != {"run_id", "repository_commit", "repository_dirty", "migration"}
            or (origin["run_id"] is not None and type(origin["run_id"]) is not str)
            or (origin["repository_commit"] is not None and
                (type(origin["repository_commit"]) is not str or len(origin["repository_commit"]) != 40
                 or any(c not in "0123456789abcdef" for c in origin["repository_commit"])))
            or (origin["repository_dirty"] is not None and type(origin["repository_dirty"]) is not bool)):
        raise ValueError("Invalid source provenance")
    migration = origin["migration"]
    if migration is not None and (
            type(migration) is not dict or set(migration) != {"legacy_sha256", "parameters_sha256", "manifest_sha256"}
            or not all(_hex(v) for v in migration.values())):
        raise ValueError("Invalid trusted legacy migration provenance")
    if not _hex(m["split_fingerprint"], "ordered-source-membership-v2:"):
        raise ValueError("Missing source split identity")
    if type(m["split_seed"]) is not int or not 0 <= m["split_seed"] < 2**32:
        raise ValueError("Missing/invalid source split seed")
    config = m["config"]
    if not isinstance(config, dict) or config.get("dtype") not in DTYPES:
        raise ValueError("Unsupported checkpoint precision")
    rebuilt = scientific_config(dict(config, dtype_torch=DTYPES[config["dtype"]]))
    if m["format"] == LEGACY_FORMAT:
        # The validated v1 contract always disabled self-connections. Preserve
        # original metadata/hash, never reinterpret a v1 model as autaptic.
        rebuilt.pop("allow_autapses")
    if _json(config) != _json(rebuilt):
        raise ValueError("Noncanonical checkpoint scientific configuration")
    _validate_weights(checkpoint.weights, config)
    if m["weight_sha256"] != _weight_hashes(checkpoint.weights):
        raise ValueError("Master tensor checksum mismatch")
    return checkpoint


def capture_model(layers, params, repetition, *, migration=None):
    """Capture selected model metadata immediately for its own repetition."""
    config = scientific_config(params)
    _, hidden_beta, output_beta = _decays(config)
    for name, value in (("beta_mem_rec", hidden_beta), ("beta_mem", output_beta)):
        if name in params and params[name] != value:
            raise ValueError(f"Contradictory realized decay: {name}")
    tensors = _validate_layers(layers, config)
    weights = {k: t.detach().to(device="cpu", copy=True).contiguous()
               for k, t in zip(KEYS, tensors)}
    m = dict(format=FORMAT, scientific_contract=SCIENTIFIC_CONTRACT,
             integrity_policy=POLICY, kind="selected-model", repetition=repetition,
             split_fingerprint=params.get("split_fingerprint"), split_seed=params.get("split_seed"),
             config=config, weight_sha256=_weight_hashes(weights),
             origin=dict(run_id=params.get("run_id"), repository_commit=params.get("repository_commit"),
                         repository_dirty=params.get("repository_dirty"), migration=migration))
    return _validate(ModelCheckpoint(m, weights))


def _atomic_publish(path, writer):
    """Same-directory fsync and exclusive hard-link publication; no overwrite."""
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix="."+path.name+".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
    finally:
        os.unlink(temp)


def save_json_record(path, record):
    """Publish finite JSON run metadata without truncation or replacement."""
    _atomic_publish(path, lambda f: f.write((json.dumps(record, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()))


def save_model_checkpoint(path, checkpoint):
    _validate(checkpoint)
    _atomic_publish(path, lambda f: torch.save(
        {"metadata_json": _json(checkpoint.metadata), "weights": checkpoint.weights}, f))


def save_weight_export(path, weights):
    if set(weights) != set(KEYS):
        raise ValueError("Invalid weight export keys")
    for k, value in weights.items():
        if (not isinstance(value, np.ndarray) or value.dtype not in (np.float32, np.float64)
                or value.ndim != 2 or not np.isfinite(value).all()):
            raise ValueError(f"Invalid weight export {k}")
    _atomic_publish(path, lambda f: np.savez(f, **weights))


def load_model_checkpoint(path):
    """Restricted deserialization only. Never retry with weights_only=False."""
    # PyTorch itself registers some torch-internal types on import (nested
    # tensors, distributed layouts). Reject application-added globals.
    if any(not getattr(obj, "__module__", "").startswith("torch.")
           for obj in torch.serialization.get_safe_globals()):
        raise ValueError("Application safe-global allowlists are not permitted for checkpoint loading")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (type(payload) is not dict or set(payload) != {"metadata_json", "weights"}
            or type(payload["metadata_json"]) is not str):
        raise ValueError("Not a versioned selected-model checkpoint")
    metadata = json.loads(payload["metadata_json"])
    return _validate(ModelCheckpoint(metadata, payload["weights"]))


def require_compatible(checkpoint, params):
    _validate(checkpoint)
    wanted = scientific_config(params)
    saved = dict(checkpoint.metadata["config"])
    if checkpoint.metadata["format"] == LEGACY_FORMAT:
        saved["allow_autapses"] = False
    if _json(wanted) != _json(saved):
        different = sorted(k for k in saved if _json(saved[k]) != _json(wanted.get(k)))
        raise ValueError("Checkpoint scientific configuration mismatch: " + ", ".join(different))
    if (params.get("split_fingerprint") != checkpoint.metadata["split_fingerprint"]
            or params.get("split_seed") != checkpoint.metadata["split_seed"]):
        raise ValueError("Checkpoint source split mismatch; refusing potentially contaminated evaluation")
    return saved


def apply_checkpoint(layers, checkpoint, params):
    config = require_compatible(checkpoint, params)
    tensors = _validate_layers(layers, config)
    # All checks before modifying destination matrices.
    converted = [checkpoint.weights[k].to(t.device) for k, t in zip(KEYS, tensors)]
    with torch.no_grad():
        for dst, src in zip(tensors, converted):
            dst.copy_(src)


def require_source_success(source_results_dir):
    """A failure marker overrides otherwise readable checkpoint artifacts."""
    folder = Path(source_results_dir)
    if any(folder.glob("failed_rep_*.json")):
        raise ValueError("Source run has failure markers; refusing checkpoint restoration")


def source_split_seed(checkpoint, configured=None, *, explicit=False):
    """Reuse the source split; do not silently evaluate on training samples."""
    _validate(checkpoint)
    source = checkpoint.metadata["split_seed"]
    if explicit and configured is not None and configured != source:
        raise ValueError("Explicit split seed contradicts checkpoint source split")
    return source


def write_import_manifest(path, checkpoint, source_path, mode):
    _validate(checkpoint)
    if mode not in ("inference", "warm-start"):
        raise ValueError("Unsupported import mode")
    # Hash the canonical payload actually validated, not a mutable path reread.
    record = dict(mode=mode, source_path=str(source_path), exact_continuation=False,
                  source_metadata_sha256=_identity(checkpoint.metadata),
                  source_repetition=checkpoint.metadata["repetition"],
                  source_origin=checkpoint.metadata["origin"],
                  source_split_seed=checkpoint.metadata["split_seed"],
                  source_split_fingerprint=checkpoint.metadata["split_fingerprint"],
                  source_weight_sha256=checkpoint.metadata["weight_sha256"],
                  source_allow_autapses=checkpoint.metadata["config"].get("allow_autapses", False))
    _atomic_publish(path, lambda f: f.write((_json(record)+"\n").encode()))


def restore_model(checkpoint, params):
    """Reconstruct fresh layers and scratch state without consuming run RNG."""
    config = require_compatible(checkpoint, params)
    specs = _layer_contract(config)
    dtype = DTYPES[config["dtype"]]
    device = torch.device(params["device"])
    batch = _positive_int(params["batch_size"], "batch size")
    # Constructors only initialize disposable CPU weights with a private RNG.
    generator = torch.Generator(device="cpu").manual_seed(0)
    layers = []
    with rng_scope(initialization=generator):
        for cls, spec in zip((recurrent_layer, feedforward_layer), specs):
            kwargs = {k: spec[k] for k in ("nb_inputs", "nb_neurons", "alpha", "beta",
                      "eprop", "linear_decay", "ref_per", "gamma", "spike_threshold", "soft_reset")}
            kwargs.update(batch_size=batch, fwd_weight_scale=0.0, device=torch.device("cpu"),
                          dtype=dtype, weight_variance=config["threshold_noise_std"])
            if cls is recurrent_layer:
                kwargs["rec_weight_scale"] = 0.0
                kwargs["allow_autapses"] = spec["allow_autapses"]
            layer = cls(**kwargs)
            layer.device = device
            if hasattr(layer, "ref_per_tensor"):
                layer.ref_per_tensor = layer.ref_per_tensor.to(device)
            layers.append(layer)
    for k, layer, attr, flag in zip(KEYS, (layers[0], layers[0], layers[1]),
            ("ff_weights", "rec_weights", "ff_weights"),
            ("train_rec_ff", "train_rec_rec", "train_out_ff")):
        setattr(layer, attr, checkpoint.weights[k].to(device=device, copy=True).requires_grad_(config[flag]))
    _validate_layers(layers, config)
    # The e-prop readout uses this optional derived parameter in run_snn.
    params["beta_mem"] = specs[1]["beta"]
    params["beta_mem_rec"] = specs[0]["beta"]
    return layers
