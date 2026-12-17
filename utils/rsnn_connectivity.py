"""D26: separate master, codebook and physically active connectivity."""
import json
from hashlib import sha256
import numpy as np
import torch

from .neuron_models import quantize_weight, normalize_quantization_bits
from .rsnn_checkpoint import _atomic_publish, scientific_config, KEYS


@torch.no_grad()
def connectivity(layers, bits):
    bits = normalize_quantization_bits(bits)
    masters = dict(zip(KEYS, (layers[0].ff_weights, layers[0].rec_weights, layers[1].ff_weights)))
    result = {}
    for key, tensor in masters.items():
        master_weights = tensor.detach()
        if not bool(torch.isfinite(master_weights).all()):
            raise FloatingPointError(f"Nonfinite connectivity master: {key}")
        quantized_weights = quantize_weight(master_weights, bits)
        mask = torch.ones_like(master_weights, dtype=torch.bool)
        if key == "rec_rec_weights":
            if master_weights.ndim != 2 or master_weights.shape[0] != master_weights.shape[1]:
                raise ValueError("Recurrent master must be square")
            if not getattr(layers[0], 'allow_autapses', False):
                mask.fill_diagonal_(False)
        result["master_"+key] = master_weights.cpu().numpy().copy()
        result["quantized_"+key] = quantized_weights.detach().cpu().numpy().copy()
        result["active_"+key] = (quantized_weights * mask).detach().cpu().numpy().copy()
        result["mask_"+key] = mask.cpu().numpy().copy()
    return result


def save_connectivity(path, layers, params, repetition):
    config = scientific_config(params)
    if config["allow_autapses"] != getattr(layers[0], "allow_autapses", False):
        raise ValueError("Connectivity autapse policy contradicts layer")
    metadata = dict(schema="rsnn-connectivity-v2", repetition=repetition,
                    allow_autapses=config["allow_autapses"],
                    representation="master/quantized/active/mask",
                    index_convention="zero-based receiver,sender",
                    quantize_weights=config["quantize_weights"],
                    preprocessing=config["preprocessing"],
                    preprocessing_identifier=config["preprocessing_identifier"],
                    dataset_identifier=config["dataset_identifier"],
                    split_fingerprint=params["split_fingerprint"])
    arrays = connectivity(layers, config["quantize_weights"])
    metadata["master_sha256"] = {key: sha256(arrays["master_"+key].tobytes()).hexdigest() for key in KEYS}
    arrays["metadata_json"] = np.array(json.dumps(metadata, sort_keys=True, allow_nan=False))
    _atomic_publish(path, lambda f: np.savez_compressed(f, **arrays))


def load_active_connectivity(path):
    """Deployment receives only physically active matrices and explicit masks."""
    from .data_loader import _identity
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata_json"].item())
        if meta.get("schema") == "rsnn-connectivity-v1" and "allow_autapses" not in meta:
            allow_autapses = False
        elif meta.get("schema") == "rsnn-connectivity-v2" and type(meta.get("allow_autapses")) is bool:
            allow_autapses = meta["allow_autapses"]
        else:
            raise ValueError("Unknown or invalid connectivity topology schema")
        if _identity(meta["preprocessing"]) != meta["preprocessing_identifier"]:
            raise ValueError("Connectivity mapping fingerprint mismatch")
        if set(data.files) != {"metadata_json"} | {prefix+k for k in KEYS for prefix in ("master_", "quantized_", "active_", "mask_")}:
            raise ValueError("Unexpected connectivity fields")
        active, masks = {}, {}
        shapes = []
        bits = normalize_quantization_bits(meta["quantize_weights"])
        for k in KEYS:
            w, q, a, m = [data[p+k] for p in ("master_", "quantized_", "active_", "mask_")]
            if (w.ndim != 2 or w.dtype not in (np.float32, np.float64)
                    or q.dtype != w.dtype or a.dtype != w.dtype or m.dtype != np.bool_
                    or w.shape != q.shape or w.shape != a.shape or w.shape != m.shape
                    or not all(np.isfinite(v).all() for v in (w,q,a))):
                raise ValueError("Invalid connectivity tensors")
            expected = np.ones(w.shape, dtype=bool)
            if k == "rec_rec_weights":
                if w.shape[0] != w.shape[1]:
                    raise ValueError("Nonsquare recurrent connectivity")
                if not allow_autapses:
                    np.fill_diagonal(expected, False)
            if not np.array_equal(m, expected) or not np.array_equal(a, q*m):
                raise ValueError("Invalid active connectivity/mask")
            if meta["master_sha256"][k] != sha256(w.tobytes()).hexdigest():
                raise ValueError("Connectivity master checksum mismatch")
            reference = quantize_weight(torch.from_numpy(w), bits).detach().numpy()
            if not np.array_equal(q, reference):
                raise ValueError("Invalid quantized connectivity")
            active[k], masks[k] = a.copy(), m.copy()
            shapes.append(w.shape)
        h = shapes[1][0]
        if (shapes[0] != (h,len(meta["preprocessing"]["expanded_feature_map"]))
                or shapes[2] != (len(meta["preprocessing"]["class_map"]),h)):
            raise ValueError("Connectivity dimensions contradict mappings")
    return active, masks, meta
