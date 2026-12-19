"""D25/D27 precision and fail-closed numerical boundaries.

Checks never change master dtype, quantizer arithmetic, TF32 or autocast policy.
A failed update is rejected, not rolled back; callers must discard the run.
"""
import math
import json
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
import torch

POLICY = "rsnn-fp32-fp64-finite-v1"
SUPPORTED = (torch.float32, torch.float64)


def require_precision(params, *, training):
    dtype = params.get("dtype_torch", torch.float32)
    if dtype not in SUPPORTED:
        raise ValueError(f"Unsupported {'training' if training else 'inference'} dtype {dtype}: use FP32 or explicit FP64; native FP16/mixed precision is not certified.")
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise ValueError("Autocast is not certified by the RSNN precision policy.")
    params.setdefault("dtype_torch", dtype)
    return dtype


_FINITE_CHUNK_ELEMENTS = 1_048_576
_BOUNDED_ACTIVITY = ContextVar("rsnn_bounded_activity", default=False)


@contextmanager
def _bounded_activity_scope(*, enabled):
    """Select bounded validation only for the current activity check."""
    token = _BOUNDED_ACTIVITY.set(enabled)
    try:
        yield
    finally:
        _BOUNDED_ACTIVITY.reset(token)


def _activity_finite_flag(t):
    if not (type(t) is torch.Tensor and t.device.type == "cuda"
            and t.layout == torch.strided and t.dtype in SUPPORTED
            and t.numel() > _FINITE_CHUNK_ELEMENTS and t.is_contiguous()
            and not t.is_conj() and not t.is_neg()):
        return torch.isfinite(t).all()
    flat = t.view(-1)
    flag = torch.ones((), dtype=torch.bool, device=t.device)
    for start in range(0, flat.numel(), _FINITE_CHUNK_ELEMENTS):
        chunk = flat[start:start + _FINITE_CHUNK_ELEMENTS]
        flag.logical_and_(torch.isfinite(chunk).all())
    return flag


def finite_tensors(named, stage):
    """Combine scalar flags by device, synchronizing once per device/group."""
    groups = {}
    for name, value in named:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{stage}: missing tensor {name}")
        groups.setdefault(value.device, []).append((name, value.detach()))
    with torch.no_grad():
        for group in groups.values():
            if stage == "network activity" and _BOUNDED_ACTIVITY.get():
                flags = torch.stack([_activity_finite_flag(t) for _, t in group])
            else:
                flags = torch.stack([torch.isfinite(t).all() for _, t in group])
            if not bool(flags.all()):
                failed = [name for (name, _), ok in zip(group, flags.cpu().tolist()) if not ok]
                raise FloatingPointError(f"{stage}: non-finite " + ", ".join(failed))


def master_tensors(layers):
    if len(layers) != 2:
        raise ValueError("Expected two RSNN layers.")
    return [("input master", layers[0].ff_weights),
            ("recurrent master", layers[0].rec_weights),
            ("readout master", layers[1].ff_weights)]


def check_masters(layers, params, *, training):
    named = master_tensors(layers)
    # Explicitly constructed FP64 models are also an explicit dtype declaration.
    dtype = require_precision(dict(params, dtype_torch=params.get("dtype_torch", named[0][1].dtype)), training=training)
    for name, w in named:
        if w.dtype != dtype:
            raise ValueError(f"{name}: dtype {w.dtype} contradicts configured {dtype}; no implicit conversion")
    finite_tensors(named, "model masters")
    for i,layer in enumerate(layers):
        for key in ("alpha","beta","spike_threshold","weight_variance","gamma"):
            value = getattr(layer,key,None)
            if value is not None and not math.isfinite(float(value)):
                raise FloatingPointError(f"Non-finite layer {i} configuration: {key}")
    for key in ("lower_bound","beta_mem","beta_mem_rec","readout_bias"):
        value = params.get(key)
        if value is not None and not math.isfinite(float(value)):
            raise FloatingPointError(f"Non-finite forward configuration: {key}")


def check_batch(x, y, params, layers, *, training):
    # Synthetic evaluator hooks may have no layers; real run_snn requires two.
    dtype = require_precision(dict(params, dtype_torch=params.get("dtype_torch", x.dtype)), training=training)
    if x.dtype != dtype:
        raise ValueError(f"Input dtype {x.dtype} contradicts configured {dtype}")
    if x.ndim != 3 or min(x.shape) <= 0 or y.shape != x.shape[:1] or y.dtype != torch.long:
        raise ValueError("Invalid or empty input/target batch")
    if "data_steps" in params and x.shape[1] != params["data_steps"]:
        raise ValueError("Input timestep dimension contradicts simulation grid")
    classes = layers[1].ff_weights.shape[0] if layers else len(params.get("letters", ()))
    if bool((y < 0).any()) or (classes and bool((y >= classes).any())):
        raise ValueError("Target class ID out of range")
    finite_tensors([("input", x)], "batch")


def check_activity(out, recs, x, params, layers):
    if len(recs) < 3 or out.ndim != 3 or out.shape[:2] != x.shape[:2] or out.shape[-1] < 1:
        raise ValueError("Incomplete or malformed network activity")
    if any(t.ndim != 3 or t.shape[:2] != x.shape[:2] for t in recs):
        raise ValueError("Activity history is incomplete")
    if recs[0].shape != recs[1].shape or recs[2].shape != out.shape:
        raise ValueError("Activity history shapes disagree")
    if layers and (out.shape[-1] != layers[1].ff_weights.shape[0] or recs[0].shape[-1] != layers[0].ff_weights.shape[0]):
        raise ValueError("Activity neuron count contradicts model")
    if len(recs) == 5 and (recs[3].shape != recs[0].shape or recs[4].shape != out.shape):
        raise ValueError("Synaptic history shape mismatch")
    if len(recs) not in (3,5):
        raise ValueError("Unexpected activity history count")
    named = [("readout",out)] + [(f"history {i}",t) for i,t in enumerate(recs)]
    for i, layer in enumerate(layers):
        for attr in ("threshold_rec", "ref_per_tensor"):
            t = getattr(layer, attr, None)
            if t is not None:
                named.append((f"layer {i} {attr}",t))
    finite_tensors(named, "network activity")
    if any(t.dtype != x.dtype for t in (out,*recs)):
        raise ValueError("Activity dtype contradicts input dtype")


def check_update_inputs(loss, scores, named, optimizer):
    if any(w.requires_grad and w.grad is None for _,w in named):
        raise FloatingPointError("Missing trainable gradient before optimizer update")
    finite_tensors([("loss",loss),("scores",scores)] +
                   [(name+" gradient",w.grad) for name,w in named if w.requires_grad],
                   "before optimizer update")
    check_optimizer(optimizer)


def check_optimizer(optimizer, *, after_step=False):
    named = []
    for group in optimizer.param_groups:
        for key in ("lr","eps"):
            if not math.isfinite(float(group[key])):
                raise FloatingPointError(f"Non-finite optimizer {key}")
        if any(not math.isfinite(float(v)) for v in group["betas"]):
            raise FloatingPointError("Non-finite optimizer betas")
    for group in optimizer.param_groups:
        for i,w in enumerate(group["params"]):
            state = optimizer.state.get(w, {})
            if after_step or state:
                if not {"step", "exp_avg", "exp_inf"} <= state.keys():
                    raise RuntimeError("Incomplete Adamax state")
                for key in ("exp_avg", "exp_inf"):
                    v = state[key]
                    if not torch.is_tensor(v) or v.shape != w.shape or v.dtype != w.dtype or v.device != w.device:
                        raise ValueError(f"Invalid Adamax {key} tensor")
                if not torch.is_tensor(state["step"]) or state["step"].numel() != 1:
                    raise ValueError("Invalid Adamax step state")
                for key,v in state.items():
                    if torch.is_tensor(v):
                        named.append((f"optimizer {i} {key}",v))
                    elif isinstance(v, (float,int)) and not math.isfinite(v):
                        raise FloatingPointError(f"Non-finite optimizer state {key}")
    finite_tensors(named, "optimizer state")


def temporal_sum(activity):
    # Preserve native FP32/64 arithmetic. Narrow floating-point and integer
    # reductions use at least FP32 / exact int64 respectively.
    dtype = activity.dtype
    if activity.is_floating_point():
        dtype = torch.float64 if dtype == torch.float64 else torch.float32
        if activity.shape[1] > 2**24:
            dtype = torch.float64
    else:
        dtype = torch.int64
    return activity.sum(dim=1, dtype=dtype)


def probability_softmax(voltage):
    dtype = torch.float64 if voltage.dtype == torch.float64 else torch.float32
    return torch.softmax(voltage, dim=2, dtype=dtype)


def require_accuracy(value, stage):
    if not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
        raise FloatingPointError(f"{stage}: invalid accuracy")
    return value


def record_failure(results_dir, repetition, stage, error):
    """Explicit failure artifact, never a successful metric record."""
    path = Path(results_dir) / f"failed_rep_{repetition}.json"
    with path.open("x", encoding="utf-8") as f:
        json.dump(dict(status="FAILED", repetition=repetition, stage=stage,
                       error_type=type(error).__name__, error=str(error)), f, indent=2)
        f.write("\n")
