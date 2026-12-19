"""Future P6a.1 worker: primitives only, no training or production dispatch."""
import argparse
import functools
import importlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time

from scripts.research import rsnn_p6a_core as c


def append(path, obj):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")
        f.flush()


def progress(out, label):
    path = out / "progress.json"
    tmp = out / "progress.tmp"
    tmp.write_text(json.dumps(dict(label=label, monotonic=time.monotonic())))
    tmp.replace(path)


def bank(np, dtype, nominal, kind):
    """Fixed 48-value bank: 17 specials, nine edges, 14 random, eight rounding probes."""
    dt = np.dtype(dtype).type
    center = dt(nominal if kind == "nominal" else nominal * (0.75 if kind == "positive" else -0.25))
    n = dt(nominal)
    info = np.finfo(dt)
    sub = np.nextafter(dt(0), dt(1))
    special = [dt(0), dt(-0.0), info.tiny, -info.tiny, sub, -sub, info.max, -info.max,
               dt(np.inf), dt(-np.inf), dt(np.nan), dt(1), dt(-1), n, -n, center, -center]
    edges = []
    for edge in (dt(center-n), center, dt(center+n)):
        edges.extend([np.nextafter(edge, dt(-np.inf)), edge, np.nextafter(edge, dt(np.inf))])
    rng = np.random.default_rng(20261219)
    random = np.asarray(rng.uniform(float(center)-2*nominal, float(center)+2*nominal, 14), dtype=dt)
    pool = np.asarray(rng.uniform(float(center)-nominal, float(center)+nominal, 8192), dtype=dt)
    delta = np.subtract(pool, center, dtype=dt)
    quotient = np.divide(delta, n, dtype=dt)
    reciprocal = np.multiply(delta, dt(1.0/nominal), dtype=dt)
    direct = np.maximum(dt(1)-np.abs(quotient), dt(0))
    alternative = np.maximum(dt(1)-np.abs(reciprocal), dt(0))
    witnesses = pool[direct != alternative]
    if nominal != 1.0:
        c.require(len(witnesses) >= 8, "insufficient independent rounding-sensitive probes")
        chosen = witnesses[:8]
    else:
        chosen = pool[:8]  # unity-division control
    result = np.asarray([*special, *edges, *random, *chosen], dtype=dt)
    c.require(result.size == c.BANK_SIZE, "bank size")
    return result, float(center), int(len(witnesses))


def tensor_bytes(t, torch):
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes().hex()


def meta(t, torch, version=False):
    if not isinstance(t, torch.Tensor):
        return dict(type=type(t).__name__, repr=repr(t))
    ans = dict(type=type(t).__name__, shape=list(t.shape), stride=list(t.stride()),
               offset=t.storage_offset(), storage_bytes=t.untyped_storage().nbytes(),
               dtype=str(t.dtype), device=str(t.device), layout=str(t.layout),
               requires_grad=t.requires_grad, is_conj=t.is_conj(), is_neg=t.is_neg(),
               bytes=tensor_bytes(t, torch))
    if version:
        ans["version"] = t._version
    return ans


def rng_state(torch):
    return [tensor_bytes(torch.get_rng_state(), torch),
            *[tensor_bytes(t, torch) for t in torch.cuda.get_rng_state_all()]]


def fixture(torch, np, device, dtype, group, case):
    (geom, b, h), nominal, _ = group
    kind, chunk, surface = case
    fault = surface if kind == "fault" else None
    if fault:
        kind, chunk, surface = "nominal", 0, "frenkel_none"
    values, center, witnesses = bank(np, str(dtype).split(".")[-1], nominal, kind)
    start = chunk*b*h
    selected = np.resize(values[start:start+b*h], b*h).reshape(b, h).copy()
    dense = torch.tensor(selected, dtype=dtype, device=device)
    backing = dense
    if geom == "native_stride":
        backing = torch.full((b, 5, h), -9.0, device=device, dtype=dtype)
        backing[:, 2, :].copy_(dense)
        voltage = backing[:, 2, :]
        c.require(voltage.stride() == (5*h, 1) and voltage.storage_offset() == 2*h,
                  "native view geometry mismatch")
    else:
        voltage = dense
    actual = None if kind == "nominal" else torch.tensor(center, device=device, dtype=dtype)
    mode = "bellec" if surface.startswith("bellec") else "frenkel"
    mask = (torch.arange(b*h, device=device).reshape(b,h) % 3 == 0) if surface.endswith("_mask") else None
    params = {"gamma": 0.37}
    if fault:
        if fault.startswith("nominal_"):
            nominal = {"nominal_zero": 0.0, "nominal_negative": -1.0, "nominal_inf": float("inf"),
                       "nominal_nan": float("nan"), "nominal_type": "bad"}[fault]
        elif fault == "gamma_missing":
            params = {}
        elif fault == "gamma_bad":
            params = {"gamma": "bad"}
        elif fault == "mask_dtype":
            mask = torch.zeros((b,h), dtype=dtype, device=device)
        elif fault == "mask_shape":
            mask = torch.zeros((b,h+1), dtype=torch.bool, device=device)
        elif fault == "threshold_shape":
            actual = torch.zeros((b,h+1), dtype=dtype, device=device)
        elif fault == "voltage_type":
            voltage = "bad"
    return voltage, nominal, actual, params, mode, mask, backing, surface, witnesses


class Backend:
    """Delegate unchanged registered backend; count real graph execution, not wrapper calls."""
    def __init__(self, torch, lookup, arm, group, out):
        self.torch = torch
        self.delegate = lookup("eager" if arm == "D" else "inductor")
        self.arm, self.group, self.out = arm, group, out
        self.compiles = self.calls = 0

    def __call__(self, gm, inputs):
        self.compiles += 1
        c.require(self.compiles == 1, "unexpected new graph/recompile in declared specialization")
        started = time.monotonic()
        append(self.out/"graphs.jsonl", dict(event="backend_enter", arm=self.arm,
               group=self.group, fx_code=gm.code, inputs=[str(type(v)) for v in inputs]))
        fn = self.delegate(gm, inputs)
        c.require(callable(fn), "backend returned no callable")
        append(self.out/"graphs.jsonl", dict(event="backend_return", arm=self.arm,
               group=self.group, seconds=time.monotonic()-started,
               callable_type=str(type(fn)), module=getattr(fn, "__module__", None)))

        @functools.wraps(fn)
        def executed(*args, **kwargs):
            self.calls += 1
            return fn(*args, **kwargs)
        return executed


def qualification(args):
    out = args.out
    progress(out, "environment")
    # The existing qualified fingerprint check is reused, without changing its code.
    from scripts.research.run_rsnn_memory_m2c_feasibility import environment
    environment(out)
    import numpy as np
    import torch
    from torch._dynamo.backends.registry import lookup_backend
    from torch._dynamo.utils import counters
    from torch._inductor import config as ic
    from torch._dynamo import config as dc
    c.require(torch.cuda.device_count() == 1, "expected exactly one qualified GPU")
    c.require(dc.suppress_errors is False and ic.triton.cudagraphs is False,
              "fallback or CUDA graph capture enabled")
    sig = inspect.signature(torch.compile)
    c.require({"backend", "fullgraph", "dynamic"} <= set(sig.parameters), "compile signature unavailable")
    for name in ("eager", "inductor"):
        c.require(callable(lookup_backend(name)), "registered backend unavailable: " + name)
    toolchain = {name: shutil.which(name) for name in ("gcc", "g++", "cc", "c++")}
    c.require(toolchain["gcc"] and toolchain["g++"], "qualified host toolchain unavailable")
    for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH",
              "TMPDIR", "TORCH_EXTENSIONS_DIR", "TORCH_HOME"):
        p = Path(os.environ[k])
        c.require(p.is_dir() and p.is_relative_to(out/"cache"), "cache not isolated: "+k)
    (out/"capabilities.json").write_text(json.dumps(dict(signature=str(sig), toolchain=toolchain,
        suppress_errors=dc.suppress_errors, cudagraphs=ic.triton.cudagraphs,
        matmul_precision=torch.get_float32_matmul_precision(), cuda_tf32=torch.backends.cuda.matmul.allow_tf32,
        threads=torch.get_num_threads(), config=str(torch.__config__.show())), sort_keys=True))
    device = torch.device("cpu" if args.device == "cpu" else "cuda:0")
    dtype = getattr(torch, args.dtype)
    raw = args.reference.read_bytes()
    src = c.sources(raw)
    train = importlib.import_module("utils.train_snn")
    original = train._eprop_spike_derivative
    c.require(inspect.getsource(original).strip() == src["reference_wrapper"].strip()
              and train.BELLEC_PSEUDO_DERIVATIVE_DAMPENING == 0.3, "runtime source mismatch")
    initial_rng = rng_state(torch)
    (out/"initial_rng.json").write_text(json.dumps(initial_rng))
    initial_breaks = sum(counters.get("graph_break", {}).values())
    total_graphs = total_calls = 0
    with torch.no_grad():
        for group in c.groups():
            refs = {}
            for arm in c.ARMS:
                progress(out, f"setup {group} {arm}")
                ref_leaf, leaf = c.functions(src, torch, np, tag=f"{group}_{arm}")
                backend = None
                if arm in ("D", "I"):
                    backend = Backend(torch, lookup_backend, arm, group, out)
                    # Explicit default mode; no alternate options, fallback or whole-loop capture.
                    leaf = torch.compile(leaf, backend=backend, fullgraph=True, dynamic=False)
                wrapper = original if arm == "R" else c.functions(
                    src, torch, np, compiled_leaf=leaf, tag=f"{group}_{arm}")
                for case in c.cases(group, arm):
                    key = c.key(group, arm, case)
                    progress(out, repr(key))
                    v, nominal, threshold, params, mode, mask, backing, surface, witnesses = fixture(
                        torch, np, device, dtype, group, case)
                    inputs = (v, threshold, mask, backing)
                    before = [meta(t, torch, version=True) for t in inputs]
                    scalar_before = [repr(nominal), repr(params), mode]
                    rng_before = rng_state(torch)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    old_calls = backend.calls if backend else 0
                    started = time.monotonic()
                    error = value = None
                    try:
                        if surface == "leaf":
                            value = ref_leaf(v, nominal, threshold) if arm == "R" else leaf(
                                v, nominal, nominal if threshold is None else threshold)
                        else:
                            value = wrapper(v, nominal, params, mode, mask, threshold)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                    except Exception as exc:
                        error = [type(exc).__name__, str(exc)]
                    elapsed = time.monotonic()-started
                    after = [meta(t, torch, version=True) for t in inputs]
                    scalar_after = [repr(nominal), repr(params), mode]
                    rng_after = rng_state(torch)
                    aliases = None
                    if value is not None:
                        aliases = [value.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                                   for t in inputs if isinstance(t, torch.Tensor)]
                    calls = backend.calls-old_calls if backend else 0
                    science = dict(inputs=before, inputs_after=after,
                                   scalars=scalar_before, scalars_after=scalar_after,
                                   output=None if value is None else meta(value, torch),
                                   error=error, source_unchanged=before==after and scalar_before==scalar_after,
                                   aliases=aliases, rng_unchanged=rng_before==rng_after,
                                   rng_before_sha256=c.sha(json.dumps(rng_before).encode()),
                                   rng_after_sha256=c.sha(json.dumps(rng_after).encode()), witnesses=witnesses)
                    append(out/"cases.jsonl", dict(key=key, science=science, graph_calls=calls,
                                                 elapsed_seconds=elapsed))
                    c.require(science["source_unchanged"] and rng_before == rng_after == initial_rng,
                              "input or RNG mutation")
                    c.require((case[0] == "fault") == (error is not None), "unexpected fault/success")
                    c.require(error is not None or (type(value) is torch.Tensor and not any(aliases)),
                              "output ownership/type mismatch")
                    if arm == "R":
                        refs[case] = science
                    else:
                        c.require(science == refs[case], "exact scientific mismatch: "+repr(key))
                    expected_calls = int(backend is not None and not (
                        case[0] == "fault" and case[2].startswith("nominal_")))
                    c.require(calls == expected_calls, "compiled graph execution count mismatch")
                    c.require(sum(counters.get("graph_break", {}).values()) == initial_breaks,
                              "graph break observed")
                    c.require(dc.suppress_errors is False and ic.triton.cudagraphs is False,
                              "compiler settings changed")
                if backend:
                    c.require(backend.compiles == 1, "no actual backend compilation")
                    total_graphs += backend.compiles
                    total_calls += backend.calls
    final_rng = rng_state(torch)
    (out/"final_rng.json").write_text(json.dumps(final_rng))
    c.require(total_graphs == 24 and final_rng == initial_rng, "graph inventory or RNG mismatch")
    (out/"worker_complete.json").write_text(json.dumps(dict(graphs=total_graphs,
        graph_calls=total_calls, graph_breaks=0, counters={k:dict(v) for k,v in counters.items()},
        rng_unchanged=True), sort_keys=True))
    progress(out, "complete")


def main():
    if sys.flags.optimize:
        raise RuntimeError("no optimized Python")
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--dtype", choices=("float32", "float64"), required=True)
    p.add_argument("--execute-approved", action="store_true", required=True)
    qualification(p.parse_args())


if __name__ == "__main__":
    main()
