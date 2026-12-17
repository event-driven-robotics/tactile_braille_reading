"""D07: named, explicitly scoped RNG streams; no RNG state on layer objects.

Seed derivation is versioned and independent of Python's process-local hash.
Production training uses persistent generators within a run; evaluation
replays a fixed, purpose-specific realization unless a different seed is
explicitly requested. Low-level layer callers may supply a scope themselves.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from numbers import Integral
from pathlib import Path
import secrets

import torch

VERSION = "rsnn-rng-v1"
_SCOPE = ContextVar("rsnn_rng_scope", default={})


def seed_value(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < 2**64:
        raise ValueError("RNG seed must be an unsigned 64-bit integer.")
    return int(value)


def derive_seed(master, role):
    master = seed_value(master)
    return int.from_bytes(hashlib.sha256(
        f"{VERSION}:{master}:{role}".encode("utf-8")).digest()[:8], "big") % 2**63


def master_seed(params):
    for key in ("rng_master_seed", "repetition_seed", "seed"):
        if params.get(key) is not None:
            return seed_value(params[key])
    # Direct programmatic calls remain reproducible after torch.manual_seed.
    # This reads the initial seed, not the mutable state.
    return seed_value(torch.initial_seed())


def run_seed(params):
    return secrets.randbits(63) if params.get("seed") is None else seed_value(params["seed"])


def begin_repetition(params, master, repetition, *, split_seed=None, explicit_seed=None):
    """Make repetitions independent of preceding training/evaluation/plotting."""
    seed = derive_seed(master, f"repetition:{repetition}") if explicit_seed is None else seed_value(explicit_seed)
    params.update(rng_run_seed=master, rng_master_seed=seed, repetition_seed=seed,
                  rng_policy=VERSION)
    # Retain an explicit user split; record a realized independent seed otherwise.
    params["split_seed"] = (derive_seed(seed, "split") % 2**32
                            if split_seed is None else split_seed)
    params.pop("rng_training_state", None)
    params.pop("rng_initialization_state", None)
    params.pop("rng_manifest_file", None)


class RNGStreams:
    """Named torch.Generator instances with JSON-compatible state snapshots.

    State restoration is same-backend/version dependent. It is not a full
    training checkpoint (optimizer, iterator, etc. are separate).
    """
    def __init__(self, master):
        self.master = seed_value(master)
        self.generators = {}

    def generator(self, role, device="cpu"):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        key = (role, str(device))
        if key not in self.generators:
            g = torch.Generator(device=device)
            g.manual_seed(derive_seed(self.master, role))
            self.generators[key] = g
        return self.generators[key]

    def state_dict(self):
        return dict(version=VERSION, master_seed=self.master, streams=[
            dict(role=role, device=device, seed=derive_seed(self.master, role),
                 state=g.get_state().cpu().tolist())
            for (role, device), g in sorted(self.generators.items())])

    @classmethod
    def from_state_dict(cls, data):
        if data.get("version") != VERSION:
            raise ValueError("Unsupported RNG state version.")
        streams = cls(data["master_seed"])
        for entry in data["streams"]:
            role, device = entry["role"], entry["device"]
            if (role, device) in streams.generators or entry["seed"] != derive_seed(streams.master, role):
                raise ValueError("Duplicate or incompatible RNG stream.")
            values = entry["state"]
            if not isinstance(values, list) or not values or any(
                type(v) is not int or not 0 <= v <= 255 for v in values
            ):
                raise ValueError("Invalid RNG state bytes.")
            streams.generator(role, device).set_state(torch.tensor(values, dtype=torch.uint8))
        return streams


@contextmanager
def rng_scope(**roles):
    """Override only named roles; restore outer scope even on exceptions."""
    token = _SCOPE.set({**_SCOPE.get(), **roles})
    try:
        yield
    finally:
        _SCOPE.reset(token)


def current_generator(role):
    return _SCOPE.get().get(role)


def noise_enabled():
    return _SCOPE.get().get("noise_enabled", True)


def evaluation_params(params, purpose):
    return dict(params, rng_evaluation_purpose=purpose)


def evaluation_streams(params, default_purpose):
    policy = params.get("evaluation_noise", "configured")
    if policy not in ("configured", "disabled"):
        raise ValueError("evaluation_noise must be configured or disabled.")
    purpose = params.get("rng_evaluation_purpose", default_purpose)
    if not isinstance(purpose, str) or not purpose:
        raise ValueError("Evaluation purpose must be a nonempty string.")
    explicit = params.get("evaluation_seed")
    # Explicit seed changes the replay across all purposes but does not collapse
    # the purpose namespaces into a single stream.
    master = master_seed(params) if explicit is None else seed_value(explicit)
    seed = derive_seed(master, f"evaluation:{purpose}")
    return RNGStreams(seed), policy == "configured"


@contextmanager
def evaluation_scope(params, purpose):
    streams, enabled = evaluation_streams(params, purpose)
    device = torch.device(params["device"])
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    # Explicit generators cover the actual RSNN. The fork additionally guards
    # incidental global torch RNG use by custom evaluation hooks.
    with torch.random.fork_rng(devices=devices), rng_scope(
        noise=streams.generator("noise"), tie=streams.generator("tie"),
        loader=streams.generator("loader"), noise_enabled=enabled
    ):
        yield


def write_rng_manifest(params, results_dir, repetition):
    """Record realized seeds and generator states, not continuation state."""
    path = Path(results_dir) / f"rng_manifest_rep_{repetition}.json"
    replay_seeds = {}
    for purpose in ("classification", "trace", "train_epoch", "selection", "train_final", "test_final", "trace_train", "trace_test"):
        replay, _ = evaluation_streams(evaluation_params(params, purpose), purpose)
        replay_seeds[purpose] = {role: derive_seed(replay.master, role) for role in ("noise", "tie", "loader")}
    manifest = dict(version=VERSION, run_seed=params.get("rng_run_seed"),
                    evaluation_role_seeds=replay_seeds,
                    torch_version=str(torch.__version__),
                    repetition_seed=master_seed(params), split_seed=params.get("split_seed"),
                    evaluation_noise=params.get("evaluation_noise", "configured"),
                    evaluation_seed=params.get("evaluation_seed"),
                    evaluation_replay="fixed seed derived from master and purpose; fresh per call",
                    initialization=params.get("rng_initialization_state"),
                    training=params.get("rng_training_state"),
                    exact_continuation=False)
    with path.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write("\n")
    params["rng_manifest_file"] = path.name
    return path
