"""S1: explicit causal-sum traces, exact pinned eager comparison, failure order.

The original final-gradient oracle remains unmodified. Exact tests require the
baseline source exported by the S1 runner; ordinary CI still runs independent
trace and failure tests. No production helper is used by the independent oracle.
"""
import ast
import inspect
import os
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from scripts.tests.test_corrected_eprop import DEVICES, DTYPES, MODES, finite_sum_oracle
from utils import train_snn as training

CONFIGS = [(True, False, False), (False, True, False),
           (True, False, True), (False, True, True)]
FLAGS = list(product((False, True), repeat=3))
FIELDS = ("state_derivative_traces", "filtered_eligibility_traces",
          "filtered_hidden_spikes", "previous_hidden_spikes", "psi_prev")


def fixture(device, dtype, mode, config, flags=(True, True, True), implicit=False):
    soft, clamped, autapses = config
    def tensor(x):
        return torch.tensor(x, dtype=dtype, device=device)
    x = tensor([[[2, 0, 1], [1, 2, 0]], [[3, 1, 0], [0, 1, 2]],
                [[1, 2, 0], [2, 0, 1]], [[0, 1, 2], [1, 0, 1]]])
    z = tensor([[[1, 0], [0, 1]], [[0, 0], [1, 0]],
                [[0, 1], [0, 0]], [[1, 0], [0, 1]]])
    v = tensor([[[3, 1], [1, 3]], [[0, .5], [1, 0]],
                [[.5, 1], [0, .25]], [[3, 1], [1, 3]]])
    theta = tensor([2, 0, -.25, 2])
    gate = torch.ones_like(z, dtype=torch.bool)
    if clamped:
        gate[1, 0, 0] = False
        gate[2, 1, 1] = False
    ref = torch.zeros_like(gate)
    ref[1, 0, 1] = True
    ref[2, 1, 0] = True
    prob = tensor([[[.25, .75], [.75, .25]], [[.5, .5], [.25, .75]],
                   [[.75, .25], [.5, .5]], [[.5, .5], [.75, .25]]])
    y = tensor([[0, 1], [1, 0]])
    math = [tensor([[.5, -.5, .25], [.75, 0, -.25]]),
            tensor([[.5, -.25], [.25, -.5]]),
            tensor([[1, -.5], [-1, .5]])]
    targets = tuple(w if implicit else w.clone() for w in math)
    for w, enabled in zip(targets, flags):
        w.requires_grad_(enabled)
        w.grad = torch.full_like(w, .125)
    params = dict(eprop=True, eprop_mode=mode, soft_reset=soft, allow_autapses=autapses,
                  lower_bound=0. if clamped else None, threshold_noise_std=1.,
                  beta_mem_rec=.5, beta_mem=.25, gamma=2., delayed_output=2,
                  eprop_lr_layer=(.7, 1.3, 1.1))
    args = dict(expanded_input_history=x, readout_probability_history=prob,
                one_hot_targets=y, nominal_threshold=2., hidden_pre_reset_membrane_history=v,
                hidden_spike_history=z, input_math_weights=math[0],
                recurrent_math_weights=math[1], readout_math_weights=math[2],
                params=params, grad_targets=None if implicit else targets,
                refractory_mask=ref, clamp_gate=gate if clamped else None,
                realized_threshold=theta)
    return args, targets, gate


def explicit_trace_oracle(x, v, z, p, y, wo, gate, ref, theta, nominal, mode,
                          soft, K, multipliers, beta, kappa, gamma, diagonal):
    """Independent E/F/R and unmasked per-step gradient prefixes (zero start)."""
    T, B, I = x.shape
    H, C = z.shape[-1], p.shape[-1]
    widths = (I, H)
    E = [np.zeros((T, B, H, D)) for D in widths]
    F = [np.zeros_like(e) for e in E] if mode == "bellec" else [None, None]
    psi = (0.3 / nominal if mode == "bellec" else gamma) * np.maximum(
        0., 1. - np.abs((v - theta[:, None, None]) / nominal))
    psi[ref] = 0.
    R = np.zeros_like(z)
    contributions = [np.zeros((T, H, I)), np.zeros((T, H, H)), np.zeros((T, C, H))]
    for t, b, j in product(range(T), range(B), range(H)):
        R[t, b, j] = sum(kappa ** (t-s) * z[s, b, j] for s in range(t+1))
        for family, D in enumerate(widths):
            for i in range(D):
                terms = []
                for s in range(t+1):
                    q = x[s, b, i] if family == 0 else (z[s-1, b, i] if s else 0.)
                    coef = float(gate[s, b, j]) * q
                    for u in range(s+1, t+1):
                        J = beta * (1. if soft else 1. - z[u-1, b, j])
                        if diagonal is not None:
                            J += diagonal[j] * psi[u-1, b, j]
                        coef *= float(gate[u, b, j]) * J
                    terms.append(coef)
                E[family][t, b, j, i] = sum(terms)
                if mode == "bellec":
                    F[family][t, b, j, i] = sum(
                        kappa ** (t-u) * psi[u, b, j] * E[family][u, b, j, i]
                        for u in range(t+1))
        if t < (0 if K in (None, 0) else T-K):
            continue
        error = p[t, b] - y[b]
        signal = sum(error[c] * wo[c, j] for c in range(C))
        for family, D in enumerate(widths):
            for i in range(D):
                eligibility = (F[family][t, b, j, i] if mode == "bellec"
                               else psi[t, b, j] * E[family][t, b, j, i])
                contributions[family][t, j, i] += multipliers[family] * signal * eligibility
        for c in range(C):
            contributions[2][t, c, j] += multipliers[2] * error[c] * R[t, b, j]
    return E, F, R, psi, [np.cumsum(g, axis=0) for g in contributions]


def clone(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, (tuple, list)):
        return tuple(clone(v) for v in value)
    if isinstance(value, dict):
        return {k: clone(v) for k, v in value.items()}
    return value


def snapshot(values, targets):
    return tuple(clone(values.get(k)) for k in FIELDS) + (clone([w.grad for w in targets]),)


def exact(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor)
        assert (a.dtype, a.device, a.shape) == (b.dtype, b.device, b.shape)
        # Compare actual floating representation, including signed zeros.
        assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                           b.contiguous().reshape(-1).view(torch.uint8))
    elif isinstance(a, (tuple, list)):
        assert isinstance(b, (tuple, list)) and len(a) == len(b)
        for x, y in zip(a, b):
            exact(x, y)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            exact(a[k], b[k])
    else:
        assert a == b


def candidate_trace(args, targets, monkeypatch):
    seen = []
    step = training._step_eprop
    signature = inspect.signature(step)
    def observe(*a, **kw):
        bound = signature.bind(*a, **kw).arguments
        step(*a, **kw)
        state = bound["state"]
        seen.append(snapshot(vars(state), targets))
    with monkeypatch.context() as m:
        m.setattr(training, "_step_eprop", observe)
        assert training.grads_batch(**args) is None
    return seen


def pinned_function():
    path = os.environ.get("RSNN_S1_BASELINE")
    if not path:
        pytest.skip("S1 runner supplies immutable integrated eager source")
    source = Path(path).read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == "grads_batch")
    lines = source.splitlines()
    end_line = next(i+1 for i in range(node.lineno-1, node.end_lineno)
                    if lines[i].strip() == "previous_hidden_spikes = current_hidden_spikes")
    ns = dict(vars(training))
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
    return ns["grads_batch"], end_line


def eager_trace(fn, end_line, args, targets):
    seen = []
    code = fn.__wrapped__.__code__
    def trace(frame, event, arg):
        if frame.f_code is code:
            if event == "line" and frame.f_lineno == end_line:
                values = dict(frame.f_locals)
                values["previous_hidden_spikes"] = values["current_hidden_spikes"]
                seen.append(snapshot(values, targets))
            return trace
        return None
    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        assert fn(**args) is None
    finally:
        sys.settrace(previous)
    return seen


def arrays(args, gate):
    def arr(t):
        return t.detach().cpu().numpy().astype(np.float64)
    p = args["params"]
    diagonal = arr(args["recurrent_math_weights"]).diagonal() if p["allow_autapses"] else None
    return (arr(args["expanded_input_history"]), arr(args["hidden_pre_reset_membrane_history"]),
            arr(args["hidden_spike_history"]), arr(args["readout_probability_history"]),
            arr(args["one_hot_targets"]), arr(args["readout_math_weights"]),
            gate.cpu().numpy(), args["refractory_mask"].cpu().numpy(),
            arr(args["realized_threshold"]), args["nominal_threshold"], p["eprop_mode"],
            p["soft_reset"], p["delayed_output"], p["eprop_lr_layer"],
            p["beta_mem_rec"], p["beta_mem"], p["gamma"], diagonal)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("config", CONFIGS)
def test_independent_trace_prefixes(device, dtype, mode, config, monkeypatch):
    args, targets, gate = fixture(device, dtype, mode, config)
    E, F, R, psi, prefixes = explicit_trace_oracle(*arrays(args, gate))
    final = finite_sum_oracle(*arrays(args, gate))
    seen = candidate_trace(args, targets, monkeypatch)
    assert len(seen) == 4
    tol = dict(rtol=3e-5, atol=3e-6) if dtype == torch.float32 else dict(rtol=1e-10, atol=1e-12)
    def close(t, expected):
        np.testing.assert_allclose(t.detach().cpu().numpy(), expected, **tol)
    factorized = config == (True, False, False)
    for t, (e, f, r, prev, old_psi, grad) in enumerate(seen):
        for j in range(2):
            close(e[j], E[j][t, :, 0, :] if factorized else E[j][t])
            if mode == "bellec":
                close(f[j], F[j][t])
            else:
                assert f[j] is None
        close(r, R[t])
        if config[2]:
            close(old_psi, psi[t])
        else:
            assert old_psi is None
        exact(prev, args["hidden_spike_history"][t])
        for j in range(3):
            close(grad[j], prefixes[j][t] + .125)
    for j in range(3):
        expected = final[j] + .125
        if j == 1 and not config[2]:
            np.fill_diagonal(expected, 0.)
        close(targets[j].grad, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("flags", FLAGS)
@pytest.mark.parametrize("config", CONFIGS)
def test_exact_pinned_eager(device, dtype, mode, flags, config, monkeypatch):
    fn, line = pinned_function()
    # Both ownership paths; actual P5 native quantizer is also covered by existing tests.
    implicit = config == (True, False, False)
    a, ta, _ = fixture(device, dtype, mode, config, flags, implicit)
    b, tb, _ = fixture(device, dtype, mode, config, flags, implicit)
    olda, oldb = [w.grad for w in ta], [w.grad for w in tb]
    rng = torch.random.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(device).clone() if device != "cpu" else None
    sa = eager_trace(fn, line, a, ta)
    sb = candidate_trace(b, tb, monkeypatch)
    assert len(sa) == len(sb) == (4 if any(flags) else 0)
    exact(sa, sb)
    exact([w.grad for w in ta], [w.grad for w in tb])
    for enabled, wa, wb, ga, gb in zip(flags, ta, tb, olda, oldb):
        assert (wa.grad is ga) == (wb.grad is gb) == enabled
        assert (wa.grad is None) == (wb.grad is None) == (not enabled)
    for s in sb:
        for i in range(2):
            assert (s[0][i] is not None) == flags[i]
            assert (s[1][i] is not None) == (flags[i] and mode == "bellec")
        assert (s[2] is not None) == flags[2]
        assert (s[4] is not None) == (config[2] and any(flags[:2]))
    exact([w.detach() for w in ta], [w.detach() for w in tb])
    if any(flags):
        oa = torch.optim.Adamax([w for w in ta if w.requires_grad], lr=.01)
        ob = torch.optim.Adamax([w for w in tb if w.requires_grad], lr=.01)
        oa.step()
        ob.step()
        exact([w.detach() for w in ta], [w.detach() for w in tb])
        exact(oa.state_dict(), ob.state_dict())
    exact(rng, torch.random.get_rng_state())
    if cuda_rng is not None:
        exact(cuda_rng, torch.cuda.get_rng_state(device))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fault", ["threshold", "autapses", "late", "all_frozen"])
def test_standalone_failure_order(mode, fault, monkeypatch):
    flags = (False, False, False) if fault == "all_frozen" else (True, True, False)
    def exercise(fn):
        args, targets, _ = fixture("cpu", torch.float64, mode, (False, True, False), flags)
        targets[0].grad = None
        before = [w.grad for w in targets]
        original = training._eprop_spike_derivative
        calls = 0
        def inject(*a, **kw):
            nonlocal calls
            calls += 1
            if fault == "late" and calls == 4:
                raise RuntimeError("injected late surrogate failure")
            return original(*a, **kw)
        if fault == "threshold":
            args["nominal_threshold"] = 0.
        if fault in ("autapses", "all_frozen"):
            args["params"]["allow_autapses"] = "invalid"
        with monkeypatch.context() as m:
            m.setattr(training, "_eprop_spike_derivative", inject)
            # Pinned function is loaded after injection, to share identical fault hook.
            actual = fn()
            if fault == "all_frozen":
                assert actual(**args) is None
                error = None
            else:
                with pytest.raises((ValueError, RuntimeError)) as caught:
                    actual(**args)
                error = (type(caught.value).__name__, str(caught.value))
        if fault == "threshold":
            assert targets[0].grad is None and targets[2].grad is before[2]
        elif fault == "all_frozen":
            assert all(w.grad is None for w in targets)
        else:
            assert targets[0].grad is not None and targets[2].grad is None
            assert targets[1].grad is before[1]
            if fault == "late":
                # Finalization must not have cleared the preexisting diagonal.
                assert torch.count_nonzero(targets[1].grad.diagonal()) > 0
                assert calls == 4
        return error, clone([w.grad for w in targets]), calls
    got = exercise(lambda: training.grads_batch)
    if os.environ.get("RSNN_S1_BASELINE"):
        exact(got, exercise(lambda: pinned_function()[0]))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
def test_exact_native_training_replay(device, mode, monkeypatch):
    """Reuse the accepted tiny RNG fixture; inspect actual Adamax moments too."""
    from torch.utils.data import DataLoader
    from scripts.tests.test_rsnn_rng_contract import training_arm
    from utils import validate_snn as validation
    eager, _ = pinned_function()
    candidate = training.grads_batch
    original_step = torch.optim.Adamax.step
    candidate_step = training._step_eprop
    def loader(*a, **kw):
        kw.update(num_workers=0, pin_memory=False)
        return DataLoader(*a, **kw)
    def arm(fn, expect_candidate):
        steps, optimizer_states = [], []
        count = 0
        def observe_optimizer(opt, *a, **kw):
            result = original_step(opt, *a, **kw)
            optimizer_states.append(clone(opt.state_dict()))
            return result
        def observe_eligibility(*a, **kw):
            nonlocal count
            count += 1
            return candidate_step(*a, **kw)
        def observe_grads(**kw):
            steps.append(int(kw["expanded_input_history"].shape[1]))
            return fn(**kw)
        with monkeypatch.context() as m:
            m.setattr(training, "DataLoader", loader)
            m.setattr(validation, "DataLoader", loader)
            m.setattr(training, "grads_batch", observe_grads)
            m.setattr(training, "_step_eprop", observe_eligibility)
            m.setattr(torch.optim.Adamax, "step", observe_optimizer)
            record = training_arm(mode, device, 20., "expected_accuracy", False, monkeypatch)
        assert steps == [4, 3] * 3 and len(optimizer_states) == 6
        assert count == (48 if expect_candidate else 0)
        return record, optimizer_states
    baseline = arm(eager, False)
    extracted = arm(candidate, True)
    exact(baseline, extracted)
