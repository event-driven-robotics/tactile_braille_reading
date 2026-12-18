"""CI02 focused checks of the actual production clamp and a test-only bypass.

The CI02e primitive probe remains immutable. These tests reuse its fixture
matrix and scalar oracle, but exercise the actual production implementation.
Native comparisons are scoped to the qualified 2.13.0 release. The independent
boundary test is suitable for later separately approved cross-version checks.
"""
import math

import pytest
import torch

from scripts.research import rsnn_ci02_primitive_probe as primitive
from utils.neuron_models import _MembraneClampMin

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]
DTYPES = [torch.float32, torch.float64]
BOUNDS = [-0.5, 0.5, 0.0, -0.0, -0.1, 0.1]


def production(x, bound):
    return _MembraneClampMin.apply(x, bound)


def experimental_bypass(x, bound):
    # Test-only alternative, NOT installed in either production layer.
    if not torch.is_grad_enabled() or not x.requires_grad:
        return torch.clamp_min(x, bound)
    return production(x, bound)


def require_snapshot_exact(actual, expected, context):
    for key in ("shape", "dtype", "device", "stride", "bits"):
        assert actual[key] == expected[key], (context, key, actual, expected)


def compare_matrix(device, dtype, bound, candidate, monkeypatch):
    assert str(torch.__version__).split("+", 1)[0] == "2.13.0"
    monkeypatch.setattr(primitive, "OPS",
                        {"native": primitive.native, "candidate": candidate})
    count = 0
    for kind, x, h in primitive.fixtures(dtype, device, bound):
        for layout in ("contiguous", "noncontiguous"):
            a, g = (x, h) if layout == "contiguous" else (x.T, h.T)
            for mode in ("grad", "no_grad", "no_requires_grad", "inference"):
                if kind == "invalid_upstream" and mode != "grad":
                    continue
                context = (device, str(dtype), repr(bound), kind, layout, mode)
                oracle, rows = primitive.run_case(a, g, bound, mode)
                ref, obs = rows["native"], rows["candidate"]
                assert "error" not in ref, (context, ref)
                assert "error" not in obs, (context, obs)
                assert ref["graph_expected"] and obs["graph_expected"], context
                require_snapshot_exact(obs["input"], ref["input"], context)
                require_snapshot_exact(obs["forward"], ref["forward"], context)
                if mode == "grad":
                    require_snapshot_exact(obs["gradient"], ref["gradient"], context)
                else:
                    assert obs["gradient"] is None, context
                if kind == "finite":
                    # Independent mathematical oracle, not a signed-zero bit
                    # oracle. Native bit preservation is required above.
                    for key in ("forward", "gradient"):
                        if oracle[key] is not None:
                            assert [float(v) for v in obs[key]["values"]] == [
                                float(v) for v in oracle[key]["values"]], (context, key)
                count += 1
    assert count == 18


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bound", BOUNDS, ids=["neg", "pos", "poszero", "negzero",
                                              "rounded-neg", "rounded-pos"])
def test_production_primitive_matrix(device, dtype, bound, monkeypatch):
    compare_matrix(device, dtype, bound, production, monkeypatch)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bound", BOUNDS, ids=["neg", "pos", "poszero", "negzero",
                                              "rounded-neg", "rounded-pos"])
def test_experimental_bypass_matrix(device, dtype, bound, monkeypatch):
    compare_matrix(device, dtype, bound, experimental_bypass, monkeypatch)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_independent_inclusive_backward(device, dtype):
    x = torch.tensor([-0.75, -0.5, -0.25, math.nan, -math.inf, math.inf],
                     dtype=dtype, device=device, requires_grad=True)
    h = torch.tensor([2., -3., 4., 5., math.inf, -7.],
                     dtype=dtype, device=device)
    y = production(x, -0.5)
    grad, = torch.autograd.grad(y, x, h)
    assert torch.isnan(y[3])
    expected_y = torch.tensor([-0.5, -0.5, -0.25, -0.5, math.inf],
                              dtype=dtype, device=device)
    assert torch.equal(y[[0, 1, 2, 4, 5]], expected_y)
    assert torch.equal(grad, torch.tensor([0., -3., 4., 0., 0., -7.],
                                         dtype=dtype, device=device))
