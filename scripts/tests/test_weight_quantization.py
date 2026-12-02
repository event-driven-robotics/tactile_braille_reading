"""Tests for symmetric weight quantization and its STE."""
import logging
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from utils.neuron_models import (
    configure_weight_quantization,
    normalize_quantization_bits,
    quantization_max_code,
    quantize_weight,
)


@pytest.mark.parametrize("bits, count", [(2, 3), (3, 7), (4, 15), (8, 255)])
def test_symmetric_levels(bits, count):
    m = quantization_max_code(bits)
    x = torch.linspace(-1.0, 1.0, 8193, dtype=torch.float64)
    q = quantize_weight(x, bits)
    assert torch.unique(q).numel() == count
    assert q[0] == -1 and q[-1] == 1 and q[len(q)//2] == 0
    torch.testing.assert_close(q, -q.flip(0), atol=0, rtol=0)
    torch.testing.assert_close(q * m, torch.round(q * m))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("bits", [1, 2, 4, 8, 16, 32, 53, 64])
def test_clipping_dtype_and_gradient(bits, dtype):
    x = torch.tensor([-2., -0.3, 0., 0.3, 2.], dtype=dtype, requires_grad=True)
    q = quantize_weight(x, bits)
    assert q.dtype == dtype and torch.isfinite(q).all()
    assert q[0] == -1 and q[-1] == 1
    assert q[2] == (1 if bits == 1 else 0)
    torch.testing.assert_close(q[:2], -q[3:].flip(0), atol=0, rtol=0)
    q.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


@pytest.mark.parametrize("value, expected", [(None, None), (False, None),
    (True, 8), ("None", None), ("8", 8), (1, 1), (64, 64)])
def test_normalization(value, expected):
    assert normalize_quantization_bits(value) == expected


@pytest.mark.parametrize("value", [0, -1, 65, 1.5, "invalid"])
def test_invalid_bit_depth(value):
    with pytest.raises(ValueError):
        normalize_quantization_bits(value)


def test_disabled_and_metadata():
    x = torch.tensor([2., 0.23], requires_grad=True)
    assert quantize_weight(x, None) is x
    params = {"quantize_weights": True, "possible_weights": "old grid"}
    configure_weight_quantization(params, logging.getLogger(__name__))
    assert params["quantize_weights"] == 8
    assert params["weight_quantization"]["nominal_levels"] == 255
    assert "possible_weights" not in params
    params["quantize_weights"] = None
    configure_weight_quantization(params, logging.getLogger(__name__))
    assert params["weight_quantization"] is None


def test_binary_codebook_and_metadata():
    x = torch.tensor([-2., -0.01, 0., 0.01, 2.], requires_grad=True)
    q = quantize_weight(x, 1)
    torch.testing.assert_close(q, torch.tensor([-1., -1., 1., 1., 1.]))
    assert torch.unique(q).numel() == 2
    q.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    params = {"quantize_weights": 1}
    configure_weight_quantization(params, logging.getLogger(__name__))
    metadata = params["weight_quantization"]
    assert metadata["scheme"] == "symmetric_binary"
    assert metadata["nominal_levels"] == 2
    assert metadata["nominal_step"] == 2
    assert metadata["includes_zero"] is False
    assert metadata["rounding"] == "nearest_ties_positive"
    params["quantize_weights"] = 2
    configure_weight_quantization(params, logging.getLogger(__name__))
    assert params["weight_quantization"]["includes_zero"] is True
    assert params["weight_quantization"]["nominal_levels"] == 3
