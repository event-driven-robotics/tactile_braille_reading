"""Component gradients on the actual master tensors, without optimizer mutation."""
import math

import pytest
import torch

from utils.gradient_telemetry import (component_gradients, summarize_gradients,
                                      empty_gradient_record, sample_epoch)


def test_weighted_components_alignment_frozen_and_disconnected():
    w = torch.tensor([2., 3.], dtype=torch.float64, requires_grad=True)
    frozen = torch.tensor([1.], dtype=torch.float64)
    out = torch.tensor([4.], dtype=torch.float64, requires_grad=True)
    weights = (w, frozen, out)
    # Opposite L1 and classification directions on input; orthogonal L2.
    cls = w[0] + out.sum()
    l1 = -2 * w[0]
    l2 = 3 * w[1]
    parts = component_gradients((cls,l1,l2),weights,(1,2,3))
    assert w.grad is None and out.grad is None
    (cls + (l1 + l2)).backward()
    r = summarize_gradients(weights,parts)
    assert r["gradient_input_classification_l2_norm"] == 1
    assert r["gradient_input_l1_l2_norm"] == 2
    assert r["gradient_input_l2_l2_norm"] == 3
    assert r["gradient_input_classification_l1_cosine"] == -1
    assert r["gradient_input_classification_l2_cosine"] == 0
    assert r["gradient_input_l1_l2_cosine"] == 0
    assert r["gradient_input_total_l2_norm"] == pytest.approx(math.sqrt(10))
    assert r["gradient_input_sum_residual_l2_norm"] == 0
    assert r["gradient_output_l1_l2_norm"] == r["gradient_output_l2_l2_norm"] == 0
    assert math.isnan(r["gradient_output_classification_l2_cosine"])
    assert "gradient_recurrent_total_l2_norm" not in r
    torch.testing.assert_close(w.grad,torch.tensor([-1.,3.],dtype=w.dtype))


def test_zero_coefficient_skips_extra_backward(monkeypatch):
    weights = tuple(torch.ones(2,dtype=torch.float64,requires_grad=True) for _ in range(3))
    losses = (sum(w.sum() for w in weights),weights[0].sum()*0,weights[1].sum()*0)
    original = torch.autograd.grad
    calls=[]
    def count(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    monkeypatch.setattr(torch.autograd,"grad",count)
    parts = component_gradients(losses,weights,(1,0,0))
    assert len(calls)==1
    assert all(w.grad is None for w in weights)
    (losses[0]+(losses[1]+losses[2])).backward()
    r=summarize_gradients(weights,parts)
    assert r["gradient_input_l2_l2_norm"]==0
    assert math.isnan(r["gradient_input_l1_l2_cosine"])
    assert r["gradient_input_sum_residual_l2_norm"]==0


def test_sampling_cadence_and_missing_values():
    assert [i for i in range(1,8) if sample_epoch(i,7,3)]==[1,3,6,7]
    assert not any(sample_epoch(i,7,0) for i in range(1,8))
    assert sample_epoch(1,1,5)
    record=empty_gradient_record()
    assert record["gradient_sampled"] is False
    assert record["gradient_measurement_seconds"]==0
    assert math.isnan(record["gradient_input_total_l2_norm"])


@pytest.mark.parametrize("value", [-1, True, 1.5, "1"])
def test_invalid_interval(value):
    from utils.gradient_telemetry import validate_gradient_interval
    with pytest.raises(ValueError, match="nonnegative integer"):
        validate_gradient_interval({"gradient_sample_interval": value})


def test_all_frozen_rejected():
    weights = tuple(torch.ones(1) for _ in range(3))
    with pytest.raises(ValueError, match="trainable master"):
        component_gradients((weights[0].sum(),)*3, weights, (1,1,1))
    with pytest.raises(ValueError, match="trainable master"):
        summarize_gradients(weights, ((),(),()))
