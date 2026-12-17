"""Detached telemetry uses the production forward quantizer, not a second grid."""
from types import SimpleNamespace
import math

import pytest
import torch

from utils.weight_telemetry import WeightTelemetry


def layers(value=.1):
    def weight():
        return torch.full((2,2), value, dtype=torch.float64, requires_grad=True)
    return [SimpleNamespace(ff_weights=weight(), rec_weights=weight()),
            SimpleNamespace(ff_weights=weight())]


def test_master_motion_without_forward_motion_then_crossing():
    net = layers()
    monitor = WeightTelemetry(net, 3)
    initial = monitor.measure(net)
    assert initial.pop("weight_recurrent_active_eligible_entries") == 2
    assert all(v == 0 for v in initial.values())
    with torch.no_grad():
        net[0].ff_weights[0,0] += .02
    result = monitor.measure(net)
    assert result["weight_input_master_mean_abs_change"] == pytest.approx(.005)
    assert result["weight_input_master_relative_l2_change"] == pytest.approx(.1)
    assert result["weight_input_effective_changed_fraction"] == 0
    with torch.no_grad():
        net[0].ff_weights[0,0] = .4
    result = monitor.measure(net)
    assert result["weight_input_effective_changed_fraction"] == .25
    assert result["weight_input_effective_mean_abs_change"] == pytest.approx(1/12)
    assert result["weight_recurrent_master_mean_abs_change"] == 0
    assert net[0].ff_weights.requires_grad and net[0].ff_weights.grad is None


def test_binary_boundary_and_unquantized_missing_values():
    net = layers(-.01)
    monitor = WeightTelemetry(net, 1)
    with torch.no_grad():
        net[1].ff_weights[0,0] = 0.
    result = monitor.measure(net)
    assert result["weight_output_effective_changed_fraction"] == .25
    assert result["weight_output_effective_mean_abs_change"] == .5
    net = layers(0.)
    monitor = WeightTelemetry(net, None)
    with torch.no_grad():
        net[0].ff_weights.add_(.01)
    result = monitor.measure(net)
    assert math.isnan(result["weight_input_master_relative_l2_change"])
    assert result["weight_input_master_mean_abs_change"] == pytest.approx(.01)
    assert math.isnan(result["weight_input_effective_changed_fraction"])
    assert math.isnan(result["weight_input_effective_mean_abs_change"])
