"""P5a independent scalar oracle for the fixed-shape refractory update."""
import pytest
import torch

from utils.neuron_models import feedforward_layer, recurrent_layer

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
LAYERS = [feedforward_layer, recurrent_layer]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", LAYERS)
@pytest.mark.parametrize("duration", [-2, 0, 1, 3])
@pytest.mark.parametrize("shape", [(3, 5), (2, 3), (0, 3), (2, 0)])
def test_fixed_shape_counter_matches_scalar_oracle(device, cls, duration, shape):
    # Direct helper contract, including negative counters that are not
    # reachable in normal validated forward execution.
    values = [[-2147483648, -2, 0, 1, 2147483647],
              [3, 2, 1, 0, -1],
              [9, 8, 7, 6, 5]]
    sequences = [
        [[0., 1., 0., -1., 1.], [1., 0., 0., 1., 0.], [0., 1., 0., 1., 0.]],
        [[1., 0., 1., 0., 0.], [0., 1., 0., 0., 1.], [1., 0., 1., 0., 1.]],
        [[0., 0., 0., 0., 0.], [0., 0., 0., 0., 0.], [0., 0., 0., 0., 0.]],
    ]
    layer = object.__new__(cls)
    layer.ref_per = duration
    layer.ref_per_tensor = torch.tensor(values, dtype=torch.int, device=device)
    original = layer.ref_per_tensor
    expected = [r[:] for r in values]
    b, h = shape
    for spikes in sequences:
        spk = torch.tensor(spikes, dtype=torch.float32, device=device)[:b, :h]
        for j in range(b):
            for i in range(h):
                count = expected[j][i]
                expected[j][i] = duration if spikes[j][i] > 0 else (
                    count - 1 if count > 0 else count)
        assert layer.update_refractory_perdiod_counter(spk) is None
        assert layer.ref_per_tensor is original
        assert layer.ref_per_tensor.dtype == torch.int
        assert layer.ref_per_tensor.cpu().tolist() == expected
    layer.reset_refractory_perdiod_counter()
    assert not layer.ref_per_tensor.any().item()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", LAYERS)
def test_counter_uses_positive_comparison_not_bool_cast(device, cls):
    layer = object.__new__(cls)
    layer.ref_per = 3
    layer.ref_per_tensor = torch.tensor([[2,2,2,2,2,2]], dtype=torch.int, device=device)
    spk = torch.tensor([[float("nan"), -1., -0., 0., .1, float("inf")]], device=device)
    layer.update_refractory_perdiod_counter(spk)
    assert layer.ref_per_tensor.cpu().tolist() == [[1,1,1,1,3,3]]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", LAYERS)
def test_counter_none_and_oversized_mask_fail(device, cls):
    layer = object.__new__(cls)
    layer.ref_per = None
    layer.ref_per_tensor = torch.ones((2, 3), dtype=torch.int, device=device)
    with pytest.raises(ValueError, match="ref_per"):
        layer.update_refractory_perdiod_counter(torch.zeros((2, 3), device=device))
    assert layer.ref_per_tensor.cpu().tolist() == [[1,1,1],[1,1,1]]
    layer.ref_per = 3
    with pytest.raises(IndexError):
        layer.update_refractory_perdiod_counter(torch.zeros((3, 3), device=device))
    # R1 decrements the current slice before rejecting the invalid mask.
    assert layer.ref_per_tensor.cpu().tolist() == [[0,0,0],[0,0,0]]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", LAYERS)
def test_counter_emission_timing(device, cls):
    layer = object.__new__(cls)
    layer.ref_per = 3
    layer.ref_per_tensor = torch.zeros((1, 1), dtype=torch.int, device=device)
    emitted, counts = [], []
    for _ in range(10):
        spk = (layer.ref_per_tensor <= 0).to(torch.float32)
        emitted.append(int(spk.item()))
        layer.update_refractory_perdiod_counter(spk)
        counts.append(layer.ref_per_tensor.item())
    assert emitted == [1,0,0,0,1,0,0,0,1,0]
    assert counts == [3,2,1,0,3,2,1,0,3,2]
