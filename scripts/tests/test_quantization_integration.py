"""Quantized execution and exported weights must use the same three matrices."""
import numpy as np
import pytest
import torch

from utils.neuron_models import feedforward_layer, recurrent_layer
from utils.snn import run_snn
from utils.train_snn import copy_layers, save_weights


def _layers(eprop):
    shared = dict(batch_size=1, nb_inputs=2, nb_neurons=2,
                  fwd_weight_scale=0.5, alpha=0.0, beta=0.0, eprop=eprop,
                  linear_decay=False, device=torch.device("cpu"), dtype=torch.float64,
                  ref_per=None, gamma=2.0, spike_threshold=0.5, soft_reset=False)
    rec = recurrent_layer(**shared, rec_weight_scale=0.2)
    out = feedforward_layer(**shared)
    with torch.no_grad():
        rec.ff_weights.copy_(torch.tensor([[0.72, -0.12], [0.12, -0.33]], dtype=torch.float64))
        rec.rec_weights.copy_(torch.tensor([[0.14, -0.18], [0.63, 0.24]], dtype=torch.float64))
        out.ff_weights.copy_(torch.tensor([[0.64, -0.22], [-0.38, 0.47]], dtype=torch.float64))
    return [rec, out]


def _reference(array, bits):
    if bits == 1:
        return np.where(array >= 0, 1.0, -1.0)
    m = (1 << (bits - 1)) - 1
    return np.rint(np.clip(array, -1.0, 1.0) * m) / m


@pytest.mark.parametrize("eprop", [False, True])
@pytest.mark.parametrize("bits", [1, 4, 8])
def test_forward_export_and_master_weights(eprop, bits, tmp_path):
    layers = _layers(eprop)
    initial = save_weights(layers)
    expected = {name: _reference(value, bits) for name, value in initial.items()}
    for name in initial:
        assert not np.array_equal(initial[name], expected[name])

    # Independent NumPy reference: explicitly load the codebook-snapped
    # matrices into another network, then disable runtime quantization.
    reference_layers = copy_layers(layers)
    with torch.no_grad():
        reference_layers[0].ff_weights.copy_(torch.from_numpy(expected["rec_ff_weights"]))
        reference_layers[0].rec_weights.copy_(torch.from_numpy(expected["rec_rec_weights"]))
        reference_layers[1].ff_weights.copy_(torch.from_numpy(expected["out_weights"]))
    inputs = torch.tensor([[[1., 0.], [0., 0.], [1., 1.], [0., 1.]]], dtype=torch.float64)
    params = {"nb_input_copies": 1, "data_steps": 4, "lower_bound": None,
              "eprop": eprop, "quantize_weights": bits, "beta_mem": 0.0}
    actual, traces = run_snn(inputs, layers, params)
    expected_output, expected_traces = run_snn(
        inputs, reference_layers, dict(params, quantize_weights=None)
    )
    torch.testing.assert_close(actual, expected_output, atol=0, rtol=0)
    for trace, reference_trace in zip(traces, expected_traces):
        torch.testing.assert_close(trace, reference_trace, atol=0, rtol=0)
    # Each matrix must independently affect the observable membrane traces.
    # Leave only one matrix unquantized in the reference at a time.
    assert traces[1].sum() > 0
    for name, layer_index, attribute, trace_index in [
        ("rec_ff_weights", 0, "ff_weights", 0),
        ("rec_rec_weights", 0, "rec_weights", 0),
        ("out_weights", 1, "ff_weights", 2),
    ]:
        mixed = copy_layers(reference_layers)
        with torch.no_grad():
            getattr(mixed[layer_index], attribute).copy_(torch.from_numpy(initial[name]))
        _, mixed_traces = run_snn(inputs, mixed, dict(params, quantize_weights=None))
        assert not torch.equal(traces[trace_index], mixed_traces[trace_index]), name

    filename = tmp_path / "best_model_weights.npz"
    np.savez(filename, **save_weights(layers, quantize_weights=bits))
    with np.load(filename) as saved:
        for name in initial:
            np.testing.assert_array_equal(saved[name], expected[name])
            np.testing.assert_array_equal(save_weights(layers)[name], initial[name])
    # Export must not mutate or alias the live floating-point parameters.
    with torch.no_grad():
        layers[0].ff_weights.add_(0.1)
    np.testing.assert_array_equal(initial["rec_ff_weights"], np.array([[0.72, -0.12], [0.12, -0.33]]))
