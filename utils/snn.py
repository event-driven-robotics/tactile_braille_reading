"""snn.py

Core spiking neural network layer implementations and neuronal dynamics.

Implements feedforward and recurrent spiking neural network layers with Leaky 
Integrate-and-Fire (LIF) neuron models. Includes surrogate gradient functions 
for differentiable spike generation, straight-through estimator for weight 
quantization, synaptic dynamics, refractory periods, and support for both 
exponential and linear membrane potential decay. Compatible with e-prop and 
BPTT learning algorithms for tactile braille reading applications.

Key Components:
- STEFunction: Straight-through estimator for weight discretization
- SurrGradSpike: Surrogate gradient function for differentiable spike generation
- feedforward_layer: Fully-connected feedforward spiking layer
- recurrent_layer: Fully-connected recurrent spiking layer with temporal dynamics
- compute_winning_neuron: Winner-take-all prediction with random tie-breaking
- run_snn: Forward pass through two-layer spiking neural network

Author: Simon F. Muller-Cleve
Date: January 13, 2026
"""

import torch

from .rsnn_rng import RNGStreams, current_generator, master_seed

from .neuron_models import quantize_weight, _direct_hidden_history_scope
from .rsnn_integrity import (check_masters, check_activity, finite_tensors,
                             temporal_sum, probability_softmax, _bounded_activity_scope)


def expand_input_copies(inputs: torch.Tensor, nb_input_copies: int) -> torch.Tensor:
    """Return the exact presynaptic feature tensor used by the network."""
    copies = int(nb_input_copies)
    if copies < 1:
        raise ValueError(f"nb_input_copies must be >= 1, got {copies}")
    if copies == 1:
        return inputs
    return inputs.tile((1, 1, copies))


def compute_winning_neuron(spk_rec_readout: torch.Tensor, params: dict) -> tuple:
    """
    Aggregate readout scores over time and select discrete predictions.

    Accepts BPTT emitted readout spikes, e-prop per-step class probabilities,
    or already aggregated scores with a singleton time dimension. The highest
    summed score wins; ties may be broken using the dedicated tie RNG stream.

    Parameters
    ----------
    spk_rec_readout : torch.Tensor
        Historical argument name; readout activity or scores [batch, time, classes].
    params : dict
        random_tie_breaking controls whether equal maximum scores are sampled
        uniformly rather than selecting the first maximum.

    Returns
    -------
    tuple
        (class_scores, predictions), with shapes [batch, classes] and [batch].
        Scores are spike counts only when the input consists of emitted spikes.

    Notes
    -----
    This is discrete prediction, not the expected-correctness metric.
    The input time window is selected by the caller. The existing argument
    name and random tie-breaking behavior are retained for compatibility.

    Examples
    --------
    >>> spikes = torch.tensor([[[0, 1], [1, 0], [0, 1]]])
    >>> params = {'random_tie_breaking': True}
    >>> summed_spikes, neuron_idc = compute_winning_neuron(spikes, params)
    >>> print(summed_spikes)
    tensor([[1, 2]])
    >>> print(neuron_idc)
    tensor([1])
    """

    finite_tensors([('readout', spk_rec_readout)], 'prediction')
    summed_spikes = temporal_sum(spk_rec_readout)
    finite_tensors([('scores', summed_spikes)], 'prediction')

    # Select winner based on aggregated scores
    max_nb_spikes, neuron_idc = torch.max(
        summed_spikes, dim=1)  # argmax over output units
    if params['random_tie_breaking']:
        tie_generator = current_generator("tie")
        if tie_generator is None:
            # Standalone predictions use an explicitly replayable tie stream,
            # never the training or global threshold-noise generator.
            tie_generator = RNGStreams(master_seed(params)).generator("standalone_tie")
        # Handle ties: if multiple classes have the same maximum score, select randomly
        mask = torch.sum(
            summed_spikes == max_nb_spikes.unsqueeze(-1), dim=-1) > 1
        if mask.any():
            true_indices = torch.nonzero(mask, as_tuple=True)[0]
            for i in true_indices:
                candidates = torch.nonzero(
                    summed_spikes[i] == max_nb_spikes[i], as_tuple=True)[0]
                neuron_idc[i] = candidates[torch.randint(
                    0, len(candidates), (1,), device="cpu", generator=tie_generator)]

    return summed_spikes, neuron_idc


def _step_eprop_readout(readout_membrane_state, readout_projection_t, beta_out, readout_bias):
    """Advance the nonspiking readout; preserve multiply/add/add order."""
    return beta_out * readout_membrane_state + readout_projection_t + readout_bias


def run_snn(inputs: torch.Tensor, layers: list, params: dict, *,
            forward_diagnostics: dict | None = None,
            _eprop_weight_sink: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
            _eprop_input_sink: list[torch.Tensor] | None = None) -> tuple:
    """
    Execute forward pass through a spiking neural network.

    This function runs input data through a two-layer spiking neural network (recurrent hidden layer
    and feedforward readout layer) and computes network activity. Gradient computation is handled
    in the training loop based on params["eprop"] setting.

    Parameters
    ----------
    inputs : torch.Tensor
        Input spike trains with shape [batch, time, input_features]
    layers : list
        List containing [recurrent_layer, feedforward_layer] layer objects
    params : dict
        Dictionary containing experimental parameters:
        - 'nb_input_copies' : int
            Number of times to replicate input channels (for increased representation)
        - 'data_steps' : int
            Number of simulation timesteps
        - 'lower_bound' : float or None
            Minimum membrane potential (clamping threshold)

    Returns
    -------
    tuple
        (readout_activity, auxiliary_histories) where:
        - readout_activity : torch.Tensor
            Emitted readout spikes (BPTT) or class probabilities (e-prop)
            [batch, time, output_neurons]
        - auxiliary_histories : list
            [hidden_pre_reset_membrane_history, hidden_spike_history, readout_membrane_history] recordings from layers
            - hidden_pre_reset_membrane_history : torch.Tensor [batch, time, hidden_neurons]
            - hidden_spike_history : torch.Tensor [batch, time, hidden_neurons]
            - readout_membrane_history : torch.Tensor [batch, time, output_neurons]

    Notes
    -----
    - This function only performs the forward pass
    - Gradient computation (e-prop or BPTT) is handled in the train() function
    - For e-prop mode: uses hard threshold spike generation (no gradient through spikes)
    - For BPTT mode: uses surrogate gradient function for differentiable spike generation
    - Supports input replication via params["nb_input_copies"] for increased input representation
    - Hidden layer uses both feedforward and recurrent connections
    - Readout layer is feedforward-only (no recurrence)
    - For BPTT only, cumulative emitted spikes can be computed via
      torch.cumsum(readout_activity, dim=1); e-prop activity is not a spike count.
    """
    # Private single-forward handoff to native manual training. Do not retain
    # mathematical weights in layers, params or the diagnostic dictionary.
    if _eprop_weight_sink is not None:
        if not params.get("eprop", False) or torch.is_grad_enabled():
            raise ValueError("Mathematical weight handoff requires manual e-prop without autograd")
        if _eprop_weight_sink:
            raise ValueError("Mathematical weight handoff destination must be empty")
    if _eprop_input_sink is not None:
        if not params.get("eprop", False) or torch.is_grad_enabled():
            raise ValueError("Expanded input handoff requires manual e-prop without autograd")
        if _eprop_input_sink:
            raise ValueError("Expanded input handoff destination must be empty")
    return_syn = params.get("return_extended_recs", False)
    rec_layer, ff_layer = layers
    allow_autapses = params.get('allow_autapses', False)
    if type(allow_autapses) is not bool or allow_autapses != getattr(rec_layer, 'allow_autapses', False):
        raise ValueError('Configured autapse policy contradicts recurrent layer')
    if inputs.dtype != params.get('dtype_torch', inputs.dtype):
        raise ValueError('Input dtype contradicts configured precision')
    if inputs.ndim != 3 or min(inputs.shape) <= 0 or inputs.shape[1] != params['data_steps']:
        raise ValueError('Invalid input shape or timestep grid')
    check_masters(layers, dict(params, dtype_torch=params.get('dtype_torch', inputs.dtype)), training=torch.is_grad_enabled())
    finite_tensors([('input',inputs)], 'forward')

    # Standard STE quantization path:
    # - keep floating-point master parameters for optimizer updates
    # - use quantized proxy tensors only in the forward pass
    bits = params.get("quantize_weights")
    input_math_weights = quantize_weight(rec_layer.ff_weights, bits)
    recurrent_math_weights = quantize_weight(rec_layer.rec_weights, bits)
    readout_math_weights = quantize_weight(ff_layer.ff_weights, bits)

    expanded_inputs = expand_input_copies(
        inputs, params["nb_input_copies"])
    input_projection = torch.einsum(
        "abc,cd->abd", expanded_inputs, input_math_weights.t())

    finite_tensors([('input projection', input_projection)], 'forward')
    # Only the existing private native-training pair of handoffs opts in.
    # Preserve the actual public recurrent call (including instrumented callers).
    release_forward_locals = (
        _eprop_weight_sink is not None and _eprop_input_sink is not None
        and not params.get("debug", False) and not return_syn
        and forward_diagnostics is None)
    with _direct_hidden_history_scope(rec_layer, input_projection,
                                      enabled=release_forward_locals):
        if return_syn:
            hidden_spike_history, hidden_pre_reset_membrane_history, hidden_synaptic_history = rec_layer.compute_activity(
                input_projection, params['data_steps'], params["lower_bound"], rec_weights=recurrent_math_weights, return_syn=return_syn)
        else:
            hidden_spike_history, hidden_pre_reset_membrane_history = rec_layer.compute_activity(
                input_projection, params['data_steps'], params["lower_bound"], rec_weights=recurrent_math_weights, return_syn=return_syn)
    if release_forward_locals:
        # The hidden call and its private recording scope have finished.
        del input_projection

    # Readout layer
    readout_projection = torch.einsum("abc,cd->abd", (hidden_spike_history, readout_math_weights.t()))

    finite_tensors([('readout projection', readout_projection)], 'forward')
    if forward_diagnostics is not None:
        if forward_diagnostics:
            raise ValueError('Forward diagnostics destination must be empty')
        forward_diagnostics['readout_projection'] = readout_projection.detach().clone()
        forward_diagnostics['readout_weights'] = readout_math_weights.detach().clone()
    if params.get("eprop", False):
        beta_out = float(params.get("beta_mem", ff_layer.beta))
        readout_bias = float(params.get("readout_bias", 0.0))

        readout_membrane_state = torch.zeros(
            (readout_projection.shape[0], readout_projection.shape[2]),
            device=readout_projection.device,
            dtype=readout_projection.dtype,
        )
        readout_membrane_steps = []
        for t in range(params['data_steps']):
            readout_membrane_state = _step_eprop_readout(
                readout_membrane_state, readout_projection[:, t, :], beta_out, readout_bias)
            readout_membrane_steps.append(readout_membrane_state)
        if release_forward_locals:
            # No extended drive history is requested by this route.
            del readout_projection

        readout_membrane_history = torch.stack(readout_membrane_steps, dim=1)
        if release_forward_locals:
            # The assembled history is independent of its timestep tensors.
            del readout_membrane_steps, readout_membrane_state
        # E-prop readout activity is class probabilities, not emitted spikes.
        readout_activity = probability_softmax(readout_membrane_history)
        if not release_forward_locals:
            readout_drive_history = readout_projection
    else:
        if return_syn:
            readout_activity, readout_membrane_history, readout_drive_history = ff_layer.compute_activity(
                readout_projection, params['data_steps'], params["lower_bound"], return_syn=return_syn)
        else:
            readout_activity, readout_membrane_history = ff_layer.compute_activity(
                readout_projection, params['data_steps'], params["lower_bound"], return_syn=return_syn)

    if return_syn:
        auxiliary_histories = [hidden_pre_reset_membrane_history, hidden_spike_history, readout_membrane_history,
                      hidden_synaptic_history, readout_drive_history]
    else:
        auxiliary_histories = [hidden_pre_reset_membrane_history, hidden_spike_history, readout_membrane_history]

    with _bounded_activity_scope(enabled=release_forward_locals):
        check_activity(readout_activity, auxiliary_histories, inputs, params, layers)
    if _eprop_weight_sink is not None:
        # Keep the actual pre-mask mathematical recurrent matrix (including
        # its diagonal for autapses), not a newly quantized or cloned tensor.
        _eprop_weight_sink.append((input_math_weights, recurrent_math_weights, readout_math_weights))
    if _eprop_input_sink is not None:
        _eprop_input_sink.append(expanded_inputs)
    return readout_activity, auxiliary_histories
