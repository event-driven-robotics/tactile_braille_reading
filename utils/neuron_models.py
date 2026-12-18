"""neuron_models.py

Spiking neuron models and mechanoreceptor implementations for event-based processing.

This module provides classes and functions for simulating various neuron and mechanoreceptor models,
including Leaky Integrator (LI), Current-Based Leaky Integrator (CuBaLI), Leaky Integrate-and-Fire (LIF),
Current-Based Leaky Integrate-and-Fire (CuBaLIF), and their recurrent variants. It also includes event-based
mechanoreceptor models (RA-I and SA-II) and a fascicle response model for aggregating and processing
spike events through configurable neuron populations.

The models are implemented using PyTorch for efficient computation and support both feedforward and recurrent
architectures, surrogate gradient learning, and event-based input processing. Utility functions for visualizing
network connectivity are also provided.

Classes:
    - SurrGradSpike: Surrogate gradient spiking nonlinearity for PyTorch autograd.
    - LI, CuBaLI, LIF, CuBaLIF, RLIF, CuBaRLIF: Neuron layer models.
    - RA_I_mechanoreceptor, SA_II_mechanoreceptor: Event-based mechanoreceptor models.
    - fascicle_response: Aggregates and processes events through neuron populations.
    - Utility functions for network visualization.

Author: Simon F. Muller-Cleve
Date: January 12, 2026
"""

from collections import namedtuple
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import math
from typing import cast

import numpy as np
import torch
import torch.nn as nn

from .rsnn_rng import current_generator, noise_enabled
from .rsnn_integrity import finite_tensors

logger = logging.getLogger(__name__)

# NOTE: one can use device=self.device, dtype=input.dtype to infer the device and dtype from the input tensor


class _MembraneClampMin(torch.autograd.Function):
    """Native membrane clamp with the accepted inclusive backward gate."""

    @staticmethod
    def forward(ctx, membrane_drive, lower_bound):
        ctx.save_for_backward(membrane_drive)
        ctx.lower_bound = lower_bound
        return torch.clamp_min(membrane_drive, lower_bound)

    @staticmethod
    def backward(ctx, grad_output):
        (membrane_drive,) = ctx.saved_tensors
        return torch.where(
            membrane_drive >= ctx.lower_bound, grad_output, 0.0
        ), None


def _saturating_linear_leak(mem: torch.Tensor, decrement: float) -> torch.Tensor:
    """Signed linear leak that stops at zero (D09).

    ReLU selects a zero derivative at the dead-zone boundary; the
    derivative with respect to mem is one strictly outside the zone.
    The input is integrated separately, after this state transition.
    """
    return torch.sign(mem) * torch.relu(torch.abs(mem) - decrement)


def _threshold_noise_std(nominal, percent):
    """D01: constructor noise argument is a percentage, stored as absolute std."""
    if percent is None:
        return None
    percent = float(percent)
    if not math.isfinite(percent) or percent < 0:
        raise ValueError("Threshold noise percentage must be finite and nonnegative.")
    std = float(nominal) * percent / 100
    if not math.isfinite(std) or std < 0:
        raise ValueError("Threshold noise standard deviation must be finite and nonnegative.")
    return std


def _realized_spike_threshold(nominal, std):
    """D02/D03: one shared scalar per spiking layer and timestep.

    Preserve the existing CPU/default-dtype Gaussian sampling convention.
    None and zero use the nominal threshold without consuming RNG. Positive
    noise is untruncated, including possible nonpositive realized thresholds.
    Training/evaluation scope selects a private CPU generator. Direct low-level
    calls outside a scope retain the explicit caller's global RNG convention.
    """
    if std is None or std == 0 or not noise_enabled():
        return nominal
    generator = current_generator("noise")
    kwargs = {} if generator is None else {"generator": generator}
    return torch.normal(mean=torch.tensor(float(nominal), device="cpu"),
                        std=torch.tensor(float(std), device="cpu"), **kwargs)


def normalize_quantization_bits(value) -> int | None:
    """Validate a bit-depth setting, including legacy boolean configurations."""
    if value is None or value is False:
        return None
    if value is True:
        return 8
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"none", "false", "off"}:
            return None
        if value == "true":
            return 8
        value = int(value)
    if not isinstance(value, int) or not 1 <= value <= 64:
        raise ValueError("Weight quantization must be None or an integer from 1 to 64.")
    return value


def quantization_max_code(bits: int) -> int:
    """Largest positive code for the zero-inclusive grid (bits >= 2)."""
    if not 2 <= bits <= 64:
        raise ValueError("The zero-inclusive grid requires 2-64 bits.")
    return (1 << (bits - 1)) - 1


def configure_weight_quantization(params: dict, log: logging.Logger) -> None:
    """Normalize merged CLI/resume/NNI settings and record JSON-safe metadata."""
    bits = normalize_quantization_bits(params.get("quantize_weights"))
    params["quantize_weights"] = bits
    # Old experiment JSONs may contain a textual description of the old grid.
    params.pop("possible_weights", None)
    if bits is None:
        params["weight_quantization"] = None
        return
    binary = bits == 1
    m = None if binary else quantization_max_code(bits)
    count = 2 if m is None else 2 * m + 1
    step = 2.0 if m is None else 1 / m
    params["weight_quantization"] = {
        "scheme": "symmetric_binary" if binary else "symmetric_zero_centered",
        "bits": bits,
        "nominal_levels": count,
        "range": [-1.0, 1.0],
        "nominal_step": step,
        "rounding": "nearest_ties_positive" if binary else "nearest_ties_to_even",
        "includes_zero": not binary,
    }
    log.info(
        "Weight quantization: %d-bit setting, %d nominal symmetric levels "
        "(%s zero), range [-1, 1], step %.12g",
        bits, count, "excluding" if binary else "including", step,
    )


class STEFunction(torch.autograd.Function):
    """
    Here we define the Straight-Through Estimator (STE) function.
    This function allows us to ignore the non-differentiable part
    in our network, i.e. the discretization of the weights.
    The function applies the discretization and the clamping.
    """
    @staticmethod
    def forward(ctx, input, possible_weight_values):
        if isinstance(possible_weight_values, int):
            if possible_weight_values == 1:
                # A true binary codebook has no zero. Resolve the tie at
                # zero deterministically towards +1; torch.sign would return 0.
                return torch.where(input >= 0, torch.ones_like(input),
                                   -torch.ones_like(input))
            m = float(quantization_max_code(possible_weight_values))
            # Work in floating point, not int64 (64-bit codes can overflow it).
            # Float64 represents more grid levels, but cannot resolve all 64-bit
            # codes. The result always retains the original weight dtype.
            work_dtype = torch.float32 if input.device.type == "mps" else torch.float64
            clipped = input.to(work_dtype).clamp(-1.0, 1.0)
            return (torch.round(clipped * m) / m).to(input.dtype)
        # Keep the explicit-grid API for external callers and legacy tests.
        diffs = torch.abs(input.unsqueeze(-1) - possible_weight_values)
        min_indices = torch.argmin(diffs, dim=-1)
        return possible_weight_values[min_indices]

    @staticmethod
    def backward(ctx, *grad_outputs):
        # Straight-through estimator: gradient passes through unchanged
        grad_output = grad_outputs[0]
        return grad_output.clone(), None


ste_fn = STEFunction.apply


def quantize_weight(weight: torch.Tensor, bits: int | None) -> torch.Tensor:
    """Apply the shared symmetric STE, or return the unchanged master weight."""
    bits = normalize_quantization_bits(bits)
    if bits is None:
        return weight
    return cast(torch.Tensor, ste_fn(weight, bits))


class SurrGradSpike(torch.autograd.Function):
    """
    Binary threshold operation with a fast-sigmoid surrogate gradient.

    The forward output is one where input > threshold, zero otherwise.
    Backward uses 1 / (scale * abs(input) + 1)^2, centered at input zero.
    The RSNN dynamics pass membrane minus realized threshold and threshold=0.
    Direct callers must supply numeric scale and threshold; spike_fn provides
    defaults (15.0 and 1.0). There are no class-level parameter defaults.
    """

    @staticmethod
    def forward(ctx, input, scale=None, threshold=None):
        """
        Forward pass: compute step function of input.

        In the forward pass, computes a step function where spikes occur when the
        input exceeds the threshold. The context saves the input and scale for
        use in the backward pass.

        Parameters
        ----------
        input : torch.Tensor
            Tensor to threshold; RSNN callers supply threshold-relative membrane.
        scale : float
            Numeric surrogate gradient scale, saved for backward.
        threshold : float
            Numeric forward comparison threshold in the coordinates of input.
            The surrogate gradient remains centered at input zero.

        Returns
        -------
        torch.Tensor
            Binary spike output (1.0 where input > threshold, 0.0 elsewhere),
            same shape as input.
        """
        # Store the supplied scale for backward.
        ctx.scale = scale

        # Use the supplied comparison threshold (no class fallback).
        thr = threshold

        ctx.save_for_backward(input)
        out = torch.zeros_like(input)
        out[input > thr] = 1.0
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        """
        Backward pass: compute surrogate gradient.

        Uses the fast-sigmoid surrogate derivative centered at input zero:
            grad = grad_output / (scale * |input| + 1)^2

        This allows gradient flow through the non-differentiable spike function,
        enabling backpropagation-based learning.

        Parameters
        ----------
        grad_outputs : tuple[torch.Tensor]
            Gradients from the next layer (for this function, one tensor matching
            the forward output shape).

        Returns
        -------
        tuple
            (grad_input, None, None): gradient with respect to input and no
            gradients for scale or threshold.
        """
        grad_output = grad_outputs[0]
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad = grad_input / (ctx.scale * torch.abs(input) + 1.0) ** 2
        return grad, None, None  # Return None for scale and threshold gradients


def spike_fn(input, scale=15.0, threshold=1.0):
    """
    Apply SurrGradSpike function with optional scale and threshold parameters.

    Parameters
    ----------
    input : torch.Tensor
        Tensor in the comparison coordinates; RSNN uses threshold-relative membrane.
    scale : float, optional
        Surrogate gradient scale (default 15.0); must be numeric for backward.
    threshold : float, optional
        Forward comparison threshold (default 1.0); RSNN passes 0.0.
        Backward is centered at input zero regardless of this argument.

    Returns
    -------
    torch.Tensor
        Binary spike output.

    Examples
    --------
    >>> mem = torch.randn(32, 100)
    >>> spikes = spike_fn(mem)  # Use default scale (15.0) and threshold (1.0)
    >>> spikes = spike_fn(mem, scale=20.0, threshold=0.5)  # Use custom parameters
    """
    return SurrGradSpike.apply(input, scale, threshold)


class feedforward_layer:
    """
    Spiking feedforward layer with Leaky Integrate-and-Fire (LIF) neurons.

    This class implements a fully-connected feedforward layer of spiking neurons with
    optional synaptic dynamics, exponential or linear membrane potential decay, and
    optional refractory period. Supports both e-prop and BPTT learning via surrogate gradients.

    Attributes
    ----------
    nb_inputs : int
        Number of input features/channels
    nb_neurons : int
        Number of neurons in this layer
    batch_size : int
        Maximum batch size for pre-allocation
    fwd_weight_scale : float
        Weight initialization scale factor
    alpha : float
        Synaptic current decay factor (0 for no synapse, or exp(-dt/tau_syn))
    beta : float
        Exponential carry factor exp(-dt/tau_mem), or nonnegative per-step
        decrement for saturating linear decay.
    eprop : bool
        Whether to use e-prop (True) or BPTT (False)
    linear_decay : bool
        Use linear decay instead of exponential decay
    device : str
        Device for tensor allocation (e.g., "cuda:0", "cpu")
    dtype : torch.dtype
        Data type for tensors
    ref_per : int or None
        Refractory duration in simulation steps; None or zero disables it.
    ff_weights : torch.Tensor
        Feedforward weight matrix [nb_neurons, nb_inputs]
    ref_per_tensor : torch.Tensor
        Live integer countdown [batch_size, nb_neurons], allocated only when
        the refractory duration is positive.
    weight_variance : float or None
        Stored absolute threshold-noise standard deviation, not variance.
        The constructor accepts a percentage of the nominal threshold.

    Notes
    -----
    - Weights initialized with Gaussian distribution N(0, fwd_weight_scale/sqrt(nb_inputs))
    - Spike generation uses hard threshold for e-prop, surrogate gradient for BPTT
    - Refractory period prevents neurons from spiking during cooldown
    """

    def __init__(self, nb_inputs, nb_neurons, batch_size, fwd_weight_scale, alpha, beta, weight_variance=None, eprop=False, linear_decay=False, device=torch.device("cuda:0"), dtype=torch.float32, ref_per=None, gamma=None, spike_threshold=1.0, soft_reset=False):
        """
        Initialize feedforward spiking layer.
        # DEBUG: Log device and dtype
        logger.debug(f"Initializing feedforward_layer: device={device}, dtype={dtype}")
        # Warn for unusual parameters
        if nb_neurons <= 0:
            logger.warning(f"Feedforward layer initialized with non-positive number of neurons: {nb_neurons}")
        if nb_inputs <= 0:
            logger.warning(f"Feedforward layer initialized with non-positive number of inputs: {nb_inputs}")
        if fwd_weight_scale <= 0:
            logger.warning(f"Feedforward layer initialized with non-positive weight scale: {fwd_weight_scale}")
        if batch_size <= 0:
            logger.warning(f"Feedforward layer initialized with non-positive batch size: {batch_size}")

        Parameters
        ----------
        nb_inputs : int
            Number of input features/channels
        nb_neurons : int
            Number of neurons in this layer
        batch_size : int
            Maximum batch size for memory pre-allocation
        fwd_weight_scale : float
            Weight initialization scale (weights drawn from N(0, scale/sqrt(nb_inputs)))
        alpha : float
            Synaptic current decay factor (0.0 to disable synaptic dynamics)
        beta : float
            Membrane decay factor exp(-dt/tau_mem), or nonnegative decrement dt/tau_mem for saturating linear decay
        eprop : bool, optional
            Whether to use e-prop (True) or BPTT (False) (default: False)
        linear_decay : bool, optional
            Use linear decay instead of exponential (default: False)
        device : str, optional
            Device for tensor allocation (default: "cuda:0")
        dtype : torch.dtype, optional
            Data type for tensors (default: torch.float32)
        ref_per : int or None, optional
            Refractory period duration in timesteps (default: None, disabled)
        gamma : float, optional
            Surrogate gradient scale passed to spike_fn; supply a numeric
            value for BPTT. None is not replaced by a class default.
        weight_variance : float or None, optional
            Threshold-noise standard deviation as a percentage of the nominal
            threshold; stored as an absolute standard deviation.
        """
        # Network dimensions
        self.nb_inputs = nb_inputs
        self.nb_neurons = nb_neurons
        self.batch_size = batch_size

        # Weight initialization
        self.fwd_weight_scale = fwd_weight_scale

        # Neuron dynamics parameters
        self.alpha = alpha  # Synaptic current decay
        self.beta = beta    # Membrane potential decay
        self.use_synapse = self.alpha > 0.0

        # Learning and simulation flags
        self.eprop = eprop
        self.linear_decay = linear_decay
        if self.linear_decay and (not math.isfinite(self.beta) or self.beta < 0):
            raise ValueError("Linear membrane decrement must be finite and nonnegative.")

        # Surrogate gradient parameter
        self.gamma = gamma  # Scale factor for surrogate gradient
        self.spike_threshold = spike_threshold  # Spike threshold
        # If True: subtract threshold on spike; else hard reset to 0
        self.soft_reset = soft_reset

        # Historical argument name: constructor percentage becomes absolute std.
        self.weight_variance = _threshold_noise_std(self.spike_threshold, weight_variance)

        # Device and dtype
        self.device = device
        self.dtype = dtype

        # Refractory duration in steps (distinct from the live counter tensor).
        self.ref_per = ref_per
        if ref_per is not None and ref_per > 0:
            self.ref_per_tensor = torch.zeros(
                (batch_size, nb_neurons), device=self.device, dtype=torch.int)
        self.create_layer()
        # DEBUG: Check for NaN/Inf in weights
        if torch.isnan(self.ff_weights).any() or torch.isinf(self.ff_weights).any():
            logger.debug(
                f"Feedforward weights contain NaN or Inf after initialization!")
        else:
            logger.debug(
                f"Feedforward weights initialized: mean={self.ff_weights.mean().item():.6f}, std={self.ff_weights.std(unbiased=False).item():.6f}")

    def reset_refractory_perdiod_counter(self):
        """
        Reset all refractory period counters to zero.

        Called at the start of each forward pass to clear refractory states
        from previous batches.
        """
        self.ref_per_tensor = torch.zeros_like(
            self.ref_per_tensor, dtype=torch.int)

    def update_refractory_perdiod_counter(self, spk):
        """
        Update refractory period counters based on spike activity.

        Decrements active counters by 1 and sets counters to ref_per for
        neurons that just spiked.

        Parameters
        ----------
        spk : torch.Tensor
            Binary spike tensor [batch, neurons] where 1 indicates a spike

        Notes
        -----
        Only operates on the current batch slice to handle variable batch sizes.
        """
        current_batch_size = spk.shape[0]
        current_neurons = spk.shape[1]
        if self.ref_per is None:
            raise ValueError(
                "ref_per must be set to update refractory period counter.")
        ref_per_value = int(self.ref_per)
        # Only operate on the current batch slice
        batch_slice = self.ref_per_tensor[:current_batch_size,
                                          :current_neurons]
        # P5a: fixed-shape operations avoid materializing dynamic index lists.
        # Subtract only from positive counters (including preserving negative
        # values), then reset emitted-spike entries. The slice aliases the
        # original tensor; rows/columns outside it remain untouched.
        batch_slice.sub_((batch_slice > 0.0).to(batch_slice.dtype))
        if spk.shape != batch_slice.shape:
            raise IndexError("Spike mask must match the refractory counter slice")
        batch_slice.masked_fill_(spk > 0.0, ref_per_value)

    def create_layer(self):
        """
        Initialize feedforward weight matrix.

        Creates and initializes the weight matrix with Gaussian distribution 
        following the Xavier/Glorot Initialization.

        Notes
        -----
        - Feedforward weights: [nb_neurons, nb_inputs]
        - Initialization: N(0, fwd_weight_scale/sqrt(nb_inputs))
        - Requires gradient for learning
        """
        self.ff_weights = torch.empty(
            (self.nb_neurons, self.nb_inputs),
            device=self.device,
            dtype=self.dtype,
        )
        torch.nn.init.normal_(self.ff_weights, mean=0.0,
                              std=self.fwd_weight_scale / (self.nb_inputs ** 0.5),
                              generator=current_generator("initialization"))

    def compute_activity(self, input_activity, nb_steps, lower_bound=None, return_syn=False):
        """
        Compute spiking activity of feedforward layer over time.

        Simulates LIF neuron dynamics with optional synaptic filtering,
        refractory period, and membrane potential clamping. Supports both e-prop
        (hard threshold) and BPTT (surrogate gradient) spike generation.

        Parameters
        ----------
        input_activity : torch.Tensor
            Input currents with shape [batch, timesteps, nb_inputs]
        nb_steps : int
            Number of simulation timesteps
        lower_bound : float or None, optional
            Minimum membrane potential (clamping threshold, default: None)
        return_syn : bool, optional
            Include the synaptic-drive history in the returned tuple.

        Returns
        -------
        tuple
            (spike_history, pre_reset_membrane_history) where:
            - spike_history : torch.Tensor
                Spike recordings [batch, timesteps, nb_neurons]
            - pre_reset_membrane_history : torch.Tensor
                Pre-reset, optionally clamped membrane [batch, timesteps, nb_neurons].
            If return_syn is True, a third tensor contains the synaptic drive
            history (filtered when enabled), with the same shape.

        Notes
        -----
        - Configured nominal threshold; optional scalar Gaussian noise, shared
          across the batch and neurons, sampled separately each timestep/layer.
          None and zero-percent noise consume no random numbers.
                - Reset mechanism:
                    - Hard reset (default): multiplicative (voltage * (1 - spike))
                    - Soft reset (optional): subtract the realized threshold on emitted spike
        - For e-prop: uses hard threshold (no gradient through spikes)
        - For BPTT: uses surrogate gradient function for differentiability
        - Synaptic dynamics: syn = alpha * syn + input (if alpha > 0)
        - Membrane dynamics: mem = beta * mem + syn (exponential decay)
          or mem = sign(mem)*max(abs(mem)-beta, 0) + syn (linear decay)
        - Refractory period suppresses spike emission while membrane and
          synaptic-current integration continue
        - The current input is integrated into the membrane recorded at the
          same timestep before spike thresholding
        """
        synaptic_state = torch.zeros((input_activity.shape[0], self.nb_neurons),
                          device=self.device, dtype=self.dtype)
        post_reset_membrane = torch.zeros((input_activity.shape[0], self.nb_neurons),
                          device=self.device, dtype=self.dtype)

        # always reset the refractory period counter at the beginning of a new forward pass
        if self.ref_per is not None and self.ref_per > 0:
            self.reset_refractory_perdiod_counter()

        pre_reset_membrane_history = []
        spike_history = []
        synaptic_history = [] if return_syn else None
        synaptic_finite_flags = [] if not return_syn and self.use_synapse else None
        integrity_flags = []
        refractory_rec = [] if self.ref_per is not None and self.ref_per > 0 else None
        threshold_rec = [] if return_syn else None

        # Compute feedforward layer activity
        for t in range(nb_steps):
            # Integrate the current input into the membrane recorded at this
            # code-time index, then threshold that membrane.  This convention
            # makes v[t] depend on x[t] (and, in the recurrent layer below,
            # z[t-1]) and aligns the forward graph with the e-prop traces.
            if self.use_synapse:
                synaptic_state = self.alpha * synaptic_state + input_activity[:, t]
                synaptic_drive = synaptic_state
            else:
                synaptic_drive = input_activity[:, t]

            if self.linear_decay:
                membrane_drive = _saturating_linear_leak(post_reset_membrane, self.beta) + synaptic_drive
            else:
                membrane_drive = self.beta*post_reset_membrane + synaptic_drive

            unclamped_membrane_drive = membrane_drive
            if lower_bound is not None:
                membrane_drive = _MembraneClampMin.apply(
                    membrane_drive, float(lower_bound))

            realized_threshold = _realized_spike_threshold(
                self.spike_threshold, self.weight_variance)
            threshold_relative_membrane = membrane_drive - realized_threshold
            if threshold_rec is not None:
                threshold_rec.append(torch.as_tensor(realized_threshold, dtype=threshold_relative_membrane.dtype,
                                                     device="cpu").detach())
            # Use surrogate gradient for BPTT compatibility
            if self.eprop:
                # For e-prop, use hard threshold (no gradient needed through spikes)
                spikes = torch.zeros_like(threshold_relative_membrane)
                spikes[threshold_relative_membrane > 0] = 1
            else:
                # For BPTT, use surrogate gradient with gamma parameter
                spikes = cast(torch.Tensor, spike_fn(
                    threshold_relative_membrane, scale=self.gamma, threshold=0.0))
            if self.ref_per is not None and self.ref_per > 0:
                refractory_mask = self.ref_per_tensor[:spikes.shape[0],
                                                      :spikes.shape[1]] > 0
            else:
                refractory_mask = torch.zeros_like(spikes, dtype=torch.bool)
            spikes = spikes.masked_fill(refractory_mask, 0.0)

            detached_reset_spikes = spikes.detach()

            # Refractoriness suppresses spike emission but does not discard
            # synaptic input or freeze the membrane.  Biophysically, the
            # absolute refractory period reflects transient ion-channel
            # availability rather than a disconnection of the neuron.
            if self.ref_per is not None and self.ref_per > 0:
                self.update_refractory_perdiod_counter(detached_reset_spikes)

            if self.soft_reset:
                # D04: use the same threshold that produced the emitted spike.
                next_post_reset_membrane = membrane_drive - detached_reset_spikes * realized_threshold
            else:
                next_post_reset_membrane = membrane_drive * (1.0-detached_reset_spikes)

            with torch.no_grad():
                integrity_flags.append(torch.stack([torch.isfinite(t).all() for t in
                                                    (unclamped_membrane_drive, threshold_relative_membrane, next_post_reset_membrane)]).all())
            pre_reset_membrane_history.append(membrane_drive)
            spike_history.append(spikes)
            if synaptic_history is not None:
                synaptic_history.append(synaptic_drive)
            elif synaptic_finite_flags is not None:
                # Preserve the synaptic-history integrity check without
                # retaining the full tensor or synchronizing on every step.
                with torch.no_grad():
                    synaptic_finite_flags.append(torch.isfinite(synaptic_drive).all())
            if refractory_rec is not None:
                refractory_rec.append(refractory_mask)

            post_reset_membrane = next_post_reset_membrane

        # Now we merge the recorded membrane potentials into a single tensor
        pre_reset_membrane_history = torch.stack(pre_reset_membrane_history, dim=1)
        spike_history = torch.stack(spike_history, dim=1)
        if synaptic_history is not None:
            synaptic_history = torch.stack(synaptic_history, dim=1)
        if not bool(torch.stack(integrity_flags).all()):
            raise FloatingPointError('Non-finite pre-clamp, threshold difference or reset state')
        if synaptic_history is not None:
            finite_tensors([('synaptic history', synaptic_history)], 'neuron dynamics')
        elif synaptic_finite_flags is None:
            # Unfiltered feedforward synaptic drive is exactly the used
            # input prefix; no history copy or per-step reduction is needed.
            finite_tensors([('synaptic history', input_activity[:, :nb_steps])], 'neuron dynamics')
        elif not bool(torch.stack(synaptic_finite_flags).all()):
            raise FloatingPointError('neuron dynamics: non-finite synaptic history')
        # Boolean suppression mask [B,T,N] when refractoriness is enabled;
        # otherwise None. Threshold history below is one scalar per step [T].
        self.refractory_rec = (
            torch.stack(refractory_rec, dim=1)
            if refractory_rec is not None else None
        )
        # Feedforward threshold history is available for extended recordings.
        self.threshold_rec = (torch.stack(threshold_rec).to(pre_reset_membrane_history.device)
                              if threshold_rec is not None else None)
        if return_syn:
            return spike_history, pre_reset_membrane_history, synaptic_history
        return spike_history, pre_reset_membrane_history


def _step_manual_recurrent(self, input_projection_t, recurrent_weights,
                           post_reset_membrane, spikes, lower_bound,
                           clamp_rec, threshold_rec):
    """Advance one manual exponential step; preserve counter/RNG side effects.

    Membrane and emitted spikes are explicit carried values. Recording of the
    clamp and threshold stays at its original point, before counter mutation.
    The caller owns deferred checks and full-history publication.
    """
    total_input_projection = input_projection_t + \
        torch.einsum("ab,bc->ac", (spikes, recurrent_weights.t()))
    synaptic_drive = total_input_projection
    membrane_drive = self.beta*post_reset_membrane + synaptic_drive

    if clamp_rec is not None:
        clamp_rec.append((membrane_drive >= float(lower_bound)).detach())
    unclamped_membrane_drive = membrane_drive
    if lower_bound is not None:
        membrane_drive = _MembraneClampMin.apply(
            membrane_drive, float(lower_bound))

    realized_threshold = _realized_spike_threshold(
        self.spike_threshold, self.weight_variance)
    threshold_relative_membrane = membrane_drive - realized_threshold
    if threshold_rec is not None:
        threshold_rec.append(torch.as_tensor(realized_threshold, dtype=threshold_relative_membrane.dtype,
                                             device="cpu").detach())
    spikes = torch.zeros_like(threshold_relative_membrane)
    spikes[threshold_relative_membrane > 0] = 1
    if self.ref_per is not None and self.ref_per > 0:
        refractory_mask = self.ref_per_tensor[:spikes.shape[0],
                                              :spikes.shape[1]] > 0
    else:
        refractory_mask = torch.zeros_like(spikes, dtype=torch.bool)
    spikes = spikes.masked_fill(refractory_mask, 0.0)

    detached_reset_spikes = spikes.detach()  # We do not want to backprop through the reset

    if self.ref_per is not None and self.ref_per > 0:
        self.update_refractory_perdiod_counter(detached_reset_spikes)

    if self.soft_reset:
        # D04: use the same threshold that produced the emitted spike.
        next_post_reset_membrane = membrane_drive - detached_reset_spikes * realized_threshold
    else:
        next_post_reset_membrane = membrane_drive * (1.0-detached_reset_spikes)

    return (next_post_reset_membrane, spikes, synaptic_drive, membrane_drive,
            unclamped_membrane_drive, threshold_relative_membrane, refractory_mask)


_DIRECT_HIDDEN_HISTORY = ContextVar("rsnn_direct_hidden_history", default=None)


@contextmanager
def _direct_hidden_history_scope(layer, input_projection, *, enabled):
    """Private, one-forward recording selection; never persist state on a layer."""
    token = _DIRECT_HIDDEN_HISTORY.set((layer, input_projection) if enabled else None)
    try:
        yield
    finally:
        _DIRECT_HIDDEN_HISTORY.reset(token)


def _record_direct_hidden_step(history, t, value):
    """Copy an observation, never substitute a history slice for carried state."""
    # copy_ can otherwise broadcast or convert dtype silently.
    if (value.shape != (history.shape[0], history.shape[2])
            or value.dtype != history.dtype or value.device != history.device
            or value.layout != torch.strided or not value.is_contiguous()):
        raise RuntimeError("Unexpected direct hidden history observation layout, shape or dtype")
    history[:, t, :].copy_(value)


class recurrent_layer:
    """
    Spiking recurrent layer with Leaky Integrate-and-Fire (LIF) neurons.

    This class implements a fully-connected recurrent layer of spiking neurons with
    recurrent connections, optional synaptic dynamics, exponential or linear membrane
    potential decay, and optional refractory period. Supports both e-prop and BPTT
    learning via surrogate gradients.

    Attributes
    ----------
    nb_inputs : int
        Number of input features/channels
    nb_neurons : int
        Number of recurrent neurons in this layer
    batch_size : int
        Maximum batch size for pre-allocated tensors
    fwd_weight_scale : float
        Feedforward weight initialization scale factor
    rec_weight_scale : float
        Recurrent weight initialization scale factor
    alpha : float
        Synaptic current decay factor (0 for no synapse, or exp(-dt/tau_syn))
    beta : float
        Exponential carry factor exp(-dt/tau_mem), or nonnegative per-step
        decrement for saturating linear decay.
    eprop : bool
        Whether to use e-prop (True) or BPTT (False)
    linear_decay : bool
        Use linear decay instead of exponential decay
    device : str
        Device for tensor allocation (e.g., "cuda:0", "cpu")
    dtype : torch.dtype
        Data type for tensors
    ref_per : int or None
        Refractory duration in simulation steps; None or zero disables it.
    ff_weights : torch.Tensor
        Feedforward weight matrix [nb_neurons, nb_inputs]
    rec_weights : torch.Tensor
        Recurrent weight matrix [nb_neurons, nb_neurons]
    ref_per_tensor : torch.Tensor
        Live integer countdown [batch_size, nb_neurons], allocated only when
        the refractory duration is positive.
    weight_variance : float or None
        Stored absolute threshold-noise standard deviation, not variance.
        The constructor accepts a percentage of the nominal threshold.

    Notes
    -----
    - Feedforward and recurrent weights initialized with Gaussian distribution
    - Spike generation uses hard threshold for e-prop, surrogate gradient for BPTT
    - Recurrent connections provide temporal memory and dynamics
    - Refractory period prevents neurons from spiking during cooldown
    """

    def __init__(self, nb_inputs, nb_neurons, batch_size, fwd_weight_scale, rec_weight_scale, alpha, beta, weight_variance=None, eprop=False, linear_decay=False, device=torch.device("cuda:0"), dtype=torch.float32, ref_per=None, gamma=None, spike_threshold=1.0, soft_reset=False, allow_autapses=False):
        """
        Initialize recurrent spiking layer.
        # DEBUG: Log device and dtype
        logger.debug(f"Initializing recurrent_layer: device={device}, dtype={dtype}")
        # Warn for unusual parameters
        if nb_neurons <= 0:
            logger.warning(f"Recurrent layer initialized with non-positive number of neurons: {nb_neurons}")
        if nb_inputs <= 0:
            logger.warning(f"Recurrent layer initialized with non-positive number of inputs: {nb_inputs}")
        if fwd_weight_scale <= 0:
            logger.warning(f"Recurrent layer initialized with non-positive feedforward weight scale: {fwd_weight_scale}")
        if rec_weight_scale <= 0:
            logger.warning(f"Recurrent layer initialized with non-positive recurrent weight scale: {rec_weight_scale}")
        if batch_size <= 0:
            logger.warning(f"Recurrent layer initialized with non-positive batch size: {batch_size}")

        Parameters
        ----------
        nb_inputs : int
            Number of input features/channels
        nb_neurons : int
            Number of recurrent neurons in this layer
        batch_size : int
            Maximum batch size for memory pre-allocation
        fwd_weight_scale : float
            Feedforward weight initialization scale (N(0, fwd_weight_scale/sqrt(nb_inputs)))
        rec_weight_scale : float
            Recurrent weight initialization scale (N(0, rec_weight_scale/sqrt(nb_neurons)))
        alpha : float
            Synaptic current decay factor (0.0 to disable synaptic dynamics)
        beta : float
            Membrane decay factor exp(-dt/tau_mem), or nonnegative decrement dt/tau_mem for saturating linear decay
        eprop : bool, optional
            Whether to use e-prop (True) or BPTT (False) (default: False)
        linear_decay : bool, optional
            Use linear decay instead of exponential (default: False)
        device : str, optional
            Device for tensor allocation (default: "cuda:0")
        dtype : torch.dtype, optional
            Data type for tensors (default: torch.float32)
        ref_per : int or None, optional
            Refractory period duration in timesteps (default: None, disabled)
        gamma : float, optional
            Surrogate gradient scale passed to spike_fn; supply a numeric
            value for BPTT. None is not replaced by a class default.
        weight_variance : float or None, optional
            Threshold-noise standard deviation as a percentage of the nominal
            threshold; stored as an absolute standard deviation.
        """
        # Network dimensions
        self.nb_inputs = nb_inputs
        self.nb_neurons = nb_neurons
        self.batch_size = batch_size

        # Weight initialization
        self.fwd_weight_scale = fwd_weight_scale
        self.rec_weight_scale = rec_weight_scale
        if type(allow_autapses) is not bool:
            raise ValueError('allow_autapses must be a boolean')
        self.allow_autapses = allow_autapses

        # Neuron dynamics parameters
        self.alpha = alpha  # Synaptic current decay
        self.beta = beta    # Membrane potential decay
        self.use_synapse = self.alpha > 0.0

        # Learning and simulation flags
        self.eprop = eprop
        self.linear_decay = linear_decay
        if self.linear_decay and (not math.isfinite(self.beta) or self.beta < 0):
            raise ValueError("Linear membrane decrement must be finite and nonnegative.")

        # Surrogate gradient parameter
        self.gamma = gamma  # Scale factor for surrogate gradient
        self.spike_threshold = spike_threshold  # Spike threshold
        # If True: subtract threshold on spike; else hard reset to 0
        self.soft_reset = soft_reset

        # Historical argument name: constructor percentage becomes absolute std.
        self.weight_variance = _threshold_noise_std(self.spike_threshold, weight_variance)

        # Device and dtype
        self.device = device
        self.dtype = dtype

        # Refractory duration in steps (distinct from the live counter tensor).
        self.ref_per = ref_per
        if ref_per is not None and ref_per > 0:
            self.ref_per_tensor = torch.zeros(
                (batch_size, nb_neurons), device=self.device, dtype=torch.int)
        self.create_layer()
        # DEBUG: Check for NaN/Inf in weights
        if torch.isnan(self.ff_weights).any() or torch.isinf(self.ff_weights).any():
            logger.debug(
                f"Recurrent layer feedforward weights contain NaN or Inf after initialization!")
        else:
            logger.debug(
                f"Recurrent layer feedforward weights initialized: mean={self.ff_weights.mean().item():.6f}, std={self.ff_weights.std(unbiased=False).item():.6f}")
        if torch.isnan(self.rec_weights).any() or torch.isinf(self.rec_weights).any():
            logger.debug(
                f"Recurrent layer recurrent weights contain NaN or Inf after initialization!")
        else:
            logger.debug(
                f"Recurrent layer recurrent weights initialized: mean={self.rec_weights.mean().item():.6f}, std={self.rec_weights.std(unbiased=False).item():.6f}")

    def reset_refractory_perdiod_counter(self):
        """
        Reset all refractory period counters to zero.

        Called at the start of each forward pass to clear refractory states
        from previous batches.
        """
        self.ref_per_tensor = torch.zeros_like(
            self.ref_per_tensor, dtype=torch.int)

    def update_refractory_perdiod_counter(self, spk):
        """
        Update refractory period counters based on spike activity.

        Decrements active counters by 1 and sets counters to ref_per for
        neurons that just spiked.

        Parameters
        ----------
        spk : torch.Tensor
            Binary spike tensor [batch, neurons] where 1 indicates a spike

        Notes
        -----
        Only operates on the current batch slice to handle variable batch sizes.
        """
        current_batch_size = spk.shape[0]
        current_neurons = spk.shape[1]
        if self.ref_per is None:
            raise ValueError(
                "ref_per must be set to update refractory period counter.")
        ref_per_value = int(self.ref_per)
        # Only operate on the current batch slice
        batch_slice = self.ref_per_tensor[:current_batch_size,
                                          :current_neurons]
        # P5a: fixed-shape operations avoid materializing dynamic index lists.
        # Subtract only from positive counters (including preserving negative
        # values), then reset emitted-spike entries. The slice aliases the
        # original tensor; rows/columns outside it remain untouched.
        batch_slice.sub_((batch_slice > 0.0).to(batch_slice.dtype))
        if spk.shape != batch_slice.shape:
            raise IndexError("Spike mask must match the refractory counter slice")
        batch_slice.masked_fill_(spk > 0.0, ref_per_value)

    def create_layer(self):
        """
        Initialize feedforward and recurrent weight matrices.

        Creates and initializes both weight matrices with Gaussian distributions 
        following the Xavier/Glorot Initialization.

        Notes
        -----
        - Feedforward weights: [nb_neurons, nb_inputs]
          Initialization: N(0, fwd_weight_scale/sqrt(nb_inputs))
        - Recurrent weights: [nb_neurons, nb_neurons]
          Initialization: N(0, rec_weight_scale/sqrt(nb_neurons))
        - Both require gradients for learning
        """
        self.ff_weights = torch.empty(
            (self.nb_neurons, self.nb_inputs),
            device=self.device,
            dtype=self.dtype,
        )
        torch.nn.init.normal_(self.ff_weights, mean=0.0,
                              std=self.fwd_weight_scale / (self.nb_inputs ** 0.5),
                              generator=current_generator("initialization"))
        self.rec_weights = torch.empty(
            (self.nb_neurons, self.nb_neurons),
            device=self.device,
            dtype=self.dtype,
        )
        torch.nn.init.normal_(self.rec_weights, mean=0.0,
                              std=self.rec_weight_scale / (self.nb_neurons ** 0.5),
                              generator=current_generator("initialization"))

    def compute_activity(self, input_activity, nb_steps, lower_bound=None, rec_weights=None, return_syn=False):
        """
        Compute spiking activity of recurrent layer over time.

        Simulates recurrent LIF neuron dynamics with optional synaptic filtering,
        refractory period, and membrane potential clamping. Includes recurrent
        connections for temporal processing. Supports both e-prop (hard threshold)
        and BPTT (surrogate gradient) spike generation.

        Parameters
        ----------
        input_activity : torch.Tensor
            Input currents with shape [batch, timesteps, nb_inputs]
        nb_steps : int
            Number of simulation timesteps
        lower_bound : float or None, optional
            Minimum membrane potential (clamping threshold, default: None)
        return_syn : bool, optional
            Include the synaptic-drive history in the returned tuple.
        rec_weights : torch.Tensor or None, optional
            Optional recurrent weight matrix override used only for this
            forward pass. If None, uses self.rec_weights.

        Returns
        -------
        tuple
            (spike_history, pre_reset_membrane_history) where:
            - spike_history : torch.Tensor
                Spike recordings [batch, timesteps, nb_neurons]
            - pre_reset_membrane_history : torch.Tensor
                Pre-reset, optionally clamped membrane [batch, timesteps, nb_neurons].
            If return_syn is True, a third tensor contains the synaptic drive
            history (filtered when enabled), with the same shape.

        Notes
        -----
        - Configured nominal threshold; optional scalar Gaussian noise, shared
          across the batch and neurons, sampled separately each timestep/layer.
          None and zero-percent noise consume no random numbers.
                - Reset mechanism:
                    - Hard reset (default): multiplicative (voltage * (1 - spike))
                    - Soft reset (optional): subtract the realized threshold on emitted spike
        - For e-prop: uses hard threshold (no gradient through spikes)
        - For BPTT: uses surrogate gradient function for differentiability
        - Total input: feedforward input + recurrent input (previous spikes)
        - Synaptic dynamics: syn = alpha * syn + total_input (if alpha > 0)
        - Membrane dynamics: mem = beta * mem + syn (exponential decay)
          or mem = sign(mem)*max(abs(mem)-beta, 0) + syn (linear decay)
        - Refractory period suppresses spike emission while membrane and
          synaptic-current integration continue
        - Current input and the previous recurrent spike are integrated into
          the membrane recorded at the same timestep before thresholding
        """
        synaptic_state = torch.zeros((input_activity.shape[0], self.nb_neurons),
                          device=self.device, dtype=self.dtype)
        post_reset_membrane = torch.zeros((input_activity.shape[0], self.nb_neurons),
                          device=self.device, dtype=self.dtype)
        spikes = torch.zeros((input_activity.shape[0], self.nb_neurons),
                          device=self.device, dtype=self.dtype)

        # always reset the refractory period counter at the beginning of a new forward pass
        if self.ref_per is not None and self.ref_per > 0:
            self.reset_refractory_perdiod_counter()

        pre_reset_membrane_history = []
        spike_history = []
        synaptic_history = [] if return_syn else None
        synaptic_finite_flags = [] if not return_syn else None
        integrity_flags = []
        refractory_rec = [] if self.ref_per is not None and self.ref_per > 0 else None
        # Same-forward histories for manual local eligibility. No BPTT graph changes.
        clamp_rec = [] if self.eprop and lower_bound is not None else None
        threshold_rec = [] if self.eprop or return_syn else None

        # Start with the unmasked mathematical matrix; below, use the active
        # connectivity matrix when autapses are disabled.
        recurrent_weights = self.rec_weights if rec_weights is None else rec_weights
        if not getattr(self, "allow_autapses", False):
            recurrent_connectivity_mask = 1.0 - torch.eye(
                self.nb_neurons,
                device=recurrent_weights.device,
                dtype=recurrent_weights.dtype,
            )
            recurrent_weights = recurrent_weights * recurrent_connectivity_mask

        # Compute recurrent layer activity
        use_manual_step = (self.eprop and not torch.is_grad_enabled()
                           and not self.linear_decay and not self.use_synapse)
        recording_scope = _DIRECT_HIDDEN_HISTORY.get()
        direct_history = (
            recording_scope is not None and recording_scope[0] is self
            and recording_scope[1] is input_activity and type(self) is recurrent_layer
            and use_manual_step and not return_syn
            and type(nb_steps) is int and nb_steps > 0
            and input_activity.ndim == 3
            and input_activity.shape == (spikes.shape[0], nb_steps, self.nb_neurons)
            and spikes.numel() > 0
            and input_activity.layout == torch.strided and input_activity.is_contiguous()
            and input_activity.device == spikes.device and input_activity.dtype == spikes.dtype
            and recurrent_weights.shape == (self.nb_neurons, self.nb_neurons)
            and recurrent_weights.layout == torch.strided
            and recurrent_weights.device == spikes.device and recurrent_weights.dtype == spikes.dtype
            and (refractory_rec is None
                 or self.ref_per_tensor.shape[0] >= spikes.shape[0]
                 and self.ref_per_tensor.shape[1] >= spikes.shape[1]))
        if direct_history:
            # Standard batch-major storage, as produced by stacking contiguous steps.
            pre_reset_membrane_history = spikes.new_empty(input_activity.shape)
            spike_history = spikes.new_empty(input_activity.shape)
        for t in range(nb_steps):
            if use_manual_step:
                (next_post_reset_membrane, spikes, synaptic_drive, membrane_drive,
                 unclamped_membrane_drive, threshold_relative_membrane,
                 refractory_mask) = _step_manual_recurrent(
                    self, input_activity[:, t], recurrent_weights,
                    post_reset_membrane, spikes, lower_bound, clamp_rec, threshold_rec)
            else:
                # Integrate x[t] and the previously emitted z[t-1] into the
                # membrane recorded as v[t], then threshold v[t] to obtain z[t].
                total_input_projection = input_activity[:, t] + \
                    torch.einsum("ab,bc->ac", (spikes, recurrent_weights.t()))
                if self.use_synapse:
                    synaptic_state = self.alpha*synaptic_state + total_input_projection
                    synaptic_drive = synaptic_state
                else:
                    synaptic_drive = total_input_projection

                if self.linear_decay:
                    membrane_drive = _saturating_linear_leak(post_reset_membrane, self.beta) + synaptic_drive
                else:
                    membrane_drive = self.beta*post_reset_membrane + synaptic_drive

                if clamp_rec is not None:
                    clamp_rec.append((membrane_drive >= float(lower_bound)).detach())
                unclamped_membrane_drive = membrane_drive
                if lower_bound is not None:
                    membrane_drive = _MembraneClampMin.apply(
                        membrane_drive, float(lower_bound))

                realized_threshold = _realized_spike_threshold(
                    self.spike_threshold, self.weight_variance)
                threshold_relative_membrane = membrane_drive - realized_threshold
                if threshold_rec is not None:
                    threshold_rec.append(torch.as_tensor(realized_threshold, dtype=threshold_relative_membrane.dtype,
                                                         device="cpu").detach())
                # Use surrogate gradient for BPTT compatibility
                if self.eprop:
                    # For e-prop, use hard threshold (no gradient needed through spikes)
                    spikes = torch.zeros_like(threshold_relative_membrane)
                    spikes[threshold_relative_membrane > 0] = 1
                else:
                    # For BPTT, use surrogate gradient with gamma parameter
                    spikes = cast(torch.Tensor, spike_fn(
                        threshold_relative_membrane, scale=self.gamma, threshold=0.0))
                if self.ref_per is not None and self.ref_per > 0:
                    refractory_mask = self.ref_per_tensor[:spikes.shape[0],
                                                          :spikes.shape[1]] > 0
                else:
                    refractory_mask = torch.zeros_like(spikes, dtype=torch.bool)
                spikes = spikes.masked_fill(refractory_mask, 0.0)

                detached_reset_spikes = spikes.detach()  # We do not want to backprop through the reset

                if self.ref_per is not None and self.ref_per > 0:
                    self.update_refractory_perdiod_counter(detached_reset_spikes)

                if self.soft_reset:
                    # D04: use the same threshold that produced the emitted spike.
                    next_post_reset_membrane = membrane_drive - detached_reset_spikes * realized_threshold
                else:
                    next_post_reset_membrane = membrane_drive * (1.0-detached_reset_spikes)

            with torch.no_grad():
                integrity_flags.append(torch.stack([torch.isfinite(t).all() for t in
                                                    (unclamped_membrane_drive, threshold_relative_membrane, next_post_reset_membrane)]).all())
            if direct_history:
                _record_direct_hidden_step(pre_reset_membrane_history, t, membrane_drive)
                _record_direct_hidden_step(spike_history, t, spikes)
            else:
                pre_reset_membrane_history.append(membrane_drive)
                spike_history.append(spikes)
            if synaptic_history is not None:
                synaptic_history.append(synaptic_drive)
            elif synaptic_finite_flags is not None:
                # Preserve the synaptic-history integrity check without
                # retaining the full tensor or synchronizing on every step.
                with torch.no_grad():
                    synaptic_finite_flags.append(torch.isfinite(synaptic_drive).all())
            if refractory_rec is not None:
                refractory_rec.append(refractory_mask)

            post_reset_membrane = next_post_reset_membrane

        # The direct route filled every timestep; the eager route assembles lists.
        if not direct_history:
            pre_reset_membrane_history = torch.stack(pre_reset_membrane_history, dim=1)
            spike_history = torch.stack(spike_history, dim=1)
        if synaptic_history is not None:
            synaptic_history = torch.stack(synaptic_history, dim=1)
        if not bool(torch.stack(integrity_flags).all()):
            raise FloatingPointError('Non-finite pre-clamp, threshold difference or reset state')
        if synaptic_history is not None:
            finite_tensors([('synaptic history', synaptic_history)], 'neuron dynamics')
        elif not bool(torch.stack(synaptic_finite_flags).all()):
            raise FloatingPointError('neuron dynamics: non-finite synaptic history')
        # Boolean suppression mask [B,T,N] when refractoriness is enabled;
        # otherwise None. Threshold history below is one scalar per step [T].
        self.refractory_rec = (
            torch.stack(refractory_rec, dim=1)
            if refractory_rec is not None else None
        )
        # Manual e-prop only, with a lower bound: [B,T,N] boolean mask of
        # the unclamped drive >= lower_bound; otherwise None.
        self.clamp_rec = torch.stack(clamp_rec, dim=1) if clamp_rec is not None else None
        # Threshold history is available for e-prop or extended recordings.
        self.threshold_rec = (torch.stack(threshold_rec).to(pre_reset_membrane_history.device)
                              if threshold_rec is not None else None)
        if return_syn:
            return spike_history, pre_reset_membrane_history, synaptic_history
        return spike_history, pre_reset_membrane_history


class RA_I_mechanoreceptor():
    """
    Models the fast-adapting (RA-I) mechanoreceptor response in tactile sensors.

    This class monitors rapid changes in taxel sensor values and converts these changes into discrete events 
    when a specified threshold is exceeded. The step() method computes the number and timing of events based 
    on the difference between current taxel readings and the last stored values, taking into account a 
    refractory period. The remove_old_events() method clears events older than a given time, and the reset() 
    method reinitializes the internal state. Events are stored as a numpy array with each row containing the event 
    time and the corresponding channel index.
    """

    def __init__(self, taxel_values, fa_threshold, ref_period=0.003):
        """
        Initialize the RA_I_mechanoreceptor.

        Args:
            channels (list of int): List of channel indices to monitor.
            taxel_values (array-like): Initial taxel values for each channel.
            split_fa_channels (bool): If True, events are split by polarity (increase/decrease).
            fa_threshold (float): Minimum change in taxel value to trigger an event.
            ref_period (float): Refractory period for event generation.
        """

        # self.channels = channels
        self.fa_threshold = fa_threshold
        self.last_taxel_value = np.array(taxel_values, copy=True)
        self.events = np.empty((0, 2), dtype=float)  # time, channel
        self.ref_period = ref_period
        self.last_events = np.zeros_like(self.last_taxel_value, dtype=float)

    def reset(self):
        """
        Reset the last taxel values and clear all stored events.

        This is useful for reinitializing the RA-I response, for example, at the start of a new sequence or epoch.
        """

        self.last_taxel_value.fill(0.0)
        self.last_events.fill(0.0)
        self.events = np.empty((0, 2), dtype=float)

    def remove_old_events(self, t):
        """
        Remove all events that occurred before time t.

        Args:
            t (float): The cutoff time. Events with time < t are removed.
        """

        self.events = self.events[self.events[:, 0] >= t]

    def step(self, taxel_values, current_time, last_time):
        """
        Update the RA-I response based on new taxel values and generate events if the threshold is exceeded.

        For each channel, if the change in taxel value since the last update exceeds the threshold,
        one or more events are generated. If split_fa_channels is True, the polarity of the change
        (increase or decrease) is recorded.

        Args:
            taxel_values (array-like): New taxel values for each channel.
            current_time (float): Current time.
            last_time (float): Last update time.
        """

        # Strict threshold-crossing count per channel.
        nb_events_req = np.floor(
            np.abs(taxel_values - self.last_taxel_value) / self.fa_threshold).astype(int)

        active_channels = np.where(nb_events_req > 0)[0]
        if active_channels.size == 0:
            return np.empty((0, 2), dtype=float)

        eps = 1e-12
        new_events = np.empty((0, 2), dtype=float)
        for channel in active_channels:
            requested = int(nb_events_req[channel])

            # Keep one-sided window policy: exclude last_time, allow current_time.
            first_allowed = max(
                last_time + eps, self.last_events[channel] + self.ref_period)
            if first_allowed > current_time:
                self.last_taxel_value[channel] = taxel_values[channel]
                continue

            # A zero refractory period means that event generation is not
            # rate-limited. In that case the threshold-crossing count itself
            # is the only required cap; dividing by the period would produce
            # infinity.
            if self.ref_period == 0:
                max_events = requested
            else:
                max_events = int(
                    np.floor(
                        (current_time - first_allowed) / self.ref_period
                    )
                ) + 1
            n_events = min(requested, max_events)
            if n_events <= 0:
                self.last_taxel_value[channel] = taxel_values[channel]
                continue

            if n_events == 1:
                times = np.array([current_time], dtype=float)
            else:
                dt = (current_time - first_allowed) / (n_events - 1)
                dt = max(dt, self.ref_period)
                times = current_time - \
                    np.arange(n_events - 1, -1, -1, dtype=float) * dt

            y_arr = np.full(times.shape, channel)
            new_events = np.vstack(
                (new_events, np.column_stack((times, y_arr))))

            self.last_events[channel] = times[-1]
            self.last_taxel_value[channel] = taxel_values[channel]

        if new_events.size > 0:
            self.events = np.append(self.events, new_events, axis=0)
            return new_events[np.argsort(new_events[:, 0])]
        return np.empty((0, 2), dtype=float)


class SA_II_mechanoreceptor():
    """
    Models the event-based response of Slowly-Adapting type II (SA-II) mechanoreceptors.

    This class generates events for each channel based on the absolute value of the taxel (tactile sensor) values.
    The event rate is determined by the distance from the maximum taxel value (255), scaled by a slope parameter.
    Events are generated at regular intervals according to this rate and stored as a numpy array with columns for event time and channel index.

    Attributes:
        channels (list of int): List of channel indices to monitor.
        slope (float): Scaling factor for converting taxel value to event rate.
        events (np.ndarray): Array of shape (N, 2) where each row is [time, channel].
    """

    def __init__(self, channels, max_frequ, ref_period=0.003):
        """
        Initialize the SA_II_mechanoreceptor object.

        Args:
            channels (list of int): List of channel indices to monitor.
            slope (float): Scaling factor for converting taxel value to event rate.
        """
        slope = max_frequ / 255.0  # Hz per taxel value
        self.slope = slope
        self.events = np.empty((0, 2), dtype=float)  # time, channel
        self.last_events = np.zeros(channels, dtype=float)
        self.ref_period = ref_period

    def reset(self):
        """
        Reset the event storage for all channels.

        This method clears all stored events, reinitializing the SA-II response.
        """

        self.events = np.empty((0, 2), dtype=float)
        self.last_events.fill(0.0)

    def remove_old_events(self, t):
        """
        Remove events that occurred before time t for all channels.

        Args:
            t (float): The cutoff time. Events with time < t are removed.
        """

        self.events = self.events[self.events[:, 0] >= t]

    def step(self, taxel_values, current_time, last_time):
        """
        Update the SA-II response based on new taxel values and generate events at the appropriate rate.

        For each channel, computes the event rate as a function of the taxel value and slope, and generates events at regular intervals between the last event time and the current time. Adds new events to the event storage for each channel.

        Args:
            taxel_values (array-like): New taxel values for each channel.
            current_time (float): Current time.
            last_time (float): Last update time.
        """

        # Only channels with value > 0 can generate events
        active_mask = taxel_values > 0
        active_channels = np.where(active_mask)[0]
        if active_channels.size == 0:
            # logger.debug("No active channels for SA-II mechanoreceptor.")
            return np.empty((0, 2), dtype=float)

        local_frequ = taxel_values[active_channels] * self.slope  # Hz
        dt_sa_events = np.maximum(1 / local_frequ, self.ref_period)  # sec

        # For each active channel, generate event times
        new_events = np.empty((0, 2), dtype=float)
        for idx, channel in enumerate(active_channels):
            dt = dt_sa_events[idx]
            # Find last event time for this channel
            last_event_time = self.last_events[channel]
            # Generate event times within the window current_time and last_time taking into last_event_time

            eps = 1e-12
            first_allowed = max(last_time + eps, last_event_time + dt)
            if first_allowed > current_time:
                continue

            n_events = int(np.floor((current_time - first_allowed) / dt)) + 1
            event_times = current_time - \
                np.arange(n_events - 1, -1, -1, dtype=float) * dt

            if event_times.size > 0:
                # Channel indices start from 0
                y_arr = np.full(event_times.shape, channel)
                # Stack as (N, 2) array
                new_events = np.vstack(
                    (new_events, np.column_stack((event_times, y_arr))))

        if new_events.size > 0:
            # Append all new events at once
            self.events = np.append(self.events, new_events, axis=0)

            # Update per-channel last event time with the last event emitted in this step.
            for channel in active_channels:
                channel_events = new_events[new_events[:, 1] == channel]
                if channel_events.size > 0:
                    self.last_events[channel] = channel_events[-1, 0]

            return new_events[np.argsort(new_events[:, 0])]
        return np.empty((0, 2), dtype=float)


class SA_II_alt_mechanoreceptor():
    """
    Models the event-based response of Slowly-Adapting type II (SA-II) mechanoreceptors with alternative encoding.

    This class generates events for each channel based on the taxel (tactile sensor) values with an encoding
    opposite to the standard SA-II. The event rate is proportional to the taxel value itself, meaning:
    - High taxel values (near 255) generate high frequency events
    - Low taxel values (near 0) generate low frequency events

    This represents the alternative SA-II type found in research where frequency increases with pressure.

    Attributes:
        channels (list of int): List of channel indices to monitor.
        slope (float): Scaling factor for converting taxel value to event rate.
        events (np.ndarray): Array of shape (N, 2) where each row is [time, channel].
    """

    def __init__(self, channels, slope):
        """
        Initialize the SA_II_mechanoreceptor object.

        Args:
            channels (list of int): List of channel indices to monitor.
            slope (float): Scaling factor for converting taxel value to event rate.
        """

        self.slope = slope
        self.events = np.empty((0, 2), dtype=float)  # time, channel
        self.last_events = np.zeros(channels, dtype=float)

    def reset(self):
        """
        Reset the event storage for all channels.

        This method clears all stored events, reinitializing the SA-II response.
        """

        self.events = np.empty((0, 2), dtype=float)

    def remove_old_events(self, t):
        """
        Remove events that occurred before time t for all channels.

        Args:
            t (float): The cutoff time. Events with time < t are removed.
        """

        self.events = self.events[self.events[:, 0] >= t]

    def step(self, taxel_values, current_time, last_time):
        """
        Update the SA-II alt response based on new taxel values and generate events at the appropriate rate.

        For each channel, computes the event rate as a function of the inverse taxel value and slope, and generates events at regular intervals between the last event time and the current time. Adds new events to the event storage for each channel.

        Args:
            taxel_values (array-like): New taxel values for each channel.
            current_time (float): Current time.
            last_time (float): Last update time.
        """

        # Only channels with value > 0 can generate events
        active_mask = taxel_values < 255
        active_channels = np.where(active_mask)[0]
        if active_channels.size == 0:
            # logger.debug("No active channels for SA-II mechanoreceptor.")
            return np.empty((0, 2), dtype=float)

        local_frequ = (255 - taxel_values[active_channels]) * self.slope  # Hz
        dt_sa_events = 1 / local_frequ  # sec

        # For each active channel, generate event times
        new_events = np.empty((0, 2), dtype=float)
        for idx, channel in enumerate(active_channels):
            dt = dt_sa_events[idx]
            # Find last event time for this channel
            last_event_time = self.last_events[channel]
            # Generate event times within the window current_time and last_time taking into last_event_time

            if last_event_time + dt > current_time:
                # No new events if first event is after current time (no projection into the future)
                continue
            elif last_event_time + dt < last_time:
                # set first event to last_time if last event + dt is before last_time (no projection into the past)
                event_times = np.arange(
                    last_time, current_time, dt)
            else:
                # set first event to last_event_time + dt (falls within the window and respects the correct frequency)
                event_times = np.arange(
                    last_event_time + dt, current_time, dt)

            if event_times.size > 0:
                # Channel indices start from 1
                y_arr = np.full(event_times.shape, channel + 1)
                # Stack as (N, 2) array
                new_events = np.vstack(
                    (new_events, np.column_stack((event_times, y_arr))))

        if new_events.size > 0:
            # Append all new events at once
            self.events = np.append(self.events, new_events, axis=0)

            # Get the index of the last occurrence for each unique channel id
            last_indices = np.r_[np.nonzero(np.diff(new_events[:, 1]))[
                0], len(new_events[:, 1])-1]
            unique_channels = new_events[last_indices, 1].astype(int) - 1
            unique_times = new_events[last_indices, 0]

            # Update last_events for each channel found in new_events
            self.last_events[unique_channels] = unique_times

            return new_events[np.argsort(new_events[:, 0])]
        return np.empty((0, 2), dtype=float)


class AdExLIF_neuron(nn.Module):
    NeuronState = namedtuple('NeuronState', ['V', 'W', 'spk'])

    def __init__(
            self,
            nb_inputs,
            dt=1.,
            Vr=0.0,
            Vth=1.0,
            Vrh=0.0,
            Vreset=0.0,
            a=0.0,
            b=0.0,
            R=1.0,
            taum=1.0,
            tauw=1.0,
            device='cpu'
    ):
        super(AdExLIF_neuron, self).__init__()

        self.linear = torch.ones(1, nb_inputs).to(device)
        self.dt = dt
        self.N = nb_inputs

        self.Vr = Vr
        self.Vth = Vth
        self.Vrh = Vrh
        self.Vreset = Vreset
        self.a = a
        self.b = b
        self.R = R
        self.taum = taum
        self.tauw = tauw

        self.device = device

        self.state = self.NeuronState(
            V=torch.zeros(1, self.N, device=self.device) + self.Vr,
            W=torch.zeros(1, self.N, device=self.device),
            spk=torch.zeros(1, self.N, device=self.device)
        )

    def forward(self, input):
        # print(1)
        V = self.state.V
        W = self.state.W
        I = (self.linear * input)
        dV = (-(V - self.Vr) + self.dt * torch.exp((V - self.Vrh) /
              self.dt) + self.R * (I - W)) / (self.taum)
        dW = (self.a * (V - self.Vr) - W) / self.tauw

        V = V + self.dt * dV
        W = W + self.dt * dW

        spk = spike_fn(V - self.Vth)

        W = (1 - spk) * W + (spk) * (W + self.b)
        V = (1 - spk) * V + (spk) * self.Vreset

        self.state = self.NeuronState(V=V, W=W, spk=spk)
        return spk

    def reset(self):
        self.state = self.NeuronState(
            V=torch.zeros(1, self.N, device=self.device) + self.Vr,
            W=torch.zeros(1, self.N, device=self.device),
            spk=torch.zeros(1, self.N, device=self.device)
        )


class CuBaLIF_neuron(nn.Module):
    NeuronState = namedtuple("NeuronState", ["V", "syn", "spk"])

    def __init__(
            self,
            nb_inputs,
            dt=1/1000,
            alpha=1.0,
            beta=1.0,
            thr=1.0,
            R=1.0,
            device='cpu'
    ):
        super(CuBaLIF_neuron, self).__init__()

        self.nb_inputs = nb_inputs
        self.alpha = alpha
        self.beta = beta
        self.threshold = thr
        # self.V_rest = -0.04  # -40mV
        self.R = R
        self.dt = dt

        self.device = device

        self.state = self.NeuronState(
            V=torch.zeros(1, self.nb_inputs,
                          device=self.device),
            syn=torch.zeros(1, self.nb_inputs,
                            device=self.device),
            spk=torch.zeros(1, self.nb_inputs, device=self.device),
        )

    def forward(self, input):
        V = self.state.V
        spk = self.state.spk
        syn = self.state.syn

        # syn = self.alpha*syn + spk
        # V = (self.beta * V + (1.0-self.beta) * input *
        #      self.R + (1.0-self.beta)*syn) * (1.0 - spk)
        syn = self.alpha*syn + input*self.R
        V = (self.beta * V + syn) * (1.0 - spk)  # reset mechanism: zero
        spk = spike_fn(V-self.threshold)

        self.state = self.NeuronState(V=V, syn=syn, spk=spk)

        return spk

    def reset(self):
        self.state = self.NeuronState(
            V=torch.zeros(1, self.nb_inputs, device=self.device),
            syn=torch.zeros(1, self.nb_inputs, device=self.device),
            spk=torch.zeros(1, self.nb_inputs, device=self.device),
        )


class IZ_neuron(nn.Module):
    # u = membrane recovery variable
    NeuronState = namedtuple('NeuronState', ['V', 'u', 'spk'])

    def __init__(
        self,
        nb_inputs,
        dt=1/1000,
        a=0.02,
        b=0.2,
        c=-65,
        d=8,
        device='cpu'
    ):
        super(IZ_neuron, self).__init__()

        # One-to-one synapse
        self.linear = nn.Parameter(torch.ones(
            1, nb_inputs))
        self.N = nb_inputs
        # define some constants
        self.spike_value = 35  # spike threshold

        # define parameters
        self.a = a
        self.b = b
        self.c = c  # reset potential
        self.d = d
        self.dt = dt*1E3  # convert from sec to ms

        self.device = device

        self.state = self.NeuronState(
            V=torch.ones(1, self.N, device=self.device) * self.c,
            u=torch.zeros(
                1, self.N, device=self.device) * self.b*self.c,
            spk=torch.zeros(1, self.N, device=self.device)
        )

    def forward(self, input):
        V = self.state.V
        u = self.state.u

        numerical_res = round(self.dt)
        if self.dt > 1:
            output_spike = torch.zeros_like(self.state.spk)
            for i in range(numerical_res):
                V = V + (((0.04 * V + 5) * V) + 140 - u + input)
                u = u + self.a * (self.b * V - u)

                # create spike when threshold reached
                spk = spike_fn(V - self.spike_value)
                output_spike = output_spike + spk

                # (reset membrane voltage) or (only update)
                V = (spk * self.c) + ((1 - spk) * V)
                # (reset recovery) or (update currents)
                u = (spk * (u + self.d)) + ((1 - spk) * u)
        else:
            V = V + self.dt*(((0.04 * V + 5) * V) + 140 - u + input)
            u = u + self.dt*self.a * (self.b * V - u)

            # create spike when threshold reached
            spk = spike_fn(V - self.spike_value)
            output_spike = spk

            # (reset membrane voltage) or (only update)
            V = (spk * self.c) + ((1 - spk) * V)
            # (reset recovery) or (update currents)
            u = (spk * (u + self.d)) + ((1 - spk) * u)

        self.state = self.NeuronState(V=V, u=u, spk=spk)

        return spk

    def reset(self):
        self.state = self.NeuronState(
            V=torch.ones(1, self.N, device=self.device) * self.c,
            u=torch.zeros(
                1, self.N, device=self.device) * self.b*self.c,
            spk=torch.zeros(1, self.N, device=self.device)
        )


class LIF_neuron(nn.Module):
    NeuronState = namedtuple("NeuronState", ["V", "spk"])

    def __init__(
            self,
            nb_inputs,
            dt=1/1000,
            beta=1.0,
            thr=1.0,
            R=1.0,
            device='cpu'
    ):
        super(LIF_neuron, self).__init__()

        self.nb_inputs = nb_inputs
        self.beta = beta
        self.threshold = thr
        # self.V_rest = -0.04  # -40mV
        self.R = R
        self.dt = dt

        self.device = device

        self.state = self.NeuronState(
            V=torch.zeros(1, self.nb_inputs, device=self.device),
            spk=torch.zeros(1, self.nb_inputs, device=self.device),
        )

    def forward(self, input):

        V = self.state.V
        spk = self.state.spk

        # V = (self.beta * V + (1.0-self.beta) * input * self.R) * (1.0 - spk)
        V = (self.beta * V + input * self.R) * \
            (1.0 - spk)  # reset mechanism: zero
        spk = spike_fn(V-self.threshold)

        self.state = self.NeuronState(V=V, spk=spk)

        return spk

    def reset(self):
        self.state = self.NeuronState(
            V=torch.zeros(1, self.nb_inputs, device=self.device),
            spk=torch.zeros(1, self.nb_inputs, device=self.device),
        )


class MN_neuron(nn.Module):
    NeuronState = namedtuple("NeuronState", ["V", "i1", "i2", "Thr", "spk"])

    def __init__(
        self,
        nb_inputs,
        dt=1 / 1000,
        a=5,
        A1=10,
        A2=-0.6,
        b=10,
        G=50,
        k1=200,
        k2=20,
        R1=0,
        R2=1,
        device='cpu'
    ):  # default combination: M2O of the original paper
        super(MN_neuron, self).__init__()

        # One-to-one synapse
        self.linear = nn.Parameter(torch.ones(
            1, nb_inputs))
        self.N = nb_inputs
        one2N_matrix = torch.ones(1, nb_inputs)
        # define some constants
        self.C = 1
        self.EL = -0.07  # V
        self.Vr = -0.07  # V
        self.Tr = -0.06  # V
        self.Tinf = -0.05  # V

        # define parameters
        self.a = a
        self.A1 = A1
        self.A2 = A2
        self.b = b  # 1/s
        self.G = G * self.C  # 1/s
        self.k1 = k1  # 1/s
        self.k2 = k2  # 1/s
        self.R1 = R1  # not Ohm?
        self.R2 = R2  # not Ohm?
        self.dt = dt  # get dt from sample rate!

        # set up missing parameters
        self.a = nn.Parameter(one2N_matrix * self.a)
        self.A1 = nn.Parameter(one2N_matrix * self.A1 *
                               self.C)
        self.A2 = nn.Parameter(one2N_matrix * self.A2 *
                               self.C)

        self.device = device
        self.state = self.NeuronState(
            V=torch.ones(1, self.N, device=self.device) * self.EL,
            i1=torch.zeros(1, self.N, device=self.device),
            i2=torch.zeros(1, self.N, device=self.device),
            Thr=torch.ones(1, self.N, device=self.device) * self.Tinf,
            spk=torch.zeros(1, self.N, device=self.device),
        )

    def forward(self, input):
        V = self.state.V
        i1 = self.state.i1
        i2 = self.state.i2
        Thr = self.state.Thr

        i1 += -self.k1 * i1 * self.dt
        i2 += -self.k2 * i2 * self.dt
        V += self.dt * (self.linear * input + i1 + i2 -
                        self.G * (V - self.EL)) / self.C
        Thr += self.dt * (self.a * (V - self.EL) - self.b * (Thr - self.Tinf))

        spk = spike_fn(V - Thr)

        i1 = (1 - spk) * i1 + (spk) * (self.R1 * i1 + self.A1)
        i2 = (1 - spk) * i2 + (spk) * (self.R2 * i2 + self.A2)
        Thr = ((1 - spk) * Thr) + \
            ((spk) * torch.max(Thr, torch.tensor(self.Tr, device=self.device)))
        V = ((1 - spk) * V) + ((spk) * self.Vr)

        self.state = self.NeuronState(V=V, i1=i1, i2=i2, Thr=Thr, spk=spk)

        return spk

    def reset(self):
        self.state = self.NeuronState(
            V=torch.ones(1, self.N, device=self.device) * self.EL,
            i1=torch.zeros(1, self.N, device=self.device),
            i2=torch.zeros(1, self.N, device=self.device),
            Thr=torch.ones(1, self.N, device=self.device) * self.Tinf,
            spk=torch.zeros(1, self.N, device=self.device),
        )
