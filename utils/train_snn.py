"""train_snn.py

Training procedures for spiking neural networks with e-prop and BPTT algorithms.

Implements network construction, training loops, weight initialization, and optimization
for recurrent spiking neural networks. Supports both e-prop (eligibility propagation) and
BPTT (backpropagation through time) learning rules with configurable neuron dynamics,
regularization, weight quantization, and training hyperparameters for tactile braille 
letter classification.

Key Components:
- build_and_train: High-level network construction and training orchestration
- train: Main training loop with batch processing and optimization
- grads_batch: E-prop gradient computation using eligibility traces
- copy_layers: Deep copy utility for saving best model weights

Training Features:
- Supports e-prop (online, memory-efficient) and BPTT (standard backprop)
- Adamax optimizer with configurable learning rates
- Optional weight quantization via straight-through estimator
- L1 and L2 spike regularization for controlling network activity
- Stratified train/test splits with progress monitoring
- Best model tracking based on validation accuracy or final epoch
- Comprehensive logging for network diagnostics (DEBUG level)

Author: Simon F. Muller-Cleve
Date: January 15, 2026
"""

import copy
import logging
import os
import resource
import sys
import time
from functools import wraps
from collections.abc import Callable
from typing import cast
import numpy as np
import torch

from .rsnn_checkpoint import ModelCheckpoint, apply_checkpoint, load_model_checkpoint
from .rsnn_integrity import (POLICY, require_precision, check_masters, check_batch,
    check_activity, check_update_inputs, check_optimizer, temporal_sum,
    require_accuracy, _bounded_activity_scope)
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler, TensorDataset
from tqdm import tqdm

from .neuron_models import (feedforward_layer, recurrent_layer, ste_fn,
                            normalize_quantization_bits, quantize_weight)
from .snn import compute_winning_neuron, run_snn
from .validate_snn import compute_classification_accuracy
from .rsnn_rng import RNGStreams, VERSION as RNG_VERSION, master_seed, rng_scope, evaluation_params
from .weight_telemetry import WeightTelemetry
from .validation_samples import validate_sample_configuration, validation_identity
from .gradient_telemetry import (sample_epoch, empty_gradient_record,
                                 component_gradients, summarize_gradients, validate_gradient_interval)
from .classification_metrics import (ClassificationMetrics, append_history,
                                     classification_window, expected_correctness, epoch_record,
                                     resolve_supervision)

# Get logger instance
logger = logging.getLogger('braille_training')

# Bellec et al. report gamma_pd=0.3 for the triangular LIF/ALIF
# pseudo-derivative.  Keep this paper-specific convention internal so the
# existing --gamma option can retain its meaning for BPTT and Frenkel's
# implementation-defined STE without adding another CLI argument.
BELLEC_PSEUDO_DERIVATIVE_DAMPENING = 0.3


def _process_rss_bytes() -> int:
    """Return the current process resident memory, falling back to peak RSS."""
    try:
        with open('/proc/self/statm', encoding='ascii') as statm:
            resident_pages = int(statm.read().split()[1])
        return resident_pages * os.sysconf('SC_PAGE_SIZE')
    except (OSError, ValueError, IndexError):
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS and some BSDs report bytes.
        return int(peak_rss * 1024 if sys.platform.startswith('linux') else peak_rss)


def _format_bytes(value: int) -> str:
    """Format a byte count using binary units."""
    amount = float(value)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if amount < 1024.0 or unit == 'TiB':
            return f"{amount:.1f} {unit}"
        amount /= 1024.0
    raise AssertionError("unreachable")


class _PerformanceTracker:
    """Collect lightweight process and CUDA statistics for debug logs."""

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)
        self.cuda_enabled = self.device.type == 'cuda' and torch.cuda.is_available()
        self.wall_start = time.perf_counter()
        self.cpu_start = time.process_time()

    def reset(self) -> None:
        if self.cuda_enabled:
            torch.cuda.synchronize(self.device)
        self.wall_start = time.perf_counter()
        self.cpu_start = time.process_time()

    def summary(self, samples: int) -> str:
        if self.cuda_enabled:
            torch.cuda.synchronize(self.device)
        wall_seconds = time.perf_counter() - self.wall_start
        cpu_seconds = time.process_time() - self.cpu_start
        return self._format_summary(wall_seconds, cpu_seconds, samples)

    def summary_since(
        self,
        wall_start: float,
        cpu_start: float,
        samples: int,
    ) -> str:
        """Summarize an interval without resetting the batch timer."""
        if self.cuda_enabled:
            torch.cuda.synchronize(self.device)
        return self._format_summary(
            time.perf_counter() - wall_start,
            time.process_time() - cpu_start,
            samples,
        )

    def _format_summary(
        self,
        wall_seconds: float,
        cpu_seconds: float,
        samples: int,
    ) -> str:
        fields = [
            f"wall={wall_seconds:.3f}s",
            f"throughput={samples / wall_seconds:.1f} samples/s" if wall_seconds > 0 else "throughput=n/a",
            f"process_cpu={100.0 * cpu_seconds / wall_seconds:.1f}%" if wall_seconds > 0 else "process_cpu=n/a",
            f"process_rss={_format_bytes(_process_rss_bytes())}",
        ]
        if self.cuda_enabled:
            free_memory, total_memory = torch.cuda.mem_get_info(self.device)
            fields.extend([
                f"gpu_allocated={_format_bytes(torch.cuda.memory_allocated(self.device))}",
                f"gpu_reserved={_format_bytes(torch.cuda.memory_reserved(self.device))}",
                f"gpu_peak_allocated={_format_bytes(torch.cuda.max_memory_allocated(self.device))}",
                f"gpu_peak_reserved={_format_bytes(torch.cuda.max_memory_reserved(self.device))}",
                f"gpu_free={_format_bytes(free_memory)}",
                f"gpu_total={_format_bytes(total_memory)}",
            ])
            try:
                fields.append(f"gpu_utilization={torch.cuda.utilization(self.device)}%")
            except (AttributeError, RuntimeError, ModuleNotFoundError):
                # Utilization needs optional NVML support on some PyTorch builds.
                pass
        return ", ".join(fields)


def _file_only_during_training(func):
    """Mark the logger as training-active and restore its state afterward."""
    @wraps(func)
    def wrapped(*args, **kwargs):
        previous_training_state = getattr(logger, '_training_active', False)
        logger._training_active = True
        try:
            return func(*args, **kwargs)
        finally:
            logger._training_active = previous_training_state

    return wrapped


def hidden_spike_regularizers(hidden_spikes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return L1 and squared mean-count L2 for hidden spikes [batch, time, neuron].

    L1 averages spike counts across samples and neurons. L2 squares each
    neuron's mean spike count across samples, then averages over neurons.
    Normalizing before squaring removes the quadratic batch-size dependence.
    Both quantities retain gradients and use the full recorded sequence.
    """
    spike_counts = temporal_sum(hidden_spikes)
    if not spike_counts.is_floating_point():
        spike_counts = spike_counts.to(torch.float64)
    return spike_counts.mean(), spike_counts.mean(dim=0).square().mean()


def _normalize_eprop_mode(mode: str) -> str:
    alias_map = {
        'experimental': 'frenkel',
        'frenkel': 'frenkel',
        'traditional': 'bellec',
        'bellec': 'bellec',
    }
    normalized = alias_map.get(str(mode).lower())
    if normalized is None:
        raise ValueError(
            f"Unknown eprop_mode '{mode}'. Expected one of: "
            "frenkel, bellec (aliases: experimental, traditional)."
        )
    return normalized


def _validate_eprop_decay_mode(params: dict, *, log_success: bool = False) -> None:
    """Reject neuron dynamics not covered by the e-prop recursions."""
    if not params.get('eprop', False):
        return

    mode = _normalize_eprop_mode(params.get('eprop_mode', 'frenkel'))
    if params.get('linear_decay', False):
        message = (
            f"E-prop mode '{mode}' requires exponential membrane decay because "
            "its eligibility traces use multiplicative decay factors. "
            "Linear decay is not supported; disable --linear_decay."
        )
        logger.error(message)
        raise ValueError(message)

    if params.get('synapse', False):
        message = (
            f"E-prop mode '{mode}' does not yet implement the two-state "
            "synaptic-current eligibility recursion. Disable --synapse."
        )
        logger.error(message)
        raise ValueError(message)

    if log_success:
        logger.info(
            "E-prop mode '%s' is using exponential membrane decay; "
            "linear decay is unsupported for e-prop eligibility traces.",
            mode,
        )


def _eprop_spike_derivative(
    voltage: torch.Tensor,
    nominal_threshold: float,
    params: dict,
    mode: str,
    refractory_mask: torch.Tensor | None = None,
    realized_threshold: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the mode-specific spike surrogate, masked during refractoriness."""
    if not np.isfinite(nominal_threshold) or nominal_threshold <= 0.0:
        raise ValueError(f"spike_threshold must be > 0 for e-prop, got {nominal_threshold}")

    triangular_support = torch.clamp(
        1.0 - torch.abs((voltage - (nominal_threshold if realized_threshold is None else realized_threshold)) / nominal_threshold),
        min=0.0,
    )
    if mode == 'bellec':
        derivative = (
            BELLEC_PSEUDO_DERIVATIVE_DAMPENING
            / nominal_threshold
            * triangular_support
        )
    else:
        # Frenkel specifies a programmable LUT rather than one analytic STE.
        # The repository retains its configured triangular STE amplitude.
        derivative = float(params['gamma']) * triangular_support

    if refractory_mask is not None:
        derivative = derivative.masked_fill(refractory_mask, 0.0)
    return derivative


def build_and_train(
    params: dict,
    ds_train: TensorDataset,
    ds_test: TensorDataset,
    resume_weights: dict[str, np.ndarray] | ModelCheckpoint | None = None,
    ds_validation: TensorDataset | None = None,
    model_callback: Callable[[float, float], None] | None = None,
    *, metric_history: dict | None = None, epoch_callback=None, validation_sample_callback=None,
) -> tuple:
    """
    Build and train a recurrent spiking neural network for braille letter classification.

    This function constructs a two-layer spiking neural network (recurrent hidden layer and
    feedforward readout layer), initializes weights, configures neuron dynamics, and trains
    the network using either e-prop or BPTT. It tracks performance metrics and returns the
    best performing model along with training history.

    Parameters
    ----------
    params : dict
        Dictionary containing experimental parameters including:

        Network Architecture:
        - 'nb_input_copies' : int
            Number of times to replicate each input channel
        - 'nb_hidden' : int
            Number of neurons in the recurrent hidden layer
        - 'letters' : list of str
            List of output class labels (determines output layer size)
        - 'selected_channels' : list of int or None
            Taxel indices to use (determines input size: 2 * len(selected_channels))

        Neuron Dynamics:
        - 'tau_mem' : float
            Membrane time constant (seconds) for feedforward layers
        - 'tau_mem_rec' : float
            Membrane time constant (seconds) for recurrent layer
        - 'tau_ratio' : float
            Ratio of tau_mem to tau_syn (synaptic time constant)
        - 'time_step' : float
            Simulation timestep (seconds)
        - 'synapse' : bool
            If True, enables synaptic dynamics; if False, disables them (alpha=0)
        - 'linear_decay' : bool
            If True, uses linear membrane decay; if False, uses exponential
        - 'ref_per_timesteps' : int or None
            Refractory period duration in timesteps
        - 'lower_bound' : float or None
            Minimum membrane potential (clamping threshold)

        E-prop Specific:
        - 'eprop' : bool
            If True, uses e-prop; if False, uses BPTT
        Eligibility decays are the recurrent membrane and readout membrane
        retention factors; canonical LIF e-prop has no independent trace-time
        configuration.

        Weight Initialization:
        - 'fwd_weight_scale' : float
            Scale factor for feedforward weight initialization
        - 'weight_scale_factor' : float
            Multiplier for recurrent weights (rec_scale = fwd_scale * factor)

        Training:
        - 'batch_size' : int
            Number of samples per training batch
        - 'epochs' : int
            Number of training epochs
        - 'learning_rate' : float
            Initial learning rate for Adamax optimizer
        - 'quantize_weights' : int or None
            Symmetric weight quantization bit depth (1-64), or None to disable.

        Regularization:
        - 'reg_spikes' : float
            L1 regularization coefficient for total spike count
        - 'reg_neurons' : float
            L2 regularization coefficient for per-neuron spike activity

        Other:
        - 'device' : str
            Device for computation ("cuda:0", "cpu", etc.)
        - 'dtype_torch' : torch.dtype
            Data type for tensors
        - 'debug' : bool
            If True, enables detailed diagnostic output

    ds_train : TensorDataset
        Training dataset containing (input_data, labels) pairs
        Input shape: [n_samples, time_steps, n_channels]

    ds_test : TensorDataset
        Test dataset containing (input_data, labels) pairs
        Input shape: [n_samples, time_steps, n_channels]

    ds_validation : TensorDataset or None
        Validation dataset used exclusively to select the best epoch. When it is
        omitted, the final completed epoch is retained without evaluating test.

    model_callback : callable or None
        Optional callback invoked whenever an epoch produces a strictly better
        selection accuracy. Arguments are selection (normally validation) and
        training accuracy. The test set is not evaluated during validation-
        based model selection.

    resume_weights : ModelCheckpoint, dict or None
        Optional weight dictionary used to initialize the model before training.
        Expected keys: 'rec_ff_weights', 'rec_rec_weights', 'out_weights'.

    Returns
    -------
    tuple
        (loss_hist_epochs, accs_hist_epochs, best_layers, eprop_decays,
        initial_weights) where:

        - loss_hist_epochs : list of float
            Training loss values per epoch (length: epochs)
        - accs_hist_epochs : list of lists
            [[train_accuracies], [selection_accuracies]] per epoch
            Each sublist has length: epochs
            Accuracies are floats in range [0.0, 1.0]
            ``selection_accuracies`` contains validation accuracy when a
            validation set is supplied, otherwise NaN (no selection accuracy).
        - best_layers : list
            [recurrent_layer, feedforward_layer] objects with weights from
            the epoch with highest validation accuracy when a validation set is
            supplied, otherwise the final completed epoch
        - eprop_decays : list
            Legacy return field containing [beta_mem_rec, beta_mem] in e-prop
            mode, or [None, None] when e-prop is disabled.
        - initial_weights : dict
            Copies of the three weight matrices before training.

    Notes
    -----
    **Network Architecture:**
    - Input layer: 2 * len(selected_channels) * nb_input_copies channels
    - Hidden layer: nb_hidden recurrent LIF neurons
    - Output layer: len(letters) feedforward LIF neurons

    **Weight Initialization:**
    - Feedforward weights: N(0, fwd_weight_scale / sqrt(n_inputs))
    - Recurrent weights: N(0, rec_weight_scale / sqrt(n_neurons))
    - rec_weight_scale = fwd_weight_scale * weight_scale_factor

    **Neuron Dynamics:**
    - Exponential decay: beta = exp(-dt/tau_mem)
    - Linear decay: beta = 0.005 (fixed decay rate)
    - Synaptic dynamics: alpha = exp(-dt/tau_syn) or 0 if synapse=False

    **Training Process:**
    - Uses train() function for the main training loop
    - Tracks the best model based on validation accuracy when available
    - Returns weights from best epoch, not final epoch

    **Performance Tracking:**
    - Tracks training accuracy and the model-selection split per epoch
    - Uses validation for selection when supplied
    - Retains the final completed epoch when validation is unavailable

    See Also
    --------
    train : Main training loop implementation
    recurrent_layer : Recurrent spiking layer class
    feedforward_layer : Feedforward spiking layer class
    """

    require_precision(params, training=True)
    params['numerical_integrity_policy'] = POLICY
    _validate_eprop_decay_mode(params)

    # Num of spiking neurons used to encode each channel
    nb_input_copies = params['nb_input_copies']
    logger.debug(f"Number of input copies {nb_input_copies}")
    # Network parameters
    base_features = int(ds_train.tensors[0].shape[-1])
    if params.get("nb_inputs", base_features) != base_features:
        raise ValueError("Dataset feature dimension contradicts preprocessing configuration")
    if params.get("selected_channels") is not None and 2*len(params["selected_channels"]) != base_features:
        raise ValueError("Selected taxels contradict dataset feature dimension")
    nb_inputs = base_features * nb_input_copies
    nb_outputs = len(params["letters"])
    nb_hidden = params['nb_hidden']
    logger.debug(f"Number of hidden neurons {nb_hidden}")

    synaptic_time_constant_s = params['tau_mem']/params['tau_ratio']
    if not params["synapse"]:
        alpha = 0.0  # here we disable synapse dynamics
    else:
        alpha = float(np.exp(-params["time_step"]/synaptic_time_constant_s))

    if params["linear_decay"]:
        # Linear decay uses a per-timestep voltage decrement, so make it explicit
        # in terms of simulation timestep (dt) and membrane constants.
        beta = float(params["time_step"] / params['tau_mem'])
        beta_rec = float(params["time_step"] / params['tau_mem_rec'])
    else:
        # Exponential decay uses a per-timestep retention factor.
        beta = float(np.exp(-params["time_step"]/params['tau_mem']))
        beta_rec = float(np.exp(-params["time_step"]/params['tau_mem_rec'])
                         )

    # Expose decay factors so traditional e-prop can mirror neuron/readout dynamics.
    params['beta_mem'] = beta
    params['beta_mem_rec'] = beta_rec

    # Remove inactive keys that may still be present in resumed legacy runs.
    params.pop('tau_trace', None)
    params.pop('tau_trace_out', None)
    params.pop('beta_trace', None)
    params.pop('beta_trace_out', None)

    eprop_decays = [beta_rec, beta] if params["eprop"] else [None, None]

    if params["eprop"] and not params.get("soft_reset", False):
        mode = _normalize_eprop_mode(params.get("eprop_mode", "frenkel"))
        logger.warning(
            "E-prop mode '%s' is using multiplicative hard reset. "
            "A reset-aware eligibility recursion will be used; for bellec "
            "this differs from the paper's default subtractive-reset rule, "
            "and for frenkel it loses neuron-scaled eligibility storage.",
            mode,
        )

    lr_layer = params.get('eprop_lr_layer', (1.0, 1.0, 1.0))
    if len(lr_layer) != 3:
        raise ValueError("eprop_lr_layer must contain exactly 3 values: (in, rec, out).")
    params['eprop_lr_layer'] = tuple(float(v) for v in lr_layer)

    fwd_weight_scale = params['fwd_weight_scale']
    rec_weight_scale = fwd_weight_scale*params['weight_scale_factor']
    
    logger.debug(f"Building network architecture:")
    logger.debug(f"  Input neurons: {nb_inputs}")
    logger.debug(f"  Hidden neurons: {nb_hidden}")
    logger.debug(f"  Output neurons: {nb_outputs}")
    logger.debug(f"  Forward weight scale: {fwd_weight_scale}")
    logger.debug(f"  Recurrent weight scale: {rec_weight_scale}")
    logger.debug(f"  Alpha (synaptic decay): {alpha}")
    logger.debug(f"  Beta (membrane decay): {beta_rec}")

    # Spiking network
    # recurrent layer
    params["rng_master_seed"] = master_seed(params)
    params["rng_policy"] = RNG_VERSION
    initialization = RNGStreams(params["rng_master_seed"])
    with rng_scope(initialization=initialization.generator("initialization", params["device"])):
        rec_layer = recurrent_layer(batch_size=params["batch_size"],
                                    nb_inputs=nb_inputs,
                                    nb_neurons=nb_hidden,
                                    fwd_weight_scale=fwd_weight_scale,
                                    rec_weight_scale=rec_weight_scale,
                                    alpha=alpha,
                                    beta=beta_rec,
                                    weight_variance = params["threshold_noise_std"],
                                    eprop=params["eprop"],
                                    linear_decay=params["linear_decay"],
                                    device=params["device"],
                                    dtype=params["dtype_torch"],
                                    ref_per=params["ref_per_timesteps"],
                                    gamma=params["gamma"],
                                    spike_threshold=params["spike_threshold"],
                                    soft_reset=params["soft_reset"],
                                    allow_autapses=params.get("allow_autapses", False))
    
        # readout layer
        ff_layer = feedforward_layer(batch_size=params["batch_size"],
                                     nb_inputs=nb_hidden,
                                     nb_neurons=nb_outputs,
                                     fwd_weight_scale=fwd_weight_scale,
                                     alpha=alpha,
                                     beta=beta,
                                     weight_variance = params["threshold_noise_std"],
                                     eprop=params["eprop"],
                                     linear_decay=params["linear_decay"],
                                     device=params["device"],
                                     dtype=params["dtype_torch"],
                                     ref_per=params["ref_per_timesteps"],
                                     gamma=params["gamma"],
                                     spike_threshold=params["spike_threshold"],
                                     soft_reset=params["soft_reset"])
    params["rng_initialization_state"] = initialization.state_dict()

    layers = [rec_layer, ff_layer]

    train_rec_ff = bool(params.get("train_rec_ff", True))
    train_rec_rec = bool(params.get("train_rec_rec", True))
    train_out_ff = bool(params.get("train_out_ff", True))

    rec_layer.ff_weights.requires_grad_(train_rec_ff)
    rec_layer.rec_weights.requires_grad_(train_rec_rec)
    ff_layer.ff_weights.requires_grad_(train_out_ff)

    if resume_weights is not None:
        apply_resume_weights(layers, resume_weights, params)
        logger.info("Warm-start master weights applied; optimizer and RNG start fresh.")

    logger.info(
        "Trainable weights: rec_ff=%s, rec_rec=%s, out_ff=%s",
        train_rec_ff,
        train_rec_rec,
        train_out_ff,
    )

    # Save initial weights before training
    initial_weights = save_weights(layers)
    logger.debug(f"Initial weights saved (rec_ff: {initial_weights['rec_ff_weights'].shape}, "
                f"rec_rec: {initial_weights['rec_rec_weights'].shape}, "
                f"out: {initial_weights['out_weights'].shape})")
    
    # Log initial weight statistics in DEBUG mode
    logger.debug(f"Initial recurrent ff weight stats: mean={initial_weights['rec_ff_weights'].mean():.6f}, "
                f"std={initial_weights['rec_ff_weights'].std():.6f}")
    logger.debug(f"Initial recurrent rec weight stats: mean={initial_weights['rec_rec_weights'].mean():.6f}, "
                f"std={initial_weights['rec_rec_weights'].std():.6f}")
    logger.debug(f"Initial output weight stats: mean={initial_weights['out_weights'].mean():.6f}, "
                f"std={initial_weights['out_weights'].std():.6f}")

    # a fixed learning rate is already defined within the train function, that's why here it is omitted
    loss_hist_epochs, accs_hist_epochs, best_layers = train(
        params=params,
        dataset=ds_train,
        layers=layers,
        dataset_test=ds_test,
        dataset_validation=ds_validation,
        model_callback=model_callback,
        metric_history=metric_history,
        epoch_callback=epoch_callback,
        validation_sample_callback=validation_sample_callback,
    )

    return loss_hist_epochs, accs_hist_epochs, best_layers, eprop_decays, initial_weights


@_file_only_during_training
def train(params: dict, dataset: TensorDataset, layers: list,
          dataset_test: TensorDataset | None = None,
          dataset_validation: TensorDataset | None = None,
          model_callback: Callable[[float, float], None] | None = None,
          *, metric_history: dict | None = None, epoch_callback=None, validation_sample_callback=None) -> tuple:
    """
    Train a spiking neural network and evaluate on the model-selection split.

    Implements the main training loop for a spiking neural network using either e-prop or BPTT.
    Processes data in batches, computes gradients (via eligibility traces for e-prop or standard
    backprop for BPTT), updates weights via Adamax optimizer, and tracks
    training/model-selection performance
    over epochs. Supports optional weight quantization, spike regularization, and detailed debugging.

    Parameters
    ----------
    params : dict
        Dictionary containing experimental parameters including:

        Training Configuration:
        - 'batch_size' : int
            Number of samples per batch
        - 'epochs' : int
            Number of training epochs
        - 'learning_rate' : float
            Learning rate for Adamax optimizer

        Learning Algorithm:
        - 'eprop' : bool
            If True, uses e-prop (eligibility propagation);
            If False, uses BPTT (backpropagation through time)
        - 'delayed_output' : int or None
            For e-prop: number of final timesteps to use for gradient computation
            For BPTT: uses the final configured timesteps for classification
            If None or 0, uses all timesteps for both algorithms
        - 'gamma' : float
            Surrogate gradient scale factor (typically 15.0)

        Regularization:
        - 'reg_spikes' : float
            L1 regularization coefficient for total spike count
            Applied to hidden layer only: reg_spikes * mean(sum(spikes_hidden))
        - 'reg_neurons' : float
            L2 regularization coefficient for per-neuron spike activity
            Applied to hidden layer: reg_neurons * mean(mean(sum(spikes_hidden, dim=time), dim=batch)^2)

        Weight Quantization:
        - 'quantize_weights' : int or None
            Symmetric weight quantization bit depth (1-64) via forward-pass STE.

        Network Parameters:
        - 'letters' : list of str
            Output class labels (determines number of output neurons)
        - 'data_steps' : int
            Number of simulation timesteps
        - 'device' : str
            Device for computation ("cuda:0", "cpu", etc.)
        - 'dtype_torch' : torch.dtype
            Data type for tensors

        Debugging:
        - 'debug' : bool
            If True, automatically sets log_level to DEBUG for detailed diagnostics
        - 'random_tie_breaking' : bool
            Passed to compute_winning_neuron for prediction logic

    dataset : TensorDataset
        Training dataset containing (input_data, labels) pairs
        Input shape: [n_samples, time_steps, n_channels]
        Labels shape: [n_samples] with integer class indices

    layers : list
        List containing [recurrent_layer, feedforward_layer] layer objects
        These objects are modified in-place during training

    dataset_test : TensorDataset, optional
        Unused during optimization; test evaluation belongs to the caller.

    dataset_validation : TensorDataset, optional
        Validation dataset used to select the best epoch. If omitted, retain
        the final completed epoch.

    model_callback : callable, optional
        Called after each epoch-level selection accuracy evaluation, with
        selection (normally validation) and training accuracy. Best-model
        saving remains tied to the best selection accuracy independently.

    Returns
    -------
    tuple
        (loss_hist_epochs, accs_hist_epochs, best_acc_layers) where:

        - loss_hist_epochs : list of float
            Training loss values per epoch (length: epochs)
            Loss includes NLL loss + regularization (for BPTT only, e-prop computes gradients directly)
        - accs_hist_epochs : list of lists
            [[train_accuracies], [selection_accuracies]] per epoch
            train_accuracies: sample-weighted pre-update expected accuracy
            selection_accuracies: validation accuracies when validation data is
            supplied, otherwise NaN (no selection accuracy).
        - best_acc_layers : list
            [recurrent_layer, feedforward_layer] copied layer objects
            Contains weights from the epoch with highest validation accuracy
            when validation data is supplied, otherwise the final completed epoch

    Notes
    -----
    **Training Algorithm:**

    For BPTT:
    - Uses negative log likelihood (NLL) loss: -log P(y_true | network_output)
    - Spike counts summed over time, then log-softmax applied
    - NLLLoss averages over the batch; time is combined in the class scores
    - Adds L1 regularization on total spikes: reg_spikes * mean(sum(spikes))
    - Adds L2 regularization on per-neuron spikes: reg_neurons * mean((mean_spike_count_per_neuron)^2)
    - Standard backpropagation via loss.backward()

    For E-prop:
    - Uses eligibility traces to compute gradients online
    - Calls grads_batch() to compute weight gradients manually
    - Error signal: (predicted_output - target) at each timestep
    - Eligibility traces use the recurrent and readout membrane decay factors
    - Optionally uses only final delayed_output timesteps for gradient computation
    - Sums gradients over the batch and selected timesteps without normalization
    - No explicit loss function; gradients computed directly

    **Optimization:**
    - Adamax optimizer with betas=(0.9, 0.995)
    - Learning rate remains constant (no scheduling in this version)
    - Gradients zeroed at start of each batch
    - Weight quantization applied in forward path via STE (master params remain float)

    **Weight Quantization:**
    - Applied to all weight matrices (ff_weights, rec_weights in both layers)
    - Uses straight-through estimator: forward uses quantized weights, backward uses continuous gradients
    - Quantization maps each weight to the nearest symmetric level, including zero.

    **Performance Tracking:**
    - Online expected accuracy from optimization batches, sample-weighted
    - Optional full training-set evaluation at configured intervals and final epoch
    - Validation accuracy is computed after each epoch when available
    - Without validation, the final completed epoch is retained without evaluating test
    - Best model saved based on validation accuracy when validation is supplied
    - Progress displayed via nested tqdm bars (epochs and batches)
    - Debug mode logs batch/epoch timing, throughput, CPU time, process RSS,
      and available CUDA memory/utilization statistics
    - All messages emitted during batch/epoch processing are logfile-only

    **Prediction Logic:**
    - Uses compute_winning_neuron() for consistent winner-take-all selection
    - Sums spikes over time, selects neuron with highest count
    - Supports random tie-breaking if random_tie_breaking=True

    **Debug Logging (first batch of first epoch only, when debug=True):**
    - Logged via logger.debug() at DEBUG level
    - True labels vs predicted labels (first 10 samples)
    - Spike counts and label distributions
    - Input data statistics (shape, spike counts, spike rate)
    - Hidden layer statistics (spike distributions, min/max counts)
    - Output layer statistics (weight distributions, input currents)
    - Online expected accuracy before weight update

    **Memory Management:**
    - Large intermediate tensors commented out for deletion (currently disabled)
    - Uses DataLoader with pin_memory=True and num_workers=4 for efficiency
    - GPU memory usage scales with batch_size and data_steps

    See Also
    --------
    grads_batch : E-prop gradient computation function
    compute_winning_neuron : Prediction function with tie-breaking
    compute_classification_accuracy : Accuracy computation on full dataset
    copy_layers : Function to save best model weights
    run_snn : Forward pass through the network
    """
    if dataset_test is None:
        raise ValueError("dataset_test must be provided.")

    # Training messages must never redraw or interrupt the nested tqdm bars.
    train_logger = logging.LoggerAdapter(logger, {'file_only': True})
    debug_performance = params.get('debug', False)
    performance = _PerformanceTracker(params['device']) if debug_performance else None
    if performance is not None and performance.cuda_enabled:
        torch.cuda.reset_peak_memory_stats(performance.device)

    all_weights = [
        ("rec_ff_weights", layers[0].ff_weights),
        ("rec_rec_weights", layers[0].rec_weights),
        ("out_weights", layers[1].ff_weights),
    ]
    params.setdefault('dtype_torch', all_weights[0][1].dtype)
    check_masters(layers, params, training=True)
    params['numerical_integrity_policy'] = POLICY
    if len(dataset) == 0:
        raise ValueError('Empty training dataset')
    if int(params['epochs']) <= 0:
        raise ValueError('Training requires at least one epoch')
    weights = [weight for _, weight in all_weights if weight.requires_grad]
    if len(weights) == 0:
        frozen = ", ".join(name for name, _ in all_weights)
        raise ValueError(
            f"No trainable weights found (all frozen): {frozen}. "
            "Enable requires_grad on at least one weight matrix."
        )
    # The log softmax function across output units
    log_softmax_fn = nn.LogSoftmax(dim=1)
    loss_fn = nn.NLLLoss()  # The negative log likelihood loss function

    params["delayed_output"] = resolve_supervision(params, int(params["data_steps"]))
    params["eligibility_variant"] = (
        eprop_eligibility_variant(params) if params["eprop"] else "not_applicable")
    params["effective_supervision_steps"] = int(params["delayed_output"] or params["data_steps"])
    train_logger.info("Eligibility variant: %s; supervised steps: %d/%d",
                      params["eligibility_variant"], params["effective_supervision_steps"], params["data_steps"])
    # Stale gradients on frozen masters are not optimizer state and must not persist.
    if params["eprop"]:
        for _, weight in all_weights:
            if not weight.requires_grad:
                weight.grad = None
    params["rng_master_seed"] = master_seed(params)
    params["rng_policy"] = RNG_VERSION
    training_rng = RNGStreams(params["rng_master_seed"])
    shuffle_generator = training_rng.generator("shuffle")
    noise_generator = training_rng.generator("training_noise")
    sampler = RandomSampler(dataset, generator=shuffle_generator)
    generator = DataLoader(dataset=dataset, batch_size=params["batch_size"], pin_memory=True,
                           sampler=sampler, num_workers=4, generator=training_rng.generator("train_loader"))

    # The optimization loop
    train_eval_interval = params.get("train_eval_interval", 1)
    if not isinstance(train_eval_interval, int) or train_eval_interval < 0:
        raise ValueError("train_eval_interval must be a nonnegative integer.")
    if params.get("early_stop_epochs", 0) > 0 and train_eval_interval != 1:
        raise ValueError("Legacy early stopping requires train_eval_interval=1.")
    if epoch_callback is not None and metric_history is None:
        metric_history = {}
    if params.get("evaluation_metric") == "expected_accuracy":
        if dataset_validation is None:
            raise ValueError("Expected-accuracy training requires a validation split.")
        if params.get("early_stop_epochs", 0) > 0:
            raise ValueError("Disable legacy early stopping for expected-accuracy training until its policy is reviewed.")
    loss_hist_epochs = []
    accs_hist_epochs = [[], []]
    best_selection_acc_per_epoch = float("-inf")
    best_acc_layers = []

    sample_enabled = validate_sample_configuration(params)
    if sample_enabled != (validation_sample_callback is not None):
        raise ValueError('Validation sample capture requires matching flag and callback.')
    if sample_enabled:
        if metric_history is None or dataset_validation is None or not callable(validation_sample_callback):
            raise ValueError('Validation samples require metric history, validation membership and a writer.')
        validation_identity(dataset_validation, params)
    gradient_interval = validate_gradient_interval(params)
    if gradient_interval and metric_history is None:
        raise ValueError("Gradient telemetry requires BPTT and metric history.")

    telemetry = None
    if params.get('weight_telemetry', False):
        if metric_history is None:
            raise ValueError('Weight telemetry requires a metric_history or epoch callback.')
        telemetry = WeightTelemetry(layers, params.get('quantize_weights'))

    pbar_training = tqdm(
        range(params['epochs']), position=1, total=params['epochs'], leave=False)
    optimizer = torch.optim.Adamax(
        weights, lr=params["learning_rate"], betas=(0.9, 0.995))
    count_epoch = 0
    for _ in pbar_training:
        epoch_started = time.perf_counter()
        epoch_cpu_started = time.process_time()
        epoch_samples = 0
        gradient_record = empty_gradient_record() if gradient_interval else None
        measure_gradient = sample_epoch(count_epoch + 1, params['epochs'], gradient_interval) if gradient_interval else False
        # learning rate decreases over epochs
        # if e > nb_epochs/2:
        #     lr = lr * 0.9
        loss_hist_batches = []
        batch_sizes = []
        loss_components = []
        online_metrics = ClassificationMetrics(eprop=params['eprop']) if metric_history is not None else None
        # Sample-weighted online expected accuracy, without extra inference.
        online_correctness_sum = 0.0
        batch_seconds = []
        previous_batch_end = time.perf_counter()
        optimization_started = previous_batch_end
        pbar_batches = tqdm(generator, position=2,
                            total=len(generator), leave=False)
        for batch_index, (x_local, y_local) in enumerate(pbar_batches, start=1):
            if performance is not None:
                performance.reset()
            x_local, y_local = x_local.to(
                params['device']), y_local.to(params['device'])

            check_batch(x_local, y_local, params, layers, training=True)
            optimizer.zero_grad()

            debug_first = params.get("debug", False) and count_epoch == 0 and batch_index == 1
            forward_diagnostics = {} if debug_first else None
            forward_kwargs = {"forward_diagnostics": forward_diagnostics} if debug_first else {}
            # A fresh destination belongs to this forward/manual-gradient pair.
            eprop_weight_sink = [] if params["eprop"] else None
            eprop_input_sink = [] if params["eprop"] else None
            if eprop_weight_sink is not None:
                forward_kwargs["_eprop_weight_sink"] = eprop_weight_sink
                forward_kwargs["_eprop_input_sink"] = eprop_input_sink
            with rng_scope(noise=noise_generator, noise_enabled=True), torch.set_grad_enabled(not params['eprop']):
                readout_activity, recs = run_snn(
                    inputs=x_local, layers=layers, params=params, **forward_kwargs)

            # The forward no-grad context has exited; finite_tensors owns
            # detachment and no-grad for this independent validation boundary.
            with _bounded_activity_scope(enabled=(
                    params["eprop"] and not params.get("debug", False)
                    and not params.get("return_extended_recs", False))):
                check_activity(readout_activity, recs, x_local, params, layers)

            # average_spike_output[count_epoch] = torch.mean(
            #     torch.sum(readout_activity, 1))
            # average_spike_recurrent[count_epoch] = torch.mean(
            #     torch.sum(recs[1], 1))

            release_training_locals = (params["eprop"] and not params.get("debug", False)
                                       and not params.get("return_extended_recs", False))
            hidden_spike_history = recs[1]

            # Compute gradients based on selected learning algorithm
            if params["eprop"]:
                with torch.no_grad():
                    eprop_mode = _normalize_eprop_mode(
                        params.get("eprop_mode", "frenkel")
                    )
                    one_hot_targets = torch.nn.functional.one_hot(
                        y_local, num_classes=len(params['letters']))
                    # E-prop: manual gradient computation via eligibility traces
                    hidden_pre_reset_membrane_history, hidden_spike_history, _readout_membrane_history = recs[:3]
                    if release_training_locals:
                        del recs, _readout_membrane_history
                    # For classification, use time-resolved class probabilities
                    # already computed and checked by the same forward pass.
                    readout_probabilities = readout_activity
    
                    # The loss depends only on scores, never on a sampled winner.
                    class_scores = temporal_sum(classification_window(readout_probabilities, params.get("delayed_output")))
    
                    # Consume the exact tensors used by this forward. Missing
                    # or repeated handoffs fail closed instead of requantizing.
                    if eprop_weight_sink is None or len(eprop_weight_sink) != 1:
                        raise RuntimeError("Expected one same-forward mathematical weight handoff")
                    input_math_weights, recurrent_math_weights, readout_math_weights = eprop_weight_sink.pop()
                    bits = normalize_quantization_bits(params.get("quantize_weights"))
                    grad_targets = (
                        layers[0].ff_weights,
                        layers[0].rec_weights,
                        layers[1].ff_weights,
                    ) if bits is not None else None
    
                    if eprop_input_sink is None or len(eprop_input_sink) != 1:
                        raise RuntimeError("Expected one same-forward expanded input handoff")
                    same_forward_expanded_inputs = eprop_input_sink.pop()
                    hidden_refractory_mask = getattr(
                        layers[0], "refractory_rec", None)
                    if hidden_refractory_mask is not None:
                        hidden_refractory_mask = hidden_refractory_mask.permute(1, 0, 2)
    
                    grads_batch(expanded_input_history=same_forward_expanded_inputs.permute(1, 0, 2),
                                readout_probability_history=readout_probabilities.permute(1, 0, 2),
                                one_hot_targets=one_hot_targets,
                                nominal_threshold=params["spike_threshold"],
                                hidden_pre_reset_membrane_history=hidden_pre_reset_membrane_history.permute(1, 0, 2),
                                hidden_spike_history=hidden_spike_history.permute(1, 0, 2),
                                input_math_weights=input_math_weights,
                                recurrent_math_weights=recurrent_math_weights,
                                readout_math_weights=readout_math_weights,
                                params=params,
                                grad_targets=grad_targets,
                                refractory_mask=hidden_refractory_mask,
                                clamp_gate=(None if layers[0].clamp_rec is None else layers[0].clamp_rec.permute(1, 0, 2)),
                                realized_threshold=layers[0].threshold_rec)
                    # No mathematical proxy survives into the optimizer step
                    # or the next forward through this training handoff.
                    del input_math_weights, recurrent_math_weights, readout_math_weights, same_forward_expanded_inputs
                    if release_training_locals:
                        del hidden_pre_reset_membrane_history, readout_activity, readout_probabilities
                        del x_local
    
                    # Compute loss for tracking purposes (not used for gradients in e-prop)
                    class_log_probabilities = log_softmax_fn(class_scores)
                    classification_loss = loss_fn(class_log_probabilities, y_local)
                    training_loss = classification_loss
                    if online_metrics is not None:
                        spike_regularization_loss = neuron_regularization_loss = training_loss.new_zeros(())
                        spike_count_l1 = mean_neuron_spike_count_l2 = training_loss.new_full((), float('nan'))
            else:
                class_scores = temporal_sum(classification_window(
                    readout_activity, params.get("delayed_output")))
                class_log_probabilities = log_softmax_fn(class_scores)

                # Regularize hidden spike counts over the full sequence.
                spike_count_l1, mean_neuron_spike_count_l2 = hidden_spike_regularizers(
                    hidden_spike_history)
                classification_loss = loss_fn(class_log_probabilities, y_local)
                spike_regularization_loss = params['reg_spikes'] * spike_count_l1
                neuron_regularization_loss = params['reg_neurons'] * mean_neuron_spike_count_l2
                regularization_loss = spike_regularization_loss + neuron_regularization_loss
                train_logger.debug("L1: %s; L2: %s", spike_regularization_loss,
                                   neuron_regularization_loss)
                training_loss = classification_loss + regularization_loss
                sampled = measure_gradient and batch_index == 1
                if sampled:
                    started = time.perf_counter()
                    master_weights = tuple(w for _, w in all_weights)
                    parts = component_gradients(
                        (classification_loss, spike_regularization_loss, neuron_regularization_loss),
                        master_weights, (1, params['reg_spikes'], params['reg_neurons']))
                    extra_seconds = time.perf_counter() - started
                # BPTT: standard backpropagation (unchanged optimizer gradient)
                training_loss.backward()
                if sampled:
                    started = time.perf_counter()
                    gradient_record.update(summarize_gradients(master_weights, parts))
                    gradient_record.update(gradient_sampled=True, gradient_batch_index=batch_index,
                                           gradient_batch_size=len(y_local),
                                           gradient_measurement_seconds=extra_seconds + time.perf_counter() - started)
                    del parts, master_weights

            if online_metrics is not None:
                batch_correctness = online_metrics.update(class_scores, y_local, hidden_spike_history)
                loss_components.append(torch.stack([
                    classification_loss.detach(),
                    spike_regularization_loss.detach(),
                    neuron_regularization_loss.detach(),
                    spike_count_l1.detach(),
                    mean_neuron_spike_count_l2.detach(),
                ]).to(torch.float64))
            else:
                batch_correctness = expected_correctness(class_scores.detach(), y_local)

            # D30: use the actual forward tensor, never recompute from updated masters.
            if debug_first:
                debug_out_weights = forward_diagnostics["readout_weights"]
                debug_h2 = forward_diagnostics["readout_projection"]
            check_update_inputs(training_loss, class_scores, all_weights, optimizer)
            optimizer.step()
            check_masters(layers, params, training=True)
            check_optimizer(optimizer, after_step=True)

            # --- Granular DEBUG logging for gradients and optimizer ---
            if params.get('debug', False):
                for name, param in zip(["rec_ff_weights", "rec_rec_weights", "out_weights"], weights):
                    if param.grad is not None:
                        grad_norm = param.grad.norm().item()
                        grad_nan = torch.isnan(param.grad).any().item()
                        grad_inf = torch.isinf(param.grad).any().item()
                        train_logger.debug(f"Gradient stats for {name}: norm={grad_norm:.6e}, has_nan={grad_nan}, has_inf={grad_inf}")
                        if grad_nan or grad_inf:
                            train_logger.warning(f"Gradient anomaly detected in {name}: nan={grad_nan}, inf={grad_inf}")
                    else:
                        train_logger.debug(f"No gradient for {name} (param.grad is None)")
                # Optimizer state (Adamax: learning rate, step)
                for i, group in enumerate(optimizer.param_groups):
                    train_logger.debug(f"Optimizer group {i}: lr={group['lr']}, betas={group['betas']}, eps={group['eps']}")
                for i, state in enumerate(optimizer.state.values()):
                    if 'step' in state:
                        train_logger.debug(f"Optimizer state {i}: step={state['step']}")
                # Loss value anomaly check
                if isinstance(training_loss, torch.Tensor):
                    loss_nan = torch.isnan(training_loss).item()
                    loss_inf = torch.isinf(training_loss).item()
                    train_logger.debug(f"Loss value: {training_loss.item():.6e}, has_nan={loss_nan}, has_inf={loss_inf}")
                    if loss_nan or loss_inf:
                        train_logger.warning(f"Loss anomaly detected: nan={loss_nan}, inf={loss_inf}")
                # Weight quantization check
                if train_logger.isEnabledFor(logging.DEBUG) and normalize_quantization_bits(params.get('quantize_weights')) is not None:
                    for name, param in zip(["rec_ff_weights", "rec_rec_weights", "out_weights"], weights):
                        unique_vals = torch.unique(quantize_weight(param.detach(), params['quantize_weights']))
                        train_logger.debug(f"Quantized weights for {name}: unique values = {unique_vals.cpu().numpy()}")

            batch_loss, batch_expected_correct = torch.stack([
                training_loss.detach().to(torch.float64), batch_correctness.sum()
            ]).cpu().tolist()
            loss_hist_batches.append(batch_loss)
            batch_sizes.append(len(y_local))
            online_correctness_sum += batch_expected_correct

            # Debug logging: Log first batch of first epoch to check predictions
            if debug_first:
                # Argmax is displayed only as a deterministic debug example.
                neuron_idc = class_scores.detach().argmax(dim=1)
                acc_before_update = batch_expected_correct / len(y_local)
                train_logger.debug(f"\nDebug - First batch:")
                train_logger.debug(
                    f"  True labels (y_local): {y_local[:min(10, len(y_local))].cpu().numpy()}")
                train_logger.debug(
                    f"  Predictions (neuron_idc): {neuron_idc[:min(10, len(y_local))].cpu().numpy()}")
                train_logger.debug(
                    f"  Readout scores (summed over time): {class_scores[:min(10, len(y_local))].detach().cpu().numpy()}")
                train_logger.debug(
                    f"  Label distribution: {torch.bincount(y_local, minlength=class_scores.shape[1]).cpu().tolist()}")
                train_logger.debug(
                    f"  Argmax distribution: {torch.bincount(neuron_idc, minlength=class_scores.shape[1]).cpu().tolist()}")
                train_logger.debug(f"  Online expected batch accuracy: {acc_before_update:.4f}")

                # Check input data
                train_logger.debug(f"\n  Input data statistics:")
                train_logger.debug(f"    Shape: {x_local.shape}")
                train_logger.debug(
                    f"    Total input spikes (first 10 samples): {torch.sum(x_local[:min(10, len(y_local))], dim=(0,1)).cpu().numpy()}")
                train_logger.debug(
                    f"    Input spike rate (mean): {x_local.mean().item():.6f}")

                # Check hidden layer
                train_logger.debug(f"\n  Hidden layer statistics:")
                # sum over time: [batch, neurons]
                hidden_spike_counts = temporal_sum(hidden_spike_history.detach())
                train_logger.debug(
                    f"    Spike count distribution (mean across batch): {hidden_spike_counts.mean(dim=0).cpu().detach().numpy()}")
                train_logger.debug(
                    f"    Spike count (min, max): ({hidden_spike_counts.min().item()}, {hidden_spike_counts.max().item()})")
                train_logger.debug(
                    f"    First 10 samples total spikes: {torch.sum(hidden_spike_history[:min(10, len(y_local))], dim=(0,1)).cpu().detach().numpy()}")

                # Check output layer
                train_logger.debug(f"\n  Output layer statistics:")
                train_logger.debug(f"    Weights shape: {layers[1].ff_weights.shape}")
                train_logger.debug(
                    f"    Pre-update quantized weights mean per neuron: {debug_out_weights.mean(dim=1).cpu().numpy()}")
                train_logger.debug(
                    f"    Pre-update quantized weights std per neuron: {debug_out_weights.std(dim=1).cpu().numpy()}")
                h2_sample = debug_h2[:min(10, len(y_local))]
                train_logger.debug(
                    f"    Input current (h2) mean per output neuron: {h2_sample.mean(dim=(0,1)).detach().cpu().numpy()}")
                train_logger.debug(
                    f"    Pre-update quantized positive weights per output: {(debug_out_weights > 0).sum(dim=1).cpu().tolist()}")
                train_logger.debug("")

            # Online scores were generated before each update. Weight by sample
            # count, including the possibly smaller last batch.
            epoch_samples += len(y_local)
            current_acc = batch_expected_correct / len(y_local) * 100
            running_avg_acc = online_correctness_sum / epoch_samples * 100
            batch_status = (
                f"Online expected batch acc: {current_acc:.1f}%, "
                f"Running sample avg: {running_avg_acc:.1f}%"
            )
            pbar_batches.set_description(batch_status)
            if performance is not None:
                train_logger.debug(
                    "Performance epoch %d/%d, batch %d/%d - %s",
                    count_epoch + 1,
                    params['epochs'],
                    batch_index,
                    len(generator),
                    performance.summary(len(y_local)),
                )
            train_logger.info(
                "Epoch %d/%d, batch %d/%d - %s, Loss: %.6f",
                count_epoch + 1,
                params['epochs'],
                batch_index,
                len(generator),
                batch_status,
                batch_loss,
            )
            batch_end = time.perf_counter()
            batch_seconds.append(batch_end - previous_batch_end)
            previous_batch_end = batch_end

            # Ordinary manual training has consumed the remaining local histories.
            # Layer-owned recordings, masters and the eager diagnostic paths stay intact.
            if release_training_locals:
                del hidden_spike_history, hidden_refractory_mask
        optimization_seconds = time.perf_counter() - optimization_started
        if epoch_samples == 0 or epoch_samples != len(dataset):
            raise RuntimeError('Incomplete training epoch')
        mean_loss_per_epoch = float(np.average(loss_hist_batches, weights=batch_sizes))
        if not np.isfinite(mean_loss_per_epoch):
            raise FloatingPointError('Non-finite epoch loss')
        loss_hist_epochs.append(mean_loss_per_epoch)
        online_accuracy = require_accuracy(online_correctness_sum / epoch_samples, 'online training')
        online_summary = {}
        if online_metrics is not None:
            component_tensor = torch.stack(loss_components)
            sample_weights = component_tensor.new_tensor(batch_sizes)[:, None]
            components = ((component_tensor * sample_weights).sum(0) / epoch_samples).cpu().tolist()
            append_history(metric_history, {
                "loss_train_legacy_mean_of_batch_means": float(np.mean(loss_hist_batches)),
                "loss_train_classification_legacy_batch_mean": component_tensor[:, 0].mean().item(),
                "loss_train_reg_spikes_legacy_batch_mean": component_tensor[:, 1].mean().item(),
                "loss_train_reg_neurons_legacy_batch_mean": component_tensor[:, 2].mean().item(),
            })
            append_history(metric_history, dict(zip([
                'loss_train_classification', 'loss_train_reg_spikes',
                'loss_train_reg_neurons', 'reg_train_spikes_raw', 'reg_train_neurons_raw',
            ], components)))
            online_summary = online_metrics.summarize()
            append_history(metric_history, online_summary, 'train_online_')
        if telemetry is not None:
            append_history(metric_history, telemetry.measure(layers))
        if gradient_record is not None:
            append_history(metric_history, gradient_record)

        # acc_train always represents online sample-weighted expected accuracy.
        # Full-set evaluation is separate and can be skipped entirely.
        count_epoch += 1
        evaluate_train = train_eval_interval > 0 and (
            count_epoch % train_eval_interval == 0 or count_epoch == params["epochs"])
        train_epoch_accuracy = float("nan")
        train_epoch_metrics = {} if metric_history is not None else None
        train_eval_seconds = 0.0
        if evaluate_train:
            started = time.perf_counter()
            train_epoch_accuracy, _, _ = compute_classification_accuracy(
                dataset=dataset, layers=layers, params=evaluation_params(params, "train_epoch"),
                diagnostics=train_epoch_metrics, return_predictions=False)
            require_accuracy(train_epoch_accuracy, 'fixed-weight training evaluation')
            train_eval_seconds = time.perf_counter() - started
        if metric_history is not None:
            # Explicit NaNs preserve epoch alignment, never substitute online
            # measurements for a missing fixed-weight evaluation.
            if not evaluate_train:
                train_epoch_metrics = {
                    key: [float("nan")] * len(value) if isinstance(value, list) else float("nan")
                    for key, value in online_summary.items()
                }
                if params.get("evaluation_metric", "legacy_accuracy") == "legacy_accuracy":
                    train_epoch_metrics["accuracy_discrete"] = float("nan")
            append_history(metric_history, train_epoch_metrics, "train_epoch_")
            append_history(metric_history, {
                "train_epoch_evaluated": evaluate_train,
                "train_epoch_accuracy": train_epoch_accuracy,
            })
        accs_hist_epochs[0].append(online_accuracy)
        validation_started = time.perf_counter()

        if dataset_validation is not None:
            validation_metrics = {} if metric_history is not None else None
            sample_kwargs = ({"sample_callback": lambda sample: validation_sample_callback(count_epoch, sample)}
                             if sample_enabled else {})
            if validation_metrics is not None or params.get("evaluation_metric") == "expected_accuracy":
                selection_acc_per_epoch, _, _ = compute_classification_accuracy(
                    dataset=dataset_validation, layers=layers, params=evaluation_params(params, "selection"),
                    diagnostics=validation_metrics, return_predictions=False, **sample_kwargs)
            else:
                selection_acc_per_epoch, _, _ = compute_classification_accuracy(
                    dataset=dataset_validation, layers=layers, params=evaluation_params(params, "selection"))
            require_accuracy(selection_acc_per_epoch, 'validation selection')
            if validation_metrics is not None:
                append_history(metric_history, {
                    'loss_validation_classification': validation_metrics.pop('loss_classification')
                })
                append_history(metric_history, validation_metrics, 'validation_')
        else:
            # No validation split: retain the final completed epoch, never
            # evaluate test data during training or checkpoint selection.
            selection_acc_per_epoch = float("nan")

        validation_seconds = time.perf_counter() - validation_started if dataset_validation is not None else 0.0
        if dataset_validation is None or selection_acc_per_epoch >= best_selection_acc_per_epoch:
            if dataset_validation is not None:
                best_selection_acc_per_epoch = float(selection_acc_per_epoch)
            best_acc_layers = copy_layers(layers)

        if dataset_validation is not None:
            epoch_status = (
                "Online train {:.2f}%, Validation {:.2f}%".format(
                    accs_hist_epochs[0][-1] * 100,
                    selection_acc_per_epoch * 100,
                )
            )
        else:
            epoch_status = "Online train {:.2f}%, final-epoch selection".format(
                accs_hist_epochs[0][-1] * 100)
        accs_hist_epochs[1].append(selection_acc_per_epoch)

        if metric_history is not None:
            append_history(metric_history, {
                "timing_epoch_seconds": time.perf_counter() - epoch_started,
                "timing_optimization_seconds": optimization_seconds,
                "timing_batch_mean_seconds": float(np.mean(batch_seconds)),
                "timing_batch_median_seconds": float(np.median(batch_seconds)),
                "timing_batch_count": len(batch_seconds),
                "timing_train_evaluation_seconds": train_eval_seconds,
                "timing_validation_seconds": validation_seconds,
            })
        if epoch_callback is not None:
            epoch_callback(epoch_record(count_epoch, metric_history, mean_loss_per_epoch,
                                        online_accuracy, selection_acc_per_epoch))

        if model_callback is not None and dataset_validation is not None:
            model_callback(
                float(selection_acc_per_epoch),
                float(accs_hist_epochs[0][-1]),
            )

        pbar_training.set_description(epoch_status)
        train_logger.info(
            "Epoch %d/%d complete - %s, Mean loss: %.6f",
            count_epoch,
            params['epochs'],
            epoch_status,
            mean_loss_per_epoch,
        )
        if performance is not None:
            train_logger.debug(
                "Performance epoch %d/%d - %s",
                count_epoch,
                params['epochs'],
                performance.summary_since(
                    epoch_started,
                    epoch_cpu_started,
                    epoch_samples,
                ),
            )

        # Early stopping: check if training is not improving in initial epochs
        if params.get('early_stop_epochs', 0) > 0 and count_epoch <= params['early_stop_epochs']:
            current_train_acc = train_epoch_accuracy
            
            # Calculate adaptive threshold based on number of classes
            num_classes = len(params['letters'])
            chance_level = 1.0 / num_classes
            percentage_above_chance = params.get('early_stop_threshold', 20.0)  # default 20% above chance
            adaptive_threshold = chance_level + (percentage_above_chance / 100.0)
            
            # Check if we're still below threshold at the end of the early stopping window
            if count_epoch == params['early_stop_epochs'] and current_train_acc < adaptive_threshold:
                train_logger.warning(f"Early stopping triggered at epoch {count_epoch}:")
                train_logger.warning(f"  Number of classes: {num_classes}")
                train_logger.warning(f"  Chance level: {chance_level*100:.2f}%")
                train_logger.warning(f"  Required threshold: {adaptive_threshold*100:.2f}% ({percentage_above_chance:.1f} percentage points above chance)")
                train_logger.warning(f"  Training accuracy: {current_train_acc*100:.2f}%")
                train_logger.warning(f"  Model appears to have poor weight initialization. Stopping training.")
                # If no best model was saved yet, save current state
                if len(best_acc_layers) == 0:
                    best_acc_layers = copy_layers(layers)
                break

    params["rng_training_state"] = training_rng.state_dict()
    return loss_hist_epochs, accs_hist_epochs, best_acc_layers


def eprop_eligibility_variant(params):
    mode = _normalize_eprop_mode(params.get("eprop_mode", "frenkel"))
    factorized = bool(params.get("soft_reset", False)) and params.get("lower_bound") is None
    if params.get("allow_autapses", False):
        return mode + "_extended_autaptic_local_jacobian"
    return mode + ("_factorized_presynaptic" if factorized else "_extended_reset_clamp")


class _EpropBatchState:
    """Private, batch-local carried eligibility state; no layer ownership."""

    def __init__(self, state_derivative_traces, filtered_eligibility_traces, filtered_hidden_spikes, previous_hidden_spikes,
                 psi_prev, autaptic_math_weights, one_hot_targets_cast):
        self.state_derivative_traces = state_derivative_traces
        self.filtered_eligibility_traces = filtered_eligibility_traces
        self.filtered_hidden_spikes = filtered_hidden_spikes
        self.previous_hidden_spikes = previous_hidden_spikes
        self.psi_prev = psi_prev
        self.autaptic_math_weights = autaptic_math_weights
        self.one_hot_targets_cast = one_hot_targets_cast
        self.reuse_clamp_result = False


def _init_eprop_state(expanded_input_history, recurrent_math_weights, one_hot_targets,
                      B, I, H, dtype, mode, trainable_families, allow_autapses,
                      use_factorized_traces):
    """Allocate exactly the carried tensors required by the existing recurrence."""
    autaptic_math_weights = psi_prev = None
    # Include the diagonal quantized forward weight in the local state Jacobian.
    # Off-diagonal recurrent spike paths remain outside the local e-prop trace.
    if allow_autapses and (trainable_families[0] or trainable_families[1]):
        if recurrent_math_weights.shape != (H, H):
            raise ValueError("Invalid recurrent mathematical weights")
        autaptic_math_weights = recurrent_math_weights.diagonal()
        psi_prev = expanded_input_history.new_zeros((B,H))
    state_derivative_traces = [None,None]
    filtered_eligibility_traces = [None,None]
    for family_index, presynaptic_width in enumerate((I,H)):
        if trainable_families[family_index]:
            state_derivative_traces[family_index] = expanded_input_history.new_zeros((B,presynaptic_width) if use_factorized_traces else (B,H,presynaptic_width))
            if mode == "bellec":
                filtered_eligibility_traces[family_index] = expanded_input_history.new_zeros((B,H,presynaptic_width))
    filtered_hidden_spikes = expanded_input_history.new_zeros((B,H)) if trainable_families[2] else None
    previous_hidden_spikes = expanded_input_history.new_zeros((B,H))
    one_hot_targets_cast = one_hot_targets.to(dtype)
    return _EpropBatchState(state_derivative_traces, filtered_eligibility_traces, filtered_hidden_spikes, previous_hidden_spikes,
                            psi_prev, autaptic_math_weights, one_hot_targets_cast)


def _can_reuse_eprop_clamp_result(expanded_input_history, readout_probability_history,
                                  one_hot_targets, hidden_pre_reset_membrane_history,
                                  hidden_spike_history, input_math_weights,
                                  recurrent_math_weights, readout_math_weights,
                                  gradient_targets, refractory_mask, clamp_gate,
                                  realized_threshold, params):
    """Qualify ordinary CUDA manual eligibility once, without changing validation."""
    if clamp_gate is None or type(params) is not dict or type(gradient_targets) is not tuple:
        return False
    if torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        return False
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        return False
    # Foreign dispatch modes can override even ordinary Tensor arithmetic.
    # If the installed torch does not expose these checks, keep the old route.
    function_mode = getattr(torch.overrides, "_is_torch_function_mode_enabled", None)
    dispatch_mode = getattr(getattr(torch.utils, "_python_dispatch", None),
                            "is_in_torch_dispatch_mode", None)
    if function_mode is None or dispatch_mode is None or function_mode() or dispatch_mode():
        return False
    ordinary = (torch.Tensor, torch.nn.Parameter)
    x = expanded_input_history
    if type(x) not in ordinary or x.ndim != 3 or min(x.shape) <= 0:
        return False
    if x.device.type != "cuda" or x.dtype not in (torch.float32, torch.float64):
        return False
    T, B, I = x.shape
    z, p = hidden_spike_history, readout_probability_history
    if type(z) not in ordinary or type(p) not in ordinary or z.ndim != 3 or p.ndim != 3:
        return False
    H, C = z.shape[-1], p.shape[-1]
    if min(H, C) <= 0 or len(gradient_targets) != 3:
        return False

    def matches(v, shape, dtype=None):
        return (type(v) in ordinary and tuple(v.shape) == shape
                and v.device == x.device and v.layout == torch.strided
                and (dtype is None or v.dtype == dtype)
                and not v.is_conj() and not v.is_neg() and not torch.is_inference(v))

    histories = ((x, (T, B, I)), (z, (T, B, H)), (p, (T, B, C)),
                 (hidden_pre_reset_membrane_history, (T, B, H)))
    matrices = ((input_math_weights, (H, I)), (recurrent_math_weights, (H, H)),
                (readout_math_weights, (C, H)))
    if not all(matches(v, shape, x.dtype) for v, shape in (*histories, *matrices)):
        return False
    if not matches(one_hot_targets, (B, C)):
        return False
    if not matches(clamp_gate, (T, B, H), torch.bool):
        return False
    if refractory_mask is not None and not matches(refractory_mask, (T, B, H), torch.bool):
        return False
    if realized_threshold is not None and not matches(realized_threshold, (T,), x.dtype):
        return False
    for v, (_, shape) in zip(gradient_targets, matrices):
        if not matches(v, shape, x.dtype) or not v.is_leaf:
            return False
        if v.grad is not None and not matches(v.grad, shape, x.dtype):
            return False
    return True


def _step_eprop(state, t, expanded_input_history, readout_probability_history,
                hidden_pre_reset_membrane_history, hidden_spike_history,
                readout_math_weights, params, gradient_targets, refractory_mask,
                clamp_gate, realized_threshold, mode, soft_reset, beta, kappa,
                nominal_threshold_float, supervision_start, trainable_families,
                input_grad_multiplier, recurrent_grad_multiplier,
                readout_grad_multiplier, dtype, allow_autapses, use_factorized_traces):
    """Advance one chronological step, accumulating directly into target grads."""
    state_derivative_traces = state.state_derivative_traces
    filtered_eligibility_traces = state.filtered_eligibility_traces
    filtered_hidden_spikes = state.filtered_hidden_spikes
    previous_hidden_spikes = state.previous_hidden_spikes
    psi_prev = state.psi_prev
    autaptic_math_weights = state.autaptic_math_weights
    one_hot_targets_cast = state.one_hot_targets_cast
    current_hidden_spikes = hidden_spike_history[t]
    if trainable_families[2]:
        filtered_hidden_spikes = kappa * filtered_hidden_spikes + current_hidden_spikes
    if trainable_families[0] or trainable_families[1]:
        realized_threshold_t = None if realized_threshold is None else realized_threshold[t]
        refractory_mask_t = None if refractory_mask is None else refractory_mask[t]
        psi = _eprop_spike_derivative(hidden_pre_reset_membrane_history[t],nominal_threshold_float,params,mode,refractory_mask_t,realized_threshold_t)
        # P5c: the receiver-specific coefficient is shared by the input
        # and recurrent eligibility families at this timestep.
        if not use_factorized_traces:
            if allow_autapses:
                # Reset spikes are detached, autaptic spikes are local.
                jacobian = beta + autaptic_math_weights * psi_prev if soft_reset else (
                    beta * (1.-previous_hidden_spikes) + autaptic_math_weights * psi_prev)
                local_jacobian_factor = jacobian.unsqueeze(-1)
            elif soft_reset:
                local_jacobian_factor = beta
            else:
                local_jacobian_factor = beta * (1.-previous_hidden_spikes).unsqueeze(-1)
        for family_index, presynaptic_activity in enumerate((expanded_input_history[t],previous_hidden_spikes)):
            if not trainable_families[family_index]:
                continue
            if use_factorized_traces:
                state_derivative_traces[family_index] = beta * state_derivative_traces[family_index] + presynaptic_activity
            else:
                state_derivative_traces[family_index] = local_jacobian_factor * state_derivative_traces[family_index] + presynaptic_activity.unsqueeze(1)
                if clamp_gate is not None:
                    if state.reuse_clamp_result:
                        # Only the fresh multiply/add result is private and writable.
                        state_derivative_traces[family_index].mul_(clamp_gate[t].unsqueeze(-1))
                    else:
                        state_derivative_traces[family_index] = state_derivative_traces[family_index] * clamp_gate[t].unsqueeze(-1)
            if mode == "bellec":
                local_state_derivative = state_derivative_traces[family_index].unsqueeze(1) if use_factorized_traces else state_derivative_traces[family_index]
                filtered_eligibility_traces[family_index] = kappa * filtered_eligibility_traces[family_index] + psi.unsqueeze(-1) * local_state_derivative
    if t >= supervision_start:
        class_error = readout_probability_history[t].to(dtype) - one_hot_targets_cast
        if trainable_families[0] or trainable_families[1]:
            hidden_learning_signal = torch.einsum("bo,or->br",class_error,readout_math_weights)
            if mode == "frenkel":
                surrogate_weighted_learning_signal = psi * hidden_learning_signal
                if trainable_families[0]:
                    gradient_targets[0].grad += input_grad_multiplier * torch.einsum(
                        "br,bi->ri" if use_factorized_traces else "br,bri->ri",surrogate_weighted_learning_signal,state_derivative_traces[0])
                if trainable_families[1]:
                    gradient_targets[1].grad += recurrent_grad_multiplier * torch.einsum(
                        "br,bj->rj" if use_factorized_traces else "br,brj->rj",surrogate_weighted_learning_signal,state_derivative_traces[1])
            else:
                if trainable_families[0]:
                    gradient_targets[0].grad += input_grad_multiplier * torch.einsum("br,bri->ri",hidden_learning_signal,filtered_eligibility_traces[0])
                if trainable_families[1]:
                    gradient_targets[1].grad += recurrent_grad_multiplier * torch.einsum("br,brj->rj",hidden_learning_signal,filtered_eligibility_traces[1])
        if trainable_families[2]:
            gradient_targets[2].grad += readout_grad_multiplier * torch.einsum("bo,br->or",class_error,filtered_hidden_spikes)
    if allow_autapses and (trainable_families[0] or trainable_families[1]):
        psi_prev = psi
    previous_hidden_spikes = current_hidden_spikes
    state.filtered_hidden_spikes = filtered_hidden_spikes
    state.previous_hidden_spikes = previous_hidden_spikes
    state.psi_prev = psi_prev


def _finalize_eprop(gradient_targets, trainable_families, allow_autapses):
    """Clear structurally inactive diagonal only after a successful full loop."""
    if trainable_families[1] and not allow_autapses:
        gradient_targets[1].grad.fill_diagonal_(0.)


@torch.no_grad()
def grads_batch(expanded_input_history: torch.Tensor, readout_probability_history: torch.Tensor, one_hot_targets: torch.Tensor, nominal_threshold: float,
                hidden_pre_reset_membrane_history: torch.Tensor, hidden_spike_history: torch.Tensor, input_math_weights: torch.Tensor,
                recurrent_math_weights: torch.Tensor, readout_math_weights: torch.Tensor, params: dict,
                grad_targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
                refractory_mask: torch.Tensor | None = None,
                clamp_gate: torch.Tensor | None = None,
                realized_threshold: torch.Tensor | None = None) -> None:
    """D12–D17/D23 local e-prop, time-major tensors [T,B,features].

    The pre-clamp Jacobian gates the entire local eligibility recurrence,
    including direct input. Reset spikes are stopped. Bellec filters the
    instantaneous eligibility; Frenkel does not. Both filter emitted spikes
    for output weights. All histories begin at zero, even for delayed loss.

    Optional arguments:
        grad_targets: Floating-point master tensors in input, recurrent,
            readout order, with shapes [H,I], [H,H], [C,H]. If None, the
            mathematical weight arguments themselves receive gradients.
        refractory_mask: Same-forward boolean history [T,B,H]; True masks
            the surrogate spike derivative to zero. None applies no mask.
        clamp_gate: Same-forward boolean history [T,B,H]; True where the
            unclamped membrane drive is at or above the lower bound. False
            gates the entire local state derivative recurrence, including
            direct input. Required when a lower bound is configured.
        realized_threshold: Same-forward scalar threshold history [T]; each
            value centers the surrogate support, while the nominal threshold
            determines its normalization. Required with configured threshold
            noise; None uses the nominal threshold.

    Frozen matrices contribute to forward/feedback but have no eligibility
    allocations or gradient accumulation. This is not BPTT.
    """
    if params.get("linear_decay", False) or params.get("synapse", False):
        raise ValueError("Manual e-prop supports exponential membrane decay without synapse dynamics")
    mode = _normalize_eprop_mode(params.get("eprop_mode", "frenkel"))
    T, B, I = expanded_input_history.shape
    H = hidden_spike_history.shape[-1]
    soft_reset = bool(params.get("soft_reset", False))
    beta = float(params["beta_mem_rec"])
    kappa = float(params["beta_mem"])
    nominal_threshold_float = float(nominal_threshold)
    if not np.isfinite(nominal_threshold_float) or nominal_threshold_float <= 0:
        raise ValueError("Nominal e-prop threshold must be positive and finite")
    if hidden_pre_reset_membrane_history.shape != hidden_spike_history.shape or hidden_spike_history.shape[:2] != (T,B) or readout_probability_history.shape[:2] != (T,B):
        raise ValueError("Incompatible time/batch histories")
    if clamp_gate is None and params.get("lower_bound") is not None:
        raise ValueError("E-prop clamp requires the same-forward pre-clamp gate")
    if clamp_gate is not None and (clamp_gate.shape != hidden_spike_history.shape or clamp_gate.dtype != torch.bool):
        raise ValueError("clamp_gate must be boolean and match hidden history")
    if refractory_mask is not None and refractory_mask.shape != hidden_spike_history.shape:
        raise ValueError("refractory_mask must match hidden history")
    if realized_threshold is None and params.get("threshold_noise_std") not in (None,0):
        raise ValueError("Noisy e-prop requires same-forward realized thresholds")
    if realized_threshold is not None and realized_threshold.shape != (T,):
        raise ValueError("Expected one realized scalar threshold per timestep")
    supervision_steps = resolve_supervision(params, T)
    supervision_start = 0 if supervision_steps is None else T-supervision_steps
    gradient_targets = (input_math_weights,recurrent_math_weights,readout_math_weights) if grad_targets is None else grad_targets
    trainable_families = tuple(w.requires_grad for w in gradient_targets)
    for w, enabled in zip(gradient_targets,trainable_families):
        if enabled and w.grad is None:
            w.grad = torch.zeros_like(w)
        elif not enabled:
            w.grad = None
    if not any(trainable_families):
        return
    input_grad_multiplier,recurrent_grad_multiplier,readout_grad_multiplier = map(float,params.get("eprop_lr_layer",(1.,1.,1.)))
    dtype = expanded_input_history.dtype
    # Keep factorization only when the local membrane Jacobian is shared.
    allow_autapses = params.get("allow_autapses", False)
    if type(allow_autapses) is not bool:
        raise ValueError("allow_autapses must be boolean")
    use_factorized_traces = soft_reset and clamp_gate is None and not allow_autapses
    state = _init_eprop_state(expanded_input_history, recurrent_math_weights, one_hot_targets,
                              B, I, H, dtype, mode, trainable_families, allow_autapses,
                              use_factorized_traces)
    if clamp_gate is not None and any(trainable_families[:2]):
        state.reuse_clamp_result = _can_reuse_eprop_clamp_result(
            expanded_input_history, readout_probability_history, one_hot_targets,
            hidden_pre_reset_membrane_history, hidden_spike_history, input_math_weights,
            recurrent_math_weights, readout_math_weights, gradient_targets,
            refractory_mask, clamp_gate, realized_threshold, params)
    for t in range(T):
        _step_eprop(state, t, expanded_input_history, readout_probability_history,
                    hidden_pre_reset_membrane_history, hidden_spike_history,
                    readout_math_weights, params, gradient_targets, refractory_mask,
                    clamp_gate, realized_threshold, mode, soft_reset, beta, kappa,
                    nominal_threshold_float, supervision_start, trainable_families,
                    input_grad_multiplier, recurrent_grad_multiplier,
                    readout_grad_multiplier, dtype, allow_autapses, use_factorized_traces)
    _finalize_eprop(gradient_targets, trainable_families, allow_autapses)


def save_weights(
    layers: list | tuple,
    possible_weights: torch.Tensor | None = None,
    *,
    quantize_weights: int | None = None) -> dict[str, np.ndarray]:
    """
    Extract weight matrices from network layers as numpy arrays for storage.

    This function extracts all weight matrices from the network layers and converts
    them to numpy arrays (detached from computational graph and moved to CPU).
    Useful for saving weight snapshots at initialization or after training.

    Parameters
    ----------
    layers : list or tuple
        Container with [recurrent_layer, feedforward_layer] objects.
    possible_weights : torch.Tensor or None, optional
        Legacy explicit quantization levels tensor.
    quantize_weights : int or None, optional
        Symmetric quantization bit depth; when provided, export the same
        quantized weights used by the forward pass.

    Returns
    -------
    dict
        Dictionary containing:
        - 'rec_ff_weights': input-to-hidden weights [hidden_neurons, input_features]
        - 'rec_rec_weights': recurrent weights [hidden_neurons, hidden_neurons]
        - 'out_weights': hidden-to-output weights [output_neurons, hidden_neurons]

    Examples
    --------
    >>> initial_weights = save_weights(layers)
    >>> np.savez('initial_weights.npz', **initial_weights)
    """
    rec_layer, ff_layer = layers

    def _export_tensor(weight_tensor: torch.Tensor) -> np.ndarray:
        tensor = weight_tensor.detach()
        if quantize_weights is not None:
            tensor = quantize_weight(tensor, quantize_weights)
        elif possible_weights is not None:
            levels = possible_weights.to(device=tensor.device, dtype=tensor.dtype)
            quantized = ste_fn(tensor, levels)
            if quantized is None:
                raise RuntimeError("STE quantization returned None")
            tensor = quantized.detach()
        # An exported snapshot must not alias live CPU parameter storage.
        return tensor.cpu().numpy().copy()

    weights = {
        'rec_ff_weights': _export_tensor(rec_layer.ff_weights.data),
        'rec_rec_weights': _export_tensor(rec_layer.rec_weights.data),
        'out_weights': _export_tensor(ff_layer.ff_weights.data)
    }

    return weights


def apply_resume_weights(layers: list, weights, params: dict) -> None:
    """Verified checkpoint warm start; raw arrays only for synthetic callers."""
    if isinstance(weights, ModelCheckpoint):
        apply_checkpoint(layers, weights, params)
        return
    if params.get("preprocessing_identifier") is not None or params.get("preprocessing") is not None:
        raise ValueError("D28: realized data requires a compatible versioned model checkpoint")
    required = ("rec_ff_weights", "rec_rec_weights", "out_weights")
    if not isinstance(weights, dict) or set(weights) != set(required):
        raise ValueError("Invalid synthetic resume weight keys")
    dst = (layers[0].ff_weights, layers[0].rec_weights, layers[1].ff_weights)
    src = []
    for key, tensor in zip(required, dst):
        array = np.asarray(weights[key])
        expected = tensor.detach().cpu().numpy().dtype
        if array.shape != tuple(tensor.shape) or array.dtype != expected:
            raise ValueError(f"{key} shape or dtype mismatch; no implicit conversion")
        if not np.isfinite(array).all():
            raise FloatingPointError(f"Nonfinite master weights: {key}")
        src.append(torch.as_tensor(array, device=tensor.device))
    with torch.no_grad():
        for tensor, value in zip(dst, src):
            tensor.copy_(value)


def load_weights_from_model(model_path: str, map_location="cpu") -> dict:
    """Read master arrays from a restricted checkpoint, for inspection only.

    Real-data warm start must retain its metadata via load_model_checkpoint.
    Arrays are independent CPU NumPy snapshots; map_location is retained for
    compatibility, not a request for dtype/device conversion.
    """
    checkpoint = load_model_checkpoint(model_path)
    return {key: value.numpy().copy() for key, value in checkpoint.weights.items()}


def copy_layers(layers: list) -> list:
    """D05: independent scientific snapshots without invoking constructors.

    Preserve the full layer configuration (including absolute noise std and
    trainability flags). Copy master tensors as fresh leaves, never retain
    gradients or graph history. Runtime refractory state starts empty.
    No generator is advanced; training RNG is owned by the run, not layers.
    """
    if len(layers) != 2 or not isinstance(layers[0], recurrent_layer) or not isinstance(layers[1], feedforward_layer):
        raise ValueError("Expected recurrent and feedforward RSNN layers.")
    result = []
    for layer in layers:
        clone = object.__new__(type(layer))
        for name, value in vars(layer).items():
            if name in ("ff_weights", "rec_weights"):
                setattr(clone, name, value.detach().clone().requires_grad_(value.requires_grad))
            elif name == "ref_per_tensor":
                setattr(clone, name, torch.zeros_like(value))
            elif name in ("refractory_rec", "clamp_rec", "threshold_rec"):
                setattr(clone, name, None)
            elif torch.is_tensor(value):
                raise ValueError(f"Unclassified layer tensor in scientific copy: {name}")
            else:
                setattr(clone, name, copy.deepcopy(value))
        clone.refractory_rec = None
        result.append(clone)
    return result
