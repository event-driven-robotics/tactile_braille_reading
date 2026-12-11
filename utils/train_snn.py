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
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .neuron_models import (feedforward_layer, recurrent_layer, ste_fn,
                            normalize_quantization_bits, quantize_weight)
from .snn import compute_winning_neuron, expand_input_copies, run_snn
from .validate_snn import compute_classification_accuracy
from .weight_telemetry import WeightTelemetry
from .gradient_telemetry import (sample_epoch, empty_gradient_record,
                                 component_gradients, summarize_gradients)
from .classification_metrics import (ClassificationMetrics, append_history,
                                     classification_window, expected_correctness, epoch_record)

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
    spike_counts = hidden_spikes.sum(dim=1)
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
    threshold: float,
    params: dict,
    mode: str,
    refractory_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the mode-specific spike surrogate, masked during refractoriness."""
    if threshold <= 0.0:
        raise ValueError(f"spike_threshold must be > 0 for e-prop, got {threshold}")

    triangular_support = torch.clamp(
        1.0 - torch.abs((voltage - threshold) / threshold),
        min=0.0,
    )
    if mode == 'bellec':
        derivative = (
            BELLEC_PSEUDO_DERIVATIVE_DAMPENING
            / threshold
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
    resume_weights: dict[str, np.ndarray] | None = None,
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

    resume_weights : dict or None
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

    _validate_eprop_decay_mode(params)

    # Num of spiking neurons used to encode each channel
    nb_input_copies = params['nb_input_copies']
    logger.debug(f"Number of input copies {nb_input_copies}")
    # Network parameters
    nb_inputs = 2*len(params["selected_channels"])*nb_input_copies
    nb_outputs = len(params["letters"])
    nb_hidden = params['nb_hidden']
    logger.debug(f"Number of hidden neurons {nb_hidden}")

    tau_syn = params['tau_mem']/params['tau_ratio']
    if not params["synapse"]:
        alpha = 0.0  # here we disable synapse dynamics
    else:
        alpha = float(np.exp(-params["time_step"]/tau_syn))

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
                                soft_reset=params["soft_reset"])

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

    layers = [rec_layer, ff_layer]

    if resume_weights is not None:
        apply_resume_weights(layers, resume_weights, params)
        logger.info("Resume weights applied to initialized layers.")

    train_rec_ff = bool(params.get("train_rec_ff", True))
    train_rec_rec = bool(params.get("train_rec_rec", True))
    train_out_ff = bool(params.get("train_out_ff", True))

    rec_layer.ff_weights.requires_grad_(train_rec_ff)
    rec_layer.rec_weights.requires_grad_(train_rec_rec)
    ff_layer.ff_weights.requires_grad_(train_out_ff)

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

    generator = DataLoader(dataset=dataset, batch_size=params["batch_size"], pin_memory=True,
                           shuffle=True, num_workers=4)

    # The optimization loop
    train_eval_interval = params.get("train_eval_interval", 1)
    if not isinstance(train_eval_interval, int) or train_eval_interval < 0:
        raise ValueError("train_eval_interval must be a nonnegative integer.")
    if params.get("early_stop_epochs", 0) > 0 and train_eval_interval != 1:
        raise ValueError("Legacy early stopping requires train_eval_interval=1.")
    if epoch_callback is not None and metric_history is None:
        metric_history = {}
    if validation_sample_callback is not None:
        if dataset_validation is None or params.get("evaluation_metric") != "expected_accuracy":
            raise ValueError("Sample callback requires expected-accuracy validation.")
        if metric_history is None:
            raise ValueError("Sample callback requires metric history.")
    if params.get("validation_samples", False) and validation_sample_callback is None:
        raise ValueError("Enabled validation samples require a sample writer.")
    if params.get("evaluation_metric") == "expected_accuracy":
        if dataset_validation is None:
            raise ValueError("Expected-accuracy training requires a validation split.")
        if params.get("early_stop_epochs", 0) > 0:
            raise ValueError("Disable legacy early stopping for expected-accuracy training until its policy is reviewed.")
    loss_hist_epochs = []
    accs_hist_epochs = [[], []]
    best_selection_acc_per_epoch = float("-inf")
    best_acc_layers = []

    gradient_interval = params.get("gradient_sample_interval", 0)
    if type(gradient_interval) is not int or gradient_interval < 0:
        raise ValueError("Gradient sample interval must be a nonnegative integer.")
    if gradient_interval and (params["eprop"] or metric_history is None):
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
        measure_gradient = sample_epoch(count_epoch + 1, params["epochs"], gradient_interval)
        # learning rate decreases over epochs
        # if e > nb_epochs/2:
        #     lr = lr * 0.9
        loss_hist_batches = []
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

            optimizer.zero_grad()

            spk_rec_readout, recs = run_snn(
                inputs=x_local, layers=layers, params=params)

            # average_spike_output[count_epoch] = torch.mean(
            #     torch.sum(spk_rec_readout, 1))
            # average_spike_recurrent[count_epoch] = torch.mean(
            #     torch.sum(recs[1], 1))

            spk_rec_hidden = recs[1]

            # Compute gradients based on selected learning algorithm
            if params["eprop"]:
                eprop_mode = _normalize_eprop_mode(
                    params.get("eprop_mode", "frenkel")
                )
                one_hot_encoded = torch.nn.functional.one_hot(
                    y_local, num_classes=len(params['letters']))
                # E-prop: manual gradient computation via eligibility traces
                mem_rec_hidden, spk_rec_hidden, mem_rec_readout = recs[:3]
                # For classification, use time-resolved class probabilities
                # derived from the readout membrane state.
                yo = torch.softmax(mem_rec_readout, dim=2)

                # The loss depends only on scores, never on a sampled winner.
                class_scores = classification_window(yo, params.get("delayed_output")).sum(dim=1)

                w_in_math: torch.Tensor
                w_rec_math: torch.Tensor
                w_out_math: torch.Tensor
                grad_targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None

                bits = normalize_quantization_bits(params.get("quantize_weights"))
                if bits is not None:
                    w_in_math = quantize_weight(layers[0].ff_weights, bits)
                    w_rec_math = quantize_weight(layers[0].rec_weights, bits)
                    w_out_math = quantize_weight(layers[1].ff_weights, bits)
                    grad_targets = (
                        layers[0].ff_weights,
                        layers[0].rec_weights,
                        layers[1].ff_weights,
                    )
                else:
                    w_in_math = layers[0].ff_weights
                    w_rec_math = layers[0].rec_weights
                    w_out_math = layers[1].ff_weights
                    grad_targets = None

                eprop_input = expand_input_copies(
                    x_local, params["nb_input_copies"])
                refractory_hidden = getattr(
                    layers[0], "refractory_rec", None)
                if refractory_hidden is not None:
                    refractory_hidden = refractory_hidden.permute(1, 0, 2)

                grads_batch(x=eprop_input.permute(1, 0, 2),
                            yo=yo.permute(1, 0, 2),
                            yt=one_hot_encoded,
                            thr=params["spike_threshold"],
                            v=mem_rec_hidden.permute(1, 0, 2),
                            z=spk_rec_hidden.permute(1, 0, 2),
                            w_in=w_in_math,
                            w_rec=w_rec_math,
                            w_out=w_out_math,
                            params=params,
                            grad_targets=grad_targets,
                            refractory_mask=refractory_hidden)

                # Compute loss for tracking purposes (not used for gradients in e-prop)
                log_p_y = log_softmax_fn(class_scores)
                classification_loss = loss_fn(log_p_y, y_local)
                loss_val = classification_loss
                if online_metrics is not None:
                    spike_regularization_loss = neuron_regularization_loss = loss_val.new_zeros(())
                    spike_count_l1 = mean_neuron_spike_count_l2 = loss_val.new_full((), float('nan'))
            else:
                class_scores = classification_window(
                    spk_rec_readout, params.get("delayed_output")).sum(dim=1)
                log_p_y = log_softmax_fn(class_scores)

                # Regularize hidden spike counts over the full sequence.
                spike_count_l1, mean_neuron_spike_count_l2 = hidden_spike_regularizers(
                    spk_rec_hidden)
                classification_loss = loss_fn(log_p_y, y_local)
                spike_regularization_loss = params['reg_spikes'] * spike_count_l1
                neuron_regularization_loss = params['reg_neurons'] * mean_neuron_spike_count_l2
                reg_loss = spike_regularization_loss + neuron_regularization_loss
                train_logger.debug("L1: %s; L2: %s", spike_regularization_loss,
                                   neuron_regularization_loss)
                loss_val = classification_loss + reg_loss
                # Only the first actual shuffled training batch at sampled epochs.
                # autograd.grad does not accumulate into master .grad; preserve the
                # original backward and Adamax update without replacing gradients.
                sampled = measure_gradient and batch_index == 1
                if sampled:
                    started = time.perf_counter()
                    master_weights = tuple(w for _, w in all_weights)
                    parts = component_gradients(
                        (classification_loss, spike_regularization_loss, neuron_regularization_loss),
                        master_weights, (1, params["reg_spikes"], params["reg_neurons"]))
                    extra_seconds = time.perf_counter() - started
                loss_val.backward()
                if sampled:
                    started = time.perf_counter()
                    gradient_record.update(summarize_gradients(master_weights, parts))
                    gradient_record.update(gradient_sampled=True, gradient_batch_index=batch_index,
                                           gradient_batch_size=len(y_local),
                                           gradient_measurement_seconds=extra_seconds + time.perf_counter() - started)
                    del parts

            if online_metrics is not None:
                batch_correctness = online_metrics.update(class_scores, y_local, spk_rec_hidden)
                loss_components.append(torch.stack([
                    classification_loss.detach(),
                    spike_regularization_loss.detach(),
                    neuron_regularization_loss.detach(),
                    spike_count_l1.detach(),
                    mean_neuron_spike_count_l2.detach(),
                ]).to(torch.float64))
            else:
                batch_correctness = expected_correctness(class_scores.detach(), y_local)

            if params.get('strict_training', False):
                if not torch.isfinite(loss_val).all() or any(
                    weight.grad is None or not torch.isfinite(weight.grad).all()
                    for weight in weights
                ):
                    raise FloatingPointError('Non-finite loss or missing/non-finite gradient in HPO trial.')
            optimizer.step()
            if params.get('strict_training', False) and any(
                not torch.isfinite(weight).all() for weight in weights
            ):
                raise FloatingPointError('Non-finite weight after HPO optimizer update.')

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
                if isinstance(loss_val, torch.Tensor):
                    loss_nan = torch.isnan(loss_val).item()
                    loss_inf = torch.isinf(loss_val).item()
                    train_logger.debug(f"Loss value: {loss_val.item():.6e}, has_nan={loss_nan}, has_inf={loss_inf}")
                    if loss_nan or loss_inf:
                        train_logger.warning(f"Loss anomaly detected: nan={loss_nan}, inf={loss_inf}")
                # Weight quantization check
                if train_logger.isEnabledFor(logging.DEBUG) and normalize_quantization_bits(params.get('quantize_weights')) is not None:
                    for name, param in zip(["rec_ff_weights", "rec_rec_weights", "out_weights"], weights):
                        unique_vals = torch.unique(quantize_weight(param.detach(), params['quantize_weights']))
                        train_logger.debug(f"Quantized weights for {name}: unique values = {unique_vals.cpu().numpy()}")

            batch_loss, batch_expected_correct = torch.stack([
                loss_val.detach().to(torch.float64), batch_correctness.sum()
            ]).cpu().tolist()
            loss_hist_batches.append(batch_loss)
            online_correctness_sum += batch_expected_correct

            # Debug logging: Log first batch of first epoch to check predictions
            if params['debug'] and count_epoch == 0 and batch_index == 1:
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
                hidden_spike_counts = torch.sum(spk_rec_hidden, dim=0)
                train_logger.debug(
                    f"    Spike count distribution (mean across batch): {hidden_spike_counts.mean(dim=0).cpu().detach().numpy()}")
                train_logger.debug(
                    f"    Spike count (min, max): ({hidden_spike_counts.min().item()}, {hidden_spike_counts.max().item()})")
                train_logger.debug(
                    f"    First 10 samples total spikes: {torch.sum(spk_rec_hidden[:min(10, len(y_local))], dim=(0,1)).cpu().detach().numpy()}")

                # Check output layer
                train_logger.debug(f"\n  Output layer statistics:")
                train_logger.debug(f"    Weights shape: {layers[1].ff_weights.shape}")
                train_logger.debug(
                    f"    Weights mean per neuron: {torch.mean(layers[1].ff_weights, dim=1).detach().cpu().numpy()}")
                train_logger.debug(
                    f"    Weights std per neuron: {torch.std(layers[1].ff_weights, dim=1).detach().cpu().numpy()}")
                h2_sample = torch.einsum(
                    "abc,cd->abd", (spk_rec_hidden[:min(10, len(y_local))], layers[1].ff_weights.t()))
                train_logger.debug(
                    f"    Input current (h2) mean per output neuron: {h2_sample.mean(dim=(0,1)).detach().cpu().numpy()}")
                train_logger.debug(
                    f"    Number of positive weights per output: {(layers[1].ff_weights > 0).sum(dim=1).cpu().tolist()}")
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

            # Free up memory by deleting large intermediate tensors
            # del spk_rec_readout, recs, spk_rec_hidden, m, am
            # if not params["eprop"]:
            # del log_p_y, reg_loss
        optimization_seconds = time.perf_counter() - optimization_started
        mean_loss_per_epoch = np.mean(loss_hist_batches)
        loss_hist_epochs.append(mean_loss_per_epoch)
        online_accuracy = online_correctness_sum / epoch_samples
        online_summary = {}
        if online_metrics is not None:
            components = torch.stack(loss_components).mean(0).cpu().tolist()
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
            device = torch.device(params["device"])
            rng_devices = ([device.index if device.index is not None else torch.cuda.current_device()]
                           if device.type == "cuda" else [])
            with torch.random.fork_rng(devices=rng_devices):
                train_epoch_accuracy, _, _ = compute_classification_accuracy(
                    dataset=dataset, layers=layers, params=params,
                    diagnostics=train_epoch_metrics, return_predictions=False)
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
            if validation_metrics is not None or params.get("evaluation_metric") == "expected_accuracy":
                selection_acc_per_epoch, _, _ = compute_classification_accuracy(
                    dataset=dataset_validation, layers=layers, params=params,
                    diagnostics=validation_metrics, return_predictions=False,
                    **({"sample_callback": lambda sample: validation_sample_callback(count_epoch, sample)}
                       if validation_sample_callback is not None else {}))
            else:
                selection_acc_per_epoch, _, _ = compute_classification_accuracy(
                    dataset=dataset_validation, layers=layers, params=params)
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

    return loss_hist_epochs, accs_hist_epochs, best_acc_layers


def grads_batch(x: torch.Tensor, yo: torch.Tensor, yt: torch.Tensor, thr: int, v: torch.Tensor, z: torch.Tensor, w_in: torch.Tensor, w_rec: torch.Tensor, w_out: torch.Tensor, params: dict, grad_targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None, refractory_mask: torch.Tensor | None = None) -> None:
    """
    Compute weight gradients using e-prop (eligibility propagation) for spiking neural networks.

    This function implements the e-prop learning algorithm for recurrent spiking neural networks.
    It computes eligibility traces for input, recurrent, and output connections using efficient
    1D convolutions, then combines these traces with the error signal to calculate weight gradients.
    Gradients are accumulated directly into the .grad attributes of the weight tensors for subsequent
    optimization steps.

    Parameters
    ----------
    x : torch.Tensor
        Input spike trains with shape [time, batch, input_features]
        Binary spikes (0 or 1) representing input activity over time

    yo : torch.Tensor
        Network output (predicted labels, one-hot encoded) with shape [time, batch, output_units]
        Predicted class probabilities or spike counts processed through one-hot encoding

    yt : torch.Tensor
        Target labels (one-hot encoded) with shape [batch, output_units]
        Ground truth class labels in one-hot format

    thr : int
        Firing threshold for neurons (typically 1.0)
        Neurons spike when membrane potential exceeds this threshold

    v : torch.Tensor
        Membrane potential traces of hidden neurons with shape [time, batch, hidden_neurons]
        Continuous voltage values before spike thresholding

    z : torch.Tensor
        Spike trains of hidden neurons with shape [time, batch, hidden_neurons]
        Binary spikes (0 or 1) representing hidden layer activity

    w_in : torch.Tensor
        Input-to-hidden weight matrix with shape [hidden_neurons, input_features]
        Gradients are accumulated in w_in.grad (initialized to zeros if None)

    w_rec : torch.Tensor
        Recurrent (hidden-to-hidden) weight matrix with shape [hidden_neurons, hidden_neurons]
        Gradients are accumulated in w_rec.grad (initialized to zeros if None)

    w_out : torch.Tensor
        Hidden-to-output weight matrix with shape [output_units, hidden_neurons]
        Gradients are accumulated in w_out.grad (initialized to zeros if None)

    params : dict
        Dictionary containing experimental parameters:
        - 'data_steps' : int
            Number of simulation timesteps (length of time dimension)
        - 'device' : str
            Device for computation ("cuda:0", "cpu", etc.)
        - 'dtype_torch' : torch.dtype
            Data type for tensors (float32, float64, etc.)
        - 'nb_hidden' : int
            Number of hidden neurons
        - 'eprop' : bool
            Should be True when calling this function
        - 'delayed_output' : int or None
            If set, only uses final delayed_output timesteps for gradient computation
            If None or 0, uses all timesteps
        - 'gamma' : float
            Surrogate gradient scaling factor for the spike function derivative approximation
            Typical value: 15.0 (controls steepness of surrogate gradient)
        - 'beta_mem_rec' : float
            Recurrent membrane retention factor and hidden eligibility decay
        - 'beta_mem' : float
            Readout membrane retention factor and output eligibility decay

    Returns
    -------
    None
        This function modifies weight gradients in-place via:
        - w_in.grad : Gradients for input-to-hidden weights
        - w_rec.grad : Gradients for recurrent weights  
        - w_out.grad : Gradients for hidden-to-output weights

    Notes
    -----
    **E-prop Algorithm Overview:**

    E-prop computes gradients using eligibility traces that track the causal relationship
    between weight changes and neuron spikes. This allows for online, memory-efficient learning
    without storing full network activations over time (required for BPTT).

    **Eligibility Trace Computation:**

    1. Mode-specific spike derivative approximation
       - Bellec: (0.3 / threshold) * triangular_support
       - Frenkel: gamma * triangular_support (software STE choice)
       - Both are zero during refractory steps

    2. Input traces: trace_in[b,r,i,t] tracks influence of input i on hidden neuron r at time t
       - Filtered by beta_mem_rec (exponential decay over time)
       - Modulated by surrogate gradient h

    3. Recurrent traces: trace_rec[b,r,j,t] tracks influence of hidden neuron j on neuron r
       - Captures recurrent dependencies in the network
       - Also filtered by beta_mem_rec

    4. Output traces: trace_out[b,r,t] tracks influence of hidden neuron r on output
       - Filtered by beta_mem

    **Time-Loop Implementation:**

    - Updates forward eligibility recursions explicitly at each timestep
    - Supports reset-aware and refractory-aware state updates
    - Accumulates batch and time contributions before the optimizer step

    **Error Signal:**

    - Error: err = predicted_output - target (one-hot encoded)
    - Backpropagated through output weights: L = err @ w_out.T
    - Combined with eligibility traces to compute gradients

    **Gradient Accumulation:**

    - w_in.grad += sum over batch and time of: L * trace_in
    - w_rec.grad += sum over batch and time of: L * trace_rec  
    - w_out.grad += sum over time of: err @ trace_out

    **Delayed Output Option:**

    If params["delayed_output"] is set:
    - Only uses final delayed_output timesteps for gradient computation
    - Reduces temporal credit assignment window
    - Can improve learning stability in some cases

    **Memory Optimization:**

    - Intermediate tensors (h, trace_in, trace_rec) are large (batch * neurons * time)
    - Commented-out deletions can be enabled to free memory explicitly
    - Consider reducing batch_size or data_steps if memory is limited

    References
    ----------
    Bellec et al. (2020). "A solution to the learning dilemma for recurrent networks 
    of spiking neurons." Nature Communications, 11(1), 3625.

    Examples
    --------
    >>> # After forward pass through network with e-prop
    >>> grads_batch(x, yo, yt, thr=1, v=mem_rec, z=spk_rec,
    ...            w_in=rec_layer.ff_weights, w_rec=rec_layer.rec_weights,
    ...            w_out=ff_layer.ff_weights, params=params)
    >>> # Now w_in.grad, w_rec.grad, w_out.grad contain accumulated gradients
    >>> optimizer.step()  # Apply gradients to weights
    """
    nb_inputs = x.shape[-1]

    if grad_targets is None:
        grad_w_in, grad_w_rec, grad_w_out = w_in, w_rec, w_out
    else:
        grad_w_in, grad_w_rec, grad_w_out = grad_targets

    if grad_w_in.grad is None:
        grad_w_in.grad = torch.zeros_like(grad_w_in)
    if grad_w_rec.grad is None:
        grad_w_rec.grad = torch.zeros_like(grad_w_rec)
    if grad_w_out.grad is None:
        grad_w_out.grad = torch.zeros_like(grad_w_out)

    mode = _normalize_eprop_mode(params.get("eprop_mode", "frenkel"))
    soft_reset = bool(params.get("soft_reset", False))

    if mode == "bellec":
        nb_hidden = int(params['nb_hidden'])
        batch_size = x.shape[1]
        dtype = params['dtype_torch']
        device = params['device']
        hidden_decay = float(params['beta_mem_rec'])
        beta_out = float(params['beta_mem'])
        lr_in, lr_rec, lr_out = params.get('eprop_lr_layer', (1.0, 1.0, 1.0))
        thr_value = float(thr)

        # Bellec et al. e-prop (online recursion):
        # epsilon_t = d h_t / d h_{t-1} * epsilon_{t-1} + d h_t / dW
        # e_t = d z_t / d h_t * epsilon_t
        # gradient = sum_t L_t * \bar{e}_t, with \bar{e}_t low-pass filtered by output leak.
        if soft_reset:
            pre_in = torch.zeros(
                (batch_size, nb_inputs), device=device, dtype=dtype)
            pre_rec = torch.zeros(
                (batch_size, nb_hidden), device=device, dtype=dtype)
        else:
            epsilon_in = torch.zeros(
                (batch_size, nb_hidden, nb_inputs), device=device, dtype=dtype)
            epsilon_rec = torch.zeros(
                (batch_size, nb_hidden, nb_hidden), device=device, dtype=dtype)
        z_prev = torch.zeros((batch_size, nb_hidden), device=device, dtype=dtype)

        bar_e_in = torch.zeros((batch_size, nb_hidden, nb_inputs), device=device, dtype=dtype)
        bar_e_rec = torch.zeros((batch_size, nb_hidden, nb_hidden), device=device, dtype=dtype)
        bar_z = torch.zeros((batch_size, nb_hidden), device=device, dtype=dtype)

        start_idx = 0
        if params["eprop"] and params["delayed_output"] is not None and params["delayed_output"] > 0:
            start_idx = max(0, x.shape[0] - int(params["delayed_output"]))

        yt_float = yt.to(dtype)

        for t in range(x.shape[0]):
            x_t = x[t]
            z_t = z[t]
            v_t = v[t]

            # With subtractive stopped reset, the state Jacobian is beta.  A
            # multiplicative stopped reset contributes the exact (1-z[t-1])
            # gate and makes epsilon postsynaptic/synapse specific.
            if soft_reset:
                pre_in = hidden_decay * pre_in + x_t
                pre_rec = hidden_decay * pre_rec + z_prev
            else:
                reset_jacobian = 1.0 - z_prev
                epsilon_in = (
                    hidden_decay * reset_jacobian.unsqueeze(-1) * epsilon_in
                    + x_t.unsqueeze(1)
                )
                epsilon_rec = (
                    hidden_decay * reset_jacobian.unsqueeze(-1) * epsilon_rec
                    + z_prev.unsqueeze(1)
                )

            refractory_t = None if refractory_mask is None else refractory_mask[t]
            psi = _eprop_spike_derivative(
                v_t, thr_value, params, mode, refractory_t
            )

            if soft_reset:
                e_in = psi.unsqueeze(-1) * pre_in.unsqueeze(1)
                e_rec = psi.unsqueeze(-1) * pre_rec.unsqueeze(1)
            else:
                e_in = psi.unsqueeze(-1) * epsilon_in
                e_rec = psi.unsqueeze(-1) * epsilon_rec

            bar_e_in = beta_out * bar_e_in + e_in
            bar_e_rec = beta_out * bar_e_rec + e_rec
            bar_z = beta_out * bar_z + z_t

            if t >= start_idx:
                err_t = yo[t].to(dtype) - yt_float
                learning_t = torch.einsum('bo,or->br', err_t, w_out)

                grad_w_in.grad += float(lr_in) * torch.einsum('br,bri->ri', learning_t, bar_e_in)
                grad_w_rec.grad += float(lr_rec) * torch.einsum('br,brj->rj', learning_t, bar_e_rec)
                grad_w_out.grad += float(lr_out) * torch.einsum('bo,br->or', err_t, bar_z)

            z_prev = z_t

        # The recurrent forward path masks self-connections.
        grad_w_rec.grad.fill_diagonal_(0.0)
        return

    # Frenkel/ReckOn-inspired mode: subtractive reset uses decoupled
    # presynaptic traces and postsynaptic LS*STE factors. Multiplicative hard
    # reset uses exact synapse-indexed reset-aware traces instead.
    dtype = params['dtype_torch']
    device = params['device']
    nb_hidden = int(params['nb_hidden'])
    batch_size = x.shape[1]
    thr_value = float(thr)
    lr_in, lr_rec, lr_out = params.get('eprop_lr_layer', (1.0, 1.0, 1.0))

    decay_out_raw = params.get('beta_mem')
    decay_rec_raw = params.get('beta_mem_rec')
    if decay_out_raw is None or decay_rec_raw is None:
        raise ValueError(
            "Missing decay constants for experimental e-prop: "
            "expected beta_mem and beta_mem_rec."
        )
    decay_out = float(decay_out_raw)
    decay_rec = float(decay_rec_raw)

    if soft_reset:
        pre_in_trace = torch.zeros(
            (batch_size, nb_inputs), device=device, dtype=dtype)
        pre_rec_trace = torch.zeros(
            (batch_size, nb_hidden), device=device, dtype=dtype)
    output_trace = torch.zeros((batch_size, nb_hidden), device=device, dtype=dtype)
    z_prev = torch.zeros((batch_size, nb_hidden), device=device, dtype=dtype)
    if not soft_reset:
        reset_epsilon_in = torch.zeros(
            (batch_size, nb_hidden, nb_inputs), device=device, dtype=dtype)
        reset_epsilon_rec = torch.zeros(
            (batch_size, nb_hidden, nb_hidden), device=device, dtype=dtype)

    start_idx = 0
    if params["eprop"] and params["delayed_output"] is not None and params["delayed_output"] > 0:
        start_idx = max(0, x.shape[0] - int(params["delayed_output"]))

    yt_float = yt.to(dtype)

    for t in range(x.shape[0]):
        x_t = x[t].to(dtype)
        z_t = z[t].to(dtype)
        v_t = v[t].to(dtype)

        if soft_reset:
            pre_in_trace = decay_rec * pre_in_trace + x_t
            pre_rec_trace = decay_rec * pre_rec_trace + z_prev
        else:
            reset_jacobian = 1.0 - z_prev
            reset_epsilon_in = (
                decay_rec * reset_jacobian.unsqueeze(-1) * reset_epsilon_in
                + x_t.unsqueeze(1)
            )
            reset_epsilon_rec = (
                decay_rec * reset_jacobian.unsqueeze(-1) * reset_epsilon_rec
                + z_prev.unsqueeze(1)
            )
        output_trace = decay_out * output_trace + z_t

        refractory_t = None if refractory_mask is None else refractory_mask[t]
        ste_t = _eprop_spike_derivative(
            v_t, thr_value, params, mode, refractory_t
        )

        err_t = yo[t].to(dtype) - yt_float
        ls_t = torch.einsum('bo,or->br', err_t, w_out)
        post_factor = ste_t * ls_t

        if t >= start_idx:
            if soft_reset:
                grad_w_in.grad += float(lr_in) * torch.einsum('br,bi->ri', post_factor, pre_in_trace)
                grad_w_rec.grad += float(lr_rec) * torch.einsum('br,bj->rj', post_factor, pre_rec_trace)
            else:
                grad_w_in.grad += float(lr_in) * torch.einsum(
                    'br,bri->ri', post_factor, reset_epsilon_in)
                grad_w_rec.grad += float(lr_rec) * torch.einsum(
                    'br,brj->rj', post_factor, reset_epsilon_rec)
            grad_w_out.grad += float(lr_out) * torch.einsum('bo,br->or', err_t, output_trace)

        z_prev = z_t

    # Self-connections are masked out of the recurrent forward pass, so their
    # exact gradient is zero in both e-prop modes.
    grad_w_rec.grad.fill_diagonal_(0.0)

    # Free remaining large tensors
    # del trace_out, L, err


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


def apply_resume_weights(layers: list, weights: dict[str, np.ndarray], params: dict) -> None:
    """
    Apply pretrained weights to newly initialized layers.

    Parameters
    ----------
    layers : list
        [recurrent_layer, feedforward_layer] objects to receive weights.
    weights : dict
        Weight dictionary with keys 'rec_ff_weights', 'rec_rec_weights', 'out_weights'.
    params : dict
        Training params containing 'device' and 'dtype_torch'.
    """
    required_keys = ["rec_ff_weights", "rec_rec_weights", "out_weights"]
    missing = [key for key in required_keys if key not in weights]
    if missing:
        raise ValueError(f"Resume weights missing keys: {missing}")

    rec_layer, ff_layer = layers

    rec_ff = np.asarray(weights["rec_ff_weights"])
    rec_rec = np.asarray(weights["rec_rec_weights"])
    out = np.asarray(weights["out_weights"])

    if rec_ff.shape != tuple(rec_layer.ff_weights.shape):
        raise ValueError(
            f"rec_ff_weights shape mismatch: expected {tuple(rec_layer.ff_weights.shape)}, "
            f"got {rec_ff.shape}")
    if rec_rec.shape != tuple(rec_layer.rec_weights.shape):
        raise ValueError(
            f"rec_rec_weights shape mismatch: expected {tuple(rec_layer.rec_weights.shape)}, "
            f"got {rec_rec.shape}")
    if out.shape != tuple(ff_layer.ff_weights.shape):
        raise ValueError(
            f"out_weights shape mismatch: expected {tuple(ff_layer.ff_weights.shape)}, "
            f"got {out.shape}")

    rec_ff_tensor = torch.as_tensor(rec_ff, device=params["device"], dtype=params["dtype_torch"])
    rec_rec_tensor = torch.as_tensor(rec_rec, device=params["device"], dtype=params["dtype_torch"])
    out_tensor = torch.as_tensor(out, device=params["device"], dtype=params["dtype_torch"])

    rec_layer.ff_weights.data.copy_(rec_ff_tensor)
    rec_layer.rec_weights.data.copy_(rec_rec_tensor)
    ff_layer.ff_weights.data.copy_(out_tensor)


def load_weights_from_model(model_path: str, map_location="cpu") -> dict:
    """
    Load a saved model (.pt) and return a weight dictionary.

    Parameters
    ----------
    model_path : str
        Path to a saved model file created with torch.save(best_layers, ...).
    map_location : str or torch.device
        Device mapping for torch.load (default: "cpu").
    """
    # NOTE: these checkpoints store full layer objects; weights_only must be False.
    layers = torch.load(model_path, map_location=map_location, weights_only=False)
    if not isinstance(layers, (list, tuple)) or len(layers) != 2:
        raise ValueError("Expected a list/tuple of [recurrent_layer, feedforward_layer].")
    return save_weights(layers)


def copy_layers(layers: list) -> list:
    """
    Create deep copies of layer objects by recreating them with copied weights.

    This function manually copies spiking neural network layer objects to avoid deepcopy
    issues with PyTorch tensors that have gradients attached. It creates new layer instances
    with the same architecture and copies over the learned weights (detached from the
    computational graph).

    Parameters
    ----------
    layers : list
        List of [recurrent_layer, feedforward_layer] objects to copy
        These should be instances of the recurrent_layer and feedforward_layer classes

    Returns
    -------
    list
        New list [new_recurrent_layer, new_feedforward_layer] with:
        - Same architecture (nb_inputs, nb_neurons, etc.) as original layers
        - Copied weights (detached and cloned to break gradient connections)
        - Fresh computational graph (no gradient history)

    Notes
    -----
    **Why Not Use copy.deepcopy():**
    - PyTorch tensors with gradients attached cause issues with deepcopy
    - Computational graph references can lead to memory leaks
    - Manual recreation ensures clean separation between original and copy

    **Attributes Copied:**
    For recurrent_layer:
    - ff_weights: input-to-hidden weights [hidden_neurons, input_features]
    - rec_weights: recurrent weights [hidden_neurons, hidden_neurons]

    For feedforward_layer:
    - ff_weights: hidden-to-output weights [output_neurons, hidden_neurons]

    **Attributes Preserved:**
    - batch_size, nb_inputs, nb_neurons: layer dimensions
    - fwd_scale, rec_scale: weight initialization scales
    - alpha, beta: neuron dynamics parameters
    - ref_per: refractory period settings

    **Use Case:**
    - Save best model during training without affecting ongoing optimization
    - Store multiple model checkpoints at different epochs
    - Compare different models with same architecture but different weights

    **Detach vs Clone:**
    - .detach(): removes tensor from computational graph (no gradients)
    - .clone(): creates new tensor with copied data
    - Together: creates independent copy safe for long-term storage

    Examples
    --------
    >>> # During training loop
    >>> if test_acc > best_test_acc:
    ...     best_test_acc = test_acc
    ...     best_layers = copy_layers(layers)  # Save best model
    >>> # Later, load best model for evaluation
    >>> layers = best_layers
    >>> test_accuracy = evaluate(layers, test_data)

    See Also
    --------
    recurrent_layer : Recurrent spiking layer class
    feedforward_layer : Feedforward spiking layer class
    """
    rec_layer, ff_layer = layers

    # Create new recurrent layer instance
    new_rec_layer = recurrent_layer(
        batch_size=rec_layer.batch_size,
        nb_inputs=rec_layer.nb_inputs,
        nb_neurons=rec_layer.nb_neurons,
        fwd_weight_scale=rec_layer.fwd_weight_scale,
        rec_weight_scale=rec_layer.rec_weight_scale,
        alpha=rec_layer.alpha,
        beta=rec_layer.beta,
        eprop=rec_layer.eprop,
        linear_decay=rec_layer.linear_decay,
        device=rec_layer.device,
        dtype=rec_layer.dtype,
        ref_per=rec_layer.ref_per,
        gamma=rec_layer.gamma,
        spike_threshold=rec_layer.spike_threshold,
        soft_reset=getattr(rec_layer, "soft_reset", False)
    )
    # Copy weights (detached and cloned to break gradient connection)
    new_rec_layer.ff_weights.data = rec_layer.ff_weights.data.detach().clone()
    new_rec_layer.rec_weights.data = rec_layer.rec_weights.data.detach().clone()

    # Create new feedforward layer instance
    new_ff_layer = feedforward_layer(
        batch_size=ff_layer.batch_size,
        nb_inputs=ff_layer.nb_inputs,
        nb_neurons=ff_layer.nb_neurons,
        fwd_weight_scale=ff_layer.fwd_weight_scale,
        alpha=ff_layer.alpha,
        beta=ff_layer.beta,
        eprop=ff_layer.eprop,
        linear_decay=ff_layer.linear_decay,
        device=ff_layer.device,
        dtype=ff_layer.dtype,
        ref_per=ff_layer.ref_per,
        gamma=ff_layer.gamma,
        spike_threshold=ff_layer.spike_threshold,
        soft_reset=getattr(ff_layer, "soft_reset", False)
    )
    # Copy weights (detached and cloned)
    new_ff_layer.ff_weights.data = ff_layer.ff_weights.data.detach().clone()

    return [new_rec_layer, new_ff_layer]
