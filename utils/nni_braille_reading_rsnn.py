"""braille_reading_rsnn_nni.py

Comprehensive training script for spiking recurrent neural networks (SRNNs) on tactile 
braille letter classification tasks with full command-line configurability.

This script provides a complete training pipeline for spiking neural networks with:
- Configurable network architecture (neurons, layers, connections)
- Multiple learning algorithms (BPTT, e-prop)
- Flexible neuron dynamics (exponential/linear decay, synaptic filtering, refractory periods)
- Data preprocessing options (mechanoreceptor encoding, channel selection, letter filtering)
- Regularization and weight quantization support
- Comprehensive evaluation with confusion matrices and network activity visualization
- Reproducible experiments with seed control
- GPU acceleration support

The module supports both command-line execution and a callable run_training() API.
The callable API is import-safe and intended for NNI trials running in parallel.

Usage Examples
--------------
Train with default settings (all letters, e-prop disabled, 450 neurons):
    python braille_reading_rsnn.py

Train with e-prop on specific letters:
    python braille_reading_rsnn.py --eprop --letters A B C

Custom architecture with validation set:
    python braille_reading_rsnn.py --nb_hidden 100 --validation

Select specific tactile sensors:
    python braille_reading_rsnn.py --selected_channels 0 1 2 5 8

Run inference-only evaluation from a resumed model (no training):
    python braille_reading_rsnn.py --resume-run-id 20260130_1151_exploration --inference-only

Equivalent forms also supported:
    python braille_reading_rsnn.py --resume_training 20260130_1151_exploration --inference_only=true
    python braille_reading_rsnn.py --resume_training 20260130_1151_exploration --inference_only=false

Resume existing training from a previous run folder (auto-picks newest best_model_*.pt):
    python braille_reading_rsnn.py --resume-run-id 20260130_1151_exploration

Resume from a specific checkpoint file in that run folder:
    python braille_reading_rsnn.py --resume-run-id 20260130_1151_exploration --resume-model-name best_model_50_neurons_A_B_rep_1.pt

Resume behavior and CLI overrides:
    - When --resume-run-id is used, parameters are loaded from:
      results/<run_id>/experiment_parameters.json
        - Loaded parameters are merged with CLI arguments.
        - Any parameter explicitly passed on the CLI overrides the loaded value.
    - --resume-model-name only selects which checkpoint to load; it does not alter
      the loaded experiment hyperparameters.

Author: Simon F. Muller-Cleve
Date: January 15, 2026
"""
import argparse
import json
import logging
import math
import os
import time
import random
import sys
from datetime import datetime
from pathlib import Path
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypedDict

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import TensorDataset

# Add parent directory to path to import from utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from utils.data_loader import load_and_extract, write_data_manifest
from utils.rsnn_checkpoint import (capture_model, save_model_checkpoint, load_model_checkpoint,
                                   require_compatible, restore_model, save_weight_export,
                                   source_split_seed, write_import_manifest, save_json_record,
                                   require_source_success)
from utils.rsnn_integrity import POLICY as INTEGRITY_POLICY, require_precision, record_failure
from utils.rsnn_connectivity import save_connectivity
from utils.rsnn_checkpoint import _atomic_publish
from copy import deepcopy
from utils.rsnn_rng import VERSION as RNG_VERSION, run_seed, begin_repetition, evaluation_params, write_rng_manifest
from utils.neuron_models import configure_weight_quantization, normalize_quantization_bits
from utils.run_ids import create_run_directories
from utils.research_provenance import capture_runtime_provenance, utc_now, write_repetition_timing
from utils.classification_metrics import history_metadata, repetition_metric_summary, epoch_jsonl_writer
from utils.train_snn import (
    _validate_eprop_decay_mode,
    build_and_train,
    load_weights_from_model,
)
from utils.validate_snn import (compute_classification_accuracy,
                                capture_classification, plot_confusion_matrix,
                                plot_network_activity,
                                plot_training_performance,
                                plot_training_performance_repetitive_runs)


class AccuracyMetrics(TypedDict):
    """NNI model-selection payload; test performance is deliberately excluded."""

    default: float
    training_accuracy: float
    validation_accuracy: float


def make_accuracy_metrics(
    *,
    validation_accuracy: float,
    training_accuracy: float,
) -> AccuracyMetrics:
    """Build and validate the accuracy payload reported to NNI."""

    metrics: AccuracyMetrics = {
        "default": float(validation_accuracy),
        "training_accuracy": float(training_accuracy),
        "validation_accuracy": float(validation_accuracy),
    }
    for name, value in metrics.items():
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                f"{name} must be a finite accuracy in [0, 1], got {value!r}."
            )
    return metrics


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


def parse_arguments(argv: Sequence[str] | None = None):
    """
    Parse command line arguments for experiment configuration.

    Returns
    -------
    dict
        Dictionary containing all experiment parameters with computed derived values.
        Includes network architecture, training hyperparameters, neuron dynamics,
        regularization settings, data configuration, and model options.
    """
    def _str2bool(value):
        if isinstance(value, bool):
            return value
        value = str(value).strip().lower()
        if value in {'true', 't', '1', 'yes', 'y'}:
            return True
        if value in {'false', 'f', '0', 'no', 'n'}:
            return False
        raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")

    def _str2float_or_none(value):
        """Parse float or 'None' string to float or None."""
        if value is None:
            return None
        value_str = str(value).strip().lower()
        if value_str in {'none', 'null', 'na', 'n/a'}:
            return None
        try:
            return float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid float or None value: {value}")

    parser = argparse.ArgumentParser(
        description='Train RSNN for Braille letter classification',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # Path configuration
    parser.add_argument('--fig_path', type=str, default='./figures',
                        help='Path to save figures')
    parser.add_argument('--model_path', type=str, default='./models',
                        help='Path to save models')
    parser.add_argument('--results_path', type=str, default='./results',
                        help='Path to save results')
    parser.add_argument('--log_path', type=str, default='./logs',
                        help='Path to save log files')
    parser.add_argument('--input_data_path', type=str, default='./data/100Hz/',
                        help='Path to input data files')

    # Training parameters
    parser.add_argument('--debug', action='store_true', default=False,
                        help='Enable debug mode: automatically sets log_level to DEBUG for detailed diagnostics')
    parser.add_argument('--cuda', action=argparse.BooleanOptionalAction, default=True,
                        help='Use CUDA for GPU acceleration (enabled by default; use --no-cuda to disable if available)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Set random seed for reproducibility (if not set, randomness is not fixed; if set, uses the provided integer as the seed value)')
    parser.add_argument('--validation', action='store_true', default=False,
                        help='Create validation set from training data')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--repetitions', type=int, default=1,
                        help='Number of repetitions of training runs')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                        help='Learning rate for optimizer')
    parser.add_argument('--early_stop_epochs', type=int, default=0,
                        help='Number of initial epochs to check for improvement. '
                             'If training accuracy does not improve beyond random chance '
                             'within this many epochs, training stops early. '
                             'Set to 0 to disable early stopping. (default: 0)')
    parser.add_argument('--early_stop_threshold', type=float, default=5.0,
                        help='Percentage points above chance level required to continue training. '
                             'Chance level = 1/num_classes. For example, with 2 classes (50%% chance), '
                             'a threshold of 5.0 means training must reach 55%% accuracy. '
                             'With 26 classes (3.85%% chance), 5.0 means 8.85%% accuracy. '
                             'If training accuracy stays below this adaptive threshold for the first '
                             'early_stop_epochs, training is stopped. (default: 5.0)')

    # Versioned data import. Historical row formats need explicit provenance.
    parser.add_argument('--encoded-data-path', dest='encoded_file', default=None,
                        help='Explicit trusted encoded pickle path')
    parser.add_argument('--source-channel-base', '--source_channel_base', type=int, choices=[0, 1], default=None,
                        help='Declared physical ID base for an unversioned row-format import')
    parser.add_argument('--source-schema-provenance', '--source_schema_provenance', default=None,
                        help='Source producer/version evidence for an unversioned row-format import')
    parser.add_argument('--split-seed', '--split_seed', type=int, default=None,
                        help='Independent stratified split seed; set explicitly for reproducibility')

    # Network architecture
    parser.add_argument('--selected_channels', type=int, nargs='+', default=list(range(12)),
                        help='List of selected input channels (taxels)')
    parser.add_argument('--nb_hidden', type=int, default=450,
                        help='Number of recurrent hidden neurons')
    parser.add_argument('--nb_input_copies', type=int, default=1,
                        help='Number of copies for each input channel')

    # Neuron dynamics
    parser.add_argument('--tau_mem', type=float, default=0.06,
                        help='Membrane time constant (seconds)')
    parser.add_argument('--tau_mem_rec', type=float, default=0.06,
                        help='Recurrent membrane time constant (seconds)')
    parser.add_argument('--tau_ratio', type=float, default=10,
                        help='Ratio for tau_syn calculation')
    parser.add_argument('--ref_per_ms', type=float, default=3.0,
                        help='Refractory period in milliseconds (converted to timesteps using time_bin_size)')
    parser.add_argument('--ref_per_timesteps', type=int, default=None,
                        help='[Deprecated] Refractory period in timesteps. If set, it overrides --ref_per_ms.')
    parser.add_argument('--eprop-delayed-output', '--delayed-output', '--delayed_output',
                        dest='eprop_delayed_output', type=int, default=None,
                        help='Final supervised simulation timesteps for e-prop (None/0: full trial)')
    parser.add_argument('--lower_bound', type=_str2float_or_none, default=None,
                        help='Lower bound for membrane potential (set to None to disable clamping; default: None)')
    parser.add_argument('--threshold_noise_std', type=float, default=0.0,
                        help='Gaussian threshold noise std as a percentage of nominal threshold (0 disables noise).')
    parser.add_argument('--evaluation-noise', '--evaluation_noise', choices=['configured', 'disabled'],
                        default='configured', help='Use configured noise by default; explicitly disable for nominal-threshold evaluation')
    parser.add_argument('--evaluation-seed', '--evaluation_seed', type=int, default=None,
                        help='Optional master seed for purpose-specific evaluation replay')

    # Weight parameters
    parser.add_argument('--fwd_weight_scale', type=float, default=1.0,
                        help='Forward weight initialization scale')
    parser.add_argument('--weight_scale_factor', type=float, default=0.02,
                        help='Recurrent weight scale factor')
    parser.add_argument('--train_rec_ff', type=_str2bool, default=True,
                        help='Whether recurrent layer input weights are trainable')
    parser.add_argument('--allow-autapses', action=argparse.BooleanOptionalAction, default=False,
                        help='Allow trainable recurrent self-connections (default: disabled)')
    parser.add_argument('--train_rec_rec', type=_str2bool, default=True,
                        help='Whether recurrent layer recurrent weights are trainable')
    parser.add_argument('--train_out_ff', type=_str2bool, default=True,
                        help='Whether readout layer weights are trainable')

    # Regularization
    parser.add_argument('--reg_spikes', type=float, default=0.0015,
                        help='L1 regularization coefficient for spikes')
    parser.add_argument('--reg_neurons', type=float, default=0.001,
                        help='L2 regularization coefficient for neurons')

    # Learning algorithm
    parser.add_argument('--eprop', action='store_true', default=False,
                        help='Use e-prop instead of BPTT')
    parser.add_argument('--eprop_mode', type=str, default='frenkel',
                        choices=['frenkel', 'bellec', 'experimental', 'traditional'],
                        help='E-prop update variant: frenkel (ReckOn-style decoupled update) or bellec (online recursion). '
                             'Legacy aliases accepted: experimental=frenkel, traditional=bellec')
    parser.add_argument('--gamma', type=float, default=15.0,
                        help='Surrogate gradient scale factor')
    parser.add_argument('--spike_threshold', type=float, default=1.0,
                        help='Spike threshold for neurons (membrane potential - spike_threshold)')
    parser.add_argument('--soft_reset', action='store_true', default=False,
                        help='Use soft reset (subtract threshold after spike) instead of hard reset to zero')

    # Data parameters
    parser.add_argument('--letters', type=str, nargs='+',
                        default=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
                                 'N', 'O', 'P', 'Q', 'R', 'S', 'Space', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z'],
                        help='List of letters to use for classification')
    parser.add_argument('--encoding_type', type=str, choices=['mechanoreceptor', 'sigma-delta'], default='mechanoreceptor',
                        help='Input encoding type: "mechanoreceptor" (FA-I/SA-II) or "sigma-delta".')
    parser.add_argument('--threshold', type=int, default=2, choices=[1, 2, 5, 10],
                        help='Threshold for event encoding (used only for sigma-delta encoding; ignored for mechanoreceptor encoding).')
    parser.add_argument('--time_bin_size', type=int, default=1,
                        help='Time bin size in milliseconds')

    # Model options
    parser.add_argument('--synapse', action='store_true', default=False,
                        help='Enable synaptic dynamics (default: disabled)')
    parser.add_argument('--linear_decay', action='store_true', default=False,
                        help='Use linear decay instead of exponential')
    parser.add_argument('--quantize_weights', type=normalize_quantization_bits,
                        nargs='?', const=8, default=None, metavar='BITS',
                        help='Symmetric weight quantization (1-64 bits; 1 is binary). '
                             'Default: None (disabled); bare flag means 8. '
                             'Use None to disable when resuming.')
    parser.add_argument('--validation-samples', action='store_true', default=False,
                        help='Opt-in per-sample validation scores and diagnostics')
    parser.add_argument('--gradient-sample-interval', type=int, default=0,
                        help='Opt-in first-batch BPTT component gradients at epoch 1, multiples of N, and final epoch; 0 disables')
    parser.add_argument('--weight-telemetry', action='store_true', default=False,
                        help='Opt-in epoch master/effective weight-change diagnostics')
    parser.add_argument('--train-eval-interval', '--train_eval_interval', dest='train_eval_interval',
                        type=int, default=5, help='Full training-set evaluation every N epochs; 0 disables it')
    parser.add_argument('--evaluation-metric', '--evaluation_metric', dest='evaluation_metric',
                        choices=['legacy_accuracy', 'expected_accuracy'], default='legacy_accuracy',
                        help='Accuracy used for evaluation and validation checkpoint selection')
    parser.add_argument('--random_tie_breaking', action='store_true', default=False,
                        help='Use random tie breaking for predictions')
    parser.add_argument('--dtype', type=str, default='float32',
                        choices=['float32', 'float64'],
                        help='Torch data type for computations')
    parser.add_argument('--log_level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='Logging level (overridden by --debug flag): DEBUG for diagnostics, INFO normal, WARNING/ERROR for minimal output')
    parser.add_argument('--resume-run-id', '--resume-training', '--resume_training',
                        dest='resume_run_id', type=str, default='',
                        help='Run ID for selected-model inference or warm-start training (fresh optimizer/RNG, not exact continuation). '
                        'When resuming, explicitly provided CLI arguments automatically override '
                        'loaded experiment parameters; aliases: --resume-training, --resume_training')
    parser.add_argument('--resume-model-name', type=str, default='',
                        help='Optional best_model filename to load within the run_id model folder')
    parser.add_argument('--inference-only', '--inference_only',
                        dest='inference_only', nargs='?', const=True, default=False, type=_str2bool,
                        help='Skip training and only run evaluation/plots using a resumed model (requires --resume-run-id). Supports forms like --inference-only, --inference_only=true, --inference_only=false')
    parser.add_argument('--save_artifacts_for', type=str, default='best',
                        choices=['all', 'best', 'none'],
                        help='Control saving of model-weight and trace artifacts: '
                             'all=save per repetition, best=save only globally best repetition, none=save neither')

    args = parser.parse_args(argv)

    option_to_dest = {}
    for action in parser._actions:
        for option in action.option_strings:
            option_to_dest[option] = action.dest

    explicit_cli_dests = set()
    parsed_argv = list(sys.argv[1:] if argv is None else argv)
    for token in parsed_argv:
        if not token.startswith("--"):
            continue
        opt = token.split("=", 1)[0]
        dest = option_to_dest.get(opt)
        if dest is not None:
            explicit_cli_dests.add(dest)

    # Compute derived parameters
    if args.encoding_type == 'mechanoreceptor':
        args.max_time = 3700
    else:
        args.max_time = 3501

    # Handle synapse flag inversion (command line uses --synapse to ENABLE, params dict stores as synapse)
    # synapse default is False (disabled), which matches the old no_synapse default of True (disabled)
    # Convert to the new naming convention

    # Convert to dict for backward compatibility
    args_dict = vars(args)
    args_dict['eprop_mode'] = _normalize_eprop_mode(args_dict['eprop_mode'])
    args_dict["_explicit_cli_dests"] = sorted(explicit_cli_dests)
    # Backward compatibility for legacy param names
    if 'weight_distribution' in args_dict:
        args_dict['threshold_noise_std'] = args_dict.pop('weight_distribution')
    # Warn if threshold is set with mechanoreceptor encoding
    if args_dict['encoding_type'] == 'mechanoreceptor' and 'threshold' in explicit_cli_dests:
        print("Warning: --threshold is ignored for mechanoreceptor encoding.")
    return args_dict


def _resolve_resume_paths(resume_run_id, params):
    model_dir = Path(params["model_path"]) / resume_run_id
    results_dir = Path(params["results_path"]) / resume_run_id

    if params.get("resume_model_name"):
        name = params["resume_model_name"]
        if Path(name).name != name or Path(name).suffix != ".pt":
            raise ValueError("Resume model must be a .pt filename inside the run folder")
        resume_from = model_dir / name
        if not resume_from.is_file():
            raise FileNotFoundError(f"Resume model not found: {resume_from}")
    else:
        candidates = sorted(model_dir.glob("best_model_*.pt"))
        if len(candidates) == 0:
            raise FileNotFoundError(f"No best_model_*.pt found in {model_dir}")
        if len(candidates) > 1:
            raise ValueError(f"Multiple selected models in {model_dir}; choose --resume-model-name explicitly")

        resume_from = candidates[0]

    resume_from = str(resume_from)
    resume_params_path = results_dir / "experiment_parameters.json"
    if not resume_params_path.is_file():
        raise FileNotFoundError(
            f"Resume parameters file not found: {resume_params_path}")
    return resume_from, str(resume_params_path)


def _resolve_refractory_params(params):
    """Resolve refractory period consistently from ms and timestep settings.

    Priority:
    1) If ref_per_timesteps is explicitly set, use it and derive ref_per_ms.
    2) Otherwise, derive ref_per_timesteps from ref_per_ms and time_bin_size.
    """
    time_bin_size_ms = float(params.get("time_bin_size", 1))
    if time_bin_size_ms <= 0.0:
        raise ValueError(
            f"time_bin_size must be > 0 ms, got {time_bin_size_ms}")

    explicit_cli_dests = set(params.get("_explicit_cli_dests", []))
    ref_steps_explicit = "ref_per_timesteps" in explicit_cli_dests
    ref_ms_explicit = "ref_per_ms" in explicit_cli_dests

    use_ref_steps = params.get("ref_per_timesteps") is not None
    if ref_ms_explicit and not ref_steps_explicit:
        # If ref_per_ms was explicitly provided on CLI (resume case),
        # derive timesteps from ms even if loaded params contain ref_per_timesteps.
        use_ref_steps = False

    if use_ref_steps:
        ref_steps = int(params["ref_per_timesteps"])
        if ref_steps <= 0:
            params["ref_per_timesteps"] = None
            params["ref_per_ms"] = 0.0
        else:
            params["ref_per_timesteps"] = ref_steps
            params["ref_per_ms"] = ref_steps * time_bin_size_ms
        return

    ref_ms = float(params.get("ref_per_ms", 3.0))
    if ref_ms <= 0.0:
        params["ref_per_timesteps"] = None
        params["ref_per_ms"] = 0.0
    else:
        ref_steps = max(1, int(math.ceil(ref_ms / time_bin_size_ms)))
        params["ref_per_timesteps"] = ref_steps
        params["ref_per_ms"] = ref_ms


def _format_timestep_count(n_steps):
    """Return human-readable timestep count with correct singular/plural wording."""
    step_count = int(n_steps)
    unit = "timestep" if step_count == 1 else "timesteps"
    return f"{step_count} {unit}"


def _prepare_layers_for_inference(resume_path, params):
    """Restore a validated versioned selected model, never a Python layer pickle."""
    return restore_model(load_model_checkpoint(resume_path), params)


class _ExcludeFileOnlyRecords(logging.Filter):
    """Keep records intended only for the logfile off the terminal."""

    def filter(self, record):
        training_active = getattr(
            logging.getLogger('braille_training'),
            '_training_active',
            False,
        )
        return not training_active and not getattr(record, 'file_only', False)


def setup_logger(log_dir, run_id, log_level='INFO'):
    """
    Configure logging to write to both console and file.

    Parameters
    ----------
    log_dir : str
        Directory where log file will be saved
    run_id : str
        Timestamp identifier for this run
    log_level : str, optional
        Logging level: 'DEBUG', 'INFO', 'WARNING', 'ERROR' (default: 'INFO')

    Returns
    -------
    logging.Logger
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger('braille_training')
    log_level_enum = getattr(logging, log_level.upper())
    logger.setLevel(log_level_enum)
    logger.propagate = False

    # Remove any existing handlers
    logger.handlers = []

    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s')
    console_formatter = logging.Formatter('%(message)s')

    # File handler - save to logs directory
    log_file = os.path.join(log_dir, f'training_log_{run_id}.txt')
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(log_level_enum)
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # Console handler - print to terminal
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level_enum)
    console_handler.setFormatter(console_formatter)
    console_handler.addFilter(_ExcludeFileOnlyRecords())
    logger.addHandler(console_handler)

    return logger


def _find_spiking_neuron(spike_traces: np.ndarray) -> tuple[int, int] | None:
    """Find one sample/neuron pair with at least one spike."""
    # spike_traces shape: [samples, timesteps, neurons]
    if spike_traces.size == 0:
        return None
    sample_spike_counts = np.sum(spike_traces, axis=(1, 2))
    sample_indices = np.where(sample_spike_counts > 0)[0]
    if sample_indices.size == 0:
        return None
    sample_idx = int(sample_indices[0])
    neuron_counts = np.sum(spike_traces[sample_idx], axis=0)
    neuron_idx = int(np.argmax(neuron_counts))
    if neuron_counts[neuron_idx] <= 0:
        return None
    return sample_idx, neuron_idx


def _plot_neuron_debug_diagnostic(
    *,
    layer_name: str,
    rep: int,
    sample_idx: int,
    neuron_idx: int,
    input_spikes: np.ndarray,
    syn_current: np.ndarray,
    membrane: np.ndarray,
    output_spikes: np.ndarray,
    params: dict,
    figname: str,
    max_input_channels: int = 24,
) -> None:
    """Plot single-neuron diagnostics using pre-recorded traces only."""
    timesteps = input_spikes.shape[0]
    dt_sec = float(params['time_bin_size']) * 0.001
    time_axis = np.arange(timesteps) * dt_sec

    channel_activity = np.sum(input_spikes, axis=0)
    active_channels = np.where(channel_activity > 0)[0]
    if active_channels.size == 0:
        selected_channels = np.array([0])
    elif active_channels.size <= max_input_channels:
        selected_channels = active_channels
    else:
        order = np.argsort(channel_activity[active_channels])[::-1]
        selected_channels = active_channels[order[:max_input_channels]]

    input_subset = input_spikes[:, selected_channels]
    spike_t, spike_ch = np.where(input_subset > 0)

    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)

    axes[0].scatter(time_axis[spike_t], selected_channels[spike_ch],
                    marker='|', s=18, c='k', linewidths=0.8)
    axes[0].set_ylabel('Input ID')
    axes[0].set_title(
        f'{layer_name} | rep {rep} | sample {sample_idx} | neuron {neuron_idx}')
    axes[0].set_yticks(selected_channels)
    axes[0].set_ylim(float(selected_channels.min()) - 0.5, float(selected_channels.max()) + 0.5)

    if params.get('synapse', False):
        axes[1].plot(time_axis, syn_current, color='tab:orange', linewidth=1.0)
        axes[1].set_title('Synaptic current')
    else:
        axes[1].plot(time_axis, np.zeros_like(time_axis),
                     color='tab:gray', linewidth=0.8)
        axes[1].set_title('Synaptic current (synapse disabled)')
    axes[1].set_ylabel('Current')

    axes[2].plot(time_axis, membrane, color='tab:blue', linewidth=1.0)
    axes[2].axhline(float(params.get('spike_threshold', 1.0)),
                    color='tab:red', linestyle='--', linewidth=0.8)
    axes[2].set_ylabel('Mem')
    axes[2].set_title('Membrane potential')

    out_spike_indices = np.where(output_spikes > 0)[0]
    if out_spike_indices.size > 0:
        axes[3].vlines(time_axis[out_spike_indices], 0.0, 1.0,
                       color='k', linewidth=0.9)
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].set_ylabel('Spikes')
    axes[3].set_title('Output spikes')
    axes[3].set_xlabel('Time [s]')

    fig.tight_layout()
    fig.savefig(f'{figname}.pdf')
    plt.close(fig)


def _save_debug_neuron_level_plots(
    *,
    rep: int,
    split_name: str,
    network_input: np.ndarray,
    spk_rec_hidden: np.ndarray,
    spk_rec_readout: np.ndarray,
    mem_rec_hidden: np.ndarray,
    mem_rec_readout: np.ndarray,
    syn_rec_hidden: np.ndarray,
    syn_rec_readout: np.ndarray,
    params: dict,
    figures_dir: str,
    logger: logging.Logger,
) -> None:
    """Create debug neuron plots from already-captured traces (no extra forward pass)."""
    hidden_pick = _find_spiking_neuron(spk_rec_hidden)
    if hidden_pick is not None:
        sample_idx, neuron_idx = hidden_pick
        _plot_neuron_debug_diagnostic(
            layer_name='Hidden layer',
            rep=rep,
            sample_idx=sample_idx,
            neuron_idx=neuron_idx,
            input_spikes=network_input[sample_idx],
            syn_current=syn_rec_hidden[sample_idx, :, neuron_idx],
            membrane=mem_rec_hidden[sample_idx, :, neuron_idx],
            output_spikes=spk_rec_hidden[sample_idx, :, neuron_idx],
            params=params,
            figname=os.path.join(
                figures_dir,
                f'debug_hidden_neuron_{split_name}_rep_{rep}_sample_{sample_idx}_n_{neuron_idx}',
            ),
        )
    else:
        logger.debug('No spiking hidden neuron found for debug neuron-level plot.')

    if params.get('eprop', False):
        logger.debug('Readout neuron-level spike plot skipped in e-prop mode (readout is membrane-softmax).')
        return

    readout_pick = _find_spiking_neuron(spk_rec_readout)
    if readout_pick is not None:
        sample_idx, neuron_idx = readout_pick
        _plot_neuron_debug_diagnostic(
            layer_name='Readout layer',
            rep=rep,
            sample_idx=sample_idx,
            neuron_idx=neuron_idx,
            input_spikes=spk_rec_hidden[sample_idx],
            syn_current=syn_rec_readout[sample_idx, :, neuron_idx],
            membrane=mem_rec_readout[sample_idx, :, neuron_idx],
            output_spikes=spk_rec_readout[sample_idx, :, neuron_idx],
            params=params,
            figname=os.path.join(
                figures_dir,
                f'debug_readout_neuron_{split_name}_rep_{rep}_sample_{sample_idx}_n_{neuron_idx}',
            ),
        )
    else:
        logger.debug('No spiking readout neuron found for debug neuron-level plot.')


def run_training(
    *,
    encoded_data_path: str | Path | None = None,
    parameter_overrides: Mapping[str, Any] | None = None,
    intermediate_result_callback: Callable[[AccuracyMetrics], None] | None = None,
    run_id: str | None = None,
    argv: Sequence[str] | None = (),
    split_seed: int | None = None,
    repetition_seeds: Sequence[int] | None = None,
    repetition_result_callback: Callable[[dict[str, Any]], None] | None = None,
) -> float:
    """Run one complete RSNN training/evaluation job.

    This function is import-safe and suitable for an NNI trial process.

    Parameters
    ----------
    encoded_data_path:
        Trial-specific encoded pickle produced by the encoding stage. When None,
        the legacy filename is derived from the training parameters.
    parameter_overrides:
        Fixed training settings supplied programmatically. NNI encoding parameters
        should normally not be included here.
    intermediate_result_callback:
        Optional callback invoked during training whenever validation accuracy
        selects a new best model. The dictionary contains validation as
        ``default`` plus explicit validation and training accuracy. Test
        accuracy is deliberately excluded from optimization reporting.
    run_id:
        Optional unique artifact-directory name. NNI callers should pass a value
        derived from nni.get_trial_id(). Otherwise a timestamp with microseconds
        and the process ID is generated automatically.
    argv:
        CLI arguments to parse. The default empty tuple prevents importing callers'
        command-line arguments. Pass None only for standalone CLI execution.
    split_seed:
        Optional independent fixed seed for the dataset partition.
    repetition_seeds:
        Explicit initialization/training seeds, one per repetition. Enables
        strict HPO checks: validation is required and failed repetitions fail
        the whole job rather than being silently omitted.
    repetition_result_callback:
        Receives completed-repetition metrics for aggregation outside this
        function. Test accuracy is for local diagnostics only.

    Returns
    -------
    float
        Best evaluation accuracy across successful repetitions.
    """
    # Configure the allocator only when training, not when importing CLI helpers.
    os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
    torch.cuda.empty_cache()

    ##############################################################################
    # CONFIGURATION SETUP
    ##############################################################################

    # Parse command-line arguments only when argv is None.
    # NNI callers normally pass argv=[] and parameter_overrides.
    cli_params = parse_arguments(argv)
    params = dict(cli_params)

    if params.get("resume_run_id"):
        try:
            resume_from, resume_params_path = _resolve_resume_paths(
                params["resume_run_id"], params)
        except Exception as exc:
            print(f"Failed to resolve resume paths: {exc}")
            raise RuntimeError("Training setup failed; see the preceding error message.")

        print(f"Resume run_id: {params['resume_run_id']}")
        print(f"Resume model path: {resume_from}")
        print(f"Resume params path: {resume_params_path}")

        try:
            with open(resume_params_path, "r") as handle:
                loaded_params = json.load(handle)
        except Exception as exc:
            print(f"Failed to load resume params: {exc}")
            raise RuntimeError("Training setup failed; see the preceding error message.")

        print("Overriding CLI parameters with loaded experiment parameters.")
        print(json.dumps(loaded_params, indent=2, sort_keys=True))

        merged_params = dict(cli_params)
        merged_params.update(loaded_params)

        # Always preserve current CLI control flags for this invocation
        merged_params["resume_run_id"] = cli_params.get("resume_run_id", "")
        merged_params["resume_model_name"] = cli_params.get(
            "resume_model_name", "")
        merged_params["inference_only"] = cli_params.get("inference_only", False)
        # Observational flags are per invocation, not saved model configuration.
        merged_params["gradient_sample_interval"] = cli_params.get("gradient_sample_interval", 0)
        merged_params["validation_samples"] = cli_params.get("validation_samples", False)
        merged_params["_explicit_cli_dests"] = cli_params.get(
            "_explicit_cli_dests", [])

        legacy_map = {
            "use_cuda": "cuda",
            "use_seed": "seed",
            "use_validation": "validation",
            "use_eprop": "eprop",
            "use_linear_decay": "linear_decay",
            "use_soft_reset": "soft_reset",
            "use_mechanoreceptor_encoding": "mechanoreceptor_encoding",
            "use_random_tie_breaking": "random_tie_breaking",
            "use_weight_quantization": "quantize_weights",
            "no_synapse": "synapse",
            "weight_distribution": "threshold_noise_std",
        }
        # Compatibility: map mechanoreceptor_encoding to encoding_type if needed
        if "mechanoreceptor_encoding" in params and "encoding_type" not in params:
            params["encoding_type"] = "mechanoreceptor" if params["mechanoreceptor_encoding"] else "sigma-delta"
            print("[Compatibility] Mapped legacy 'mechanoreceptor_encoding' to 'encoding_type':", params["encoding_type"])
        for legacy_key, current_key in legacy_map.items():
            if legacy_key in merged_params and current_key not in loaded_params:
                if legacy_key == "no_synapse":
                    merged_params[current_key] = not bool(
                        merged_params[legacy_key])
                else:
                    merged_params[current_key] = merged_params[legacy_key]

        params = merged_params
        params["eprop_mode"] = _normalize_eprop_mode(
            params.get("eprop_mode", cli_params.get("eprop_mode", "frenkel"))
        )
        params["resume_from"] = resume_from
        params["resume_params"] = resume_params_path

        auto_override_exclusions = {
            "resume_run_id", "resume_model_name", "inference_only", "_explicit_cli_dests"
        }
        explicit_override_keys = [
            key for key in cli_params.get("_explicit_cli_dests", [])
            if key not in auto_override_exclusions
        ]

        if explicit_override_keys:
            print("Applying explicit CLI overrides while resuming:")
            for key in explicit_override_keys:
                if key not in cli_params:
                    continue
                params[key] = cli_params[key]
                if key == "eprop_mode":
                    params[key] = _normalize_eprop_mode(params[key])
                print(f"  - {key}: {params[key]}")

    if parameter_overrides:
        unknown_keys = set(parameter_overrides) - set(params)
        if unknown_keys:
            raise ValueError(
                "Unknown training parameter override(s): "
                + ", ".join(sorted(unknown_keys))
            )
        params.update(dict(parameter_overrides))

    if split_seed is not None:
        params['split_seed'] = split_seed
    if repetition_seeds is not None:
        seeds = list(repetition_seeds)
        if len(seeds) != params['repetitions'] or not seeds or len(set(seeds)) != len(seeds):
            raise ValueError('Provide one distinct training seed per repetition.')
        if not params['validation'] or split_seed is None:
            raise ValueError('Controlled HPO repetitions require validation and a fixed split seed.')
        if params.get('inference_only') or params.get('resume_run_id'):
            raise ValueError('Controlled HPO repetitions must start from fresh weights.')
        params['repetition_seeds'] = seeds
        params['strict_training'] = True

    if params.get('inference_only', False) and not params.get("resume_run_id"):
        print("--inference-only requires --resume-run-id to load an existing model.")
        raise RuntimeError("Invalid training configuration; see the preceding error message.")

    # Validate observational configuration before any run allocation.
    from utils.gradient_telemetry import validate_gradient_interval
    validate_gradient_interval(params)
    from utils.validation_samples import validate_sample_configuration, validation_sample_writer
    validate_sample_configuration(params)

    # Resolve refractory settings after all parameter merging/overrides
    _resolve_refractory_params(params)

    # If --debug flag is set, automatically use DEBUG log level
    if params.get('debug', False):
        params['log_level'] = 'DEBUG'

    # Configure letter set for classification
    letters = params['letters']
    all_letters = (len(letters) == 27)  # True if using complete alphabet + space

    # Configure PyTorch data type for all tensors
    dtype_map = {
        'float16': torch.float16,
        'float32': torch.float32,
        'float64': torch.float64
    }
    params['dtype_torch'] = dtype_map[params['dtype']]
    require_precision(params, training=not params.get('inference_only', False))
    params['numerical_integrity_policy'] = INTEGRITY_POLICY
    torch.set_default_dtype(params['dtype_torch'])

    ##############################################################################
    # VISUALIZATION AND OUTPUT CONFIGURATION
    ##############################################################################

    # Control how many network activity plots to generate
    NB_BATCHES_TO_PLOT = 1  # Number of batches to visualize
    NB_TRIALS_TO_PLOT = 1   # Number of trials per batch to visualize

    # Allocate independent artifact directories for each experiment.
    run_id, figures_dir, models_dir, results_dir, logs_dir = create_run_directories(
        params, run_id=run_id
    )

    # Initialize logger (must be done after logs_dir is created)
    logger = setup_logger(logs_dir, run_id, params['log_level'])

    # Fail before dataset loading or training if an e-prop configuration uses a
    # decay rule that its multiplicative eligibility recursions do not support.
    _validate_eprop_decay_mode(params, log_success=True)
    logger.info(f"="*80)
    logger.info(f"Braille Reading RSNN Training - Run ID: {run_id}")
    logger.info(f"="*80)
    logger.info(
        f"Log file: {os.path.join(logs_dir, f'training_log_{run_id}.txt')}")
    logger.info(f"Log level: {params['log_level']}")
    logger.info(f"Using letters: {', '.join(letters)}")
    logger.info(f"Using torch dtype: {params['dtype']}")
    time_bin_size_ms = float(params['time_bin_size'])
    logger.info(
        f"Time bin size: {time_bin_size_ms:g} ms ({time_bin_size_ms * 0.001:g} s)")
    if params['ref_per_timesteps'] is None:
        logger.info("Refractory period: disabled (0.0 ms, 0 timesteps)")
    else:
        effective_ref_ms = params['ref_per_timesteps'] * time_bin_size_ms
        ref_steps_text = _format_timestep_count(params['ref_per_timesteps'])
        logger.info(
            f"Refractory period configured: {params['ref_per_ms']:g} ms")
        logger.info(
            f"Refractory period resolved: {ref_steps_text} ({effective_ref_ms:g} ms effective)")
    logger.info(f"Logs directory: {logs_dir}")
    logger.info(f"Results directory: {results_dir}")
    logger.info(f"Figures directory: {figures_dir}")
    logger.info(f"Models directory: {models_dir}")

    if params.get('resume_run_id') and params.get('inference_only', False):
        run_mode = 'Resume + Inference Only'
    elif params.get('resume_run_id'):
        run_mode = 'Resume + Training'
    else:
        run_mode = 'Fresh Training'

    logger.info(f"Run mode: {run_mode}")
    logger.info(f"Inference only: {params.get('inference_only', False)}")
    if params.get('resume_run_id'):
        logger.info(f"Resume run ID: {params['resume_run_id']}")
    if params.get("resume_params"):
        logger.info(f"Resume parameters: {params['resume_params']}")
    if params.get("resume_from"):
        logger.info(f"Resume model: {params['resume_from']}")


    ##############################################################################
    # DEVICE CONFIGURATION
    ##############################################################################

    # Select computation device (GPU if available and requested, otherwise CPU)
    if params["cuda"] and torch.cuda.is_available():
        params['device'] = torch.device("cuda:0")
        logger.info("Using CUDA for computation.")
    elif params["cuda"] and not torch.cuda.is_available():
        if repetition_seeds is not None:
            raise RuntimeError('GPU HPO trial has no CUDA device; refusing CPU fallback.')
        params['device'] = torch.device("cpu")
        logger.warning("CUDA requested but not available. Falling back to CPU computation. "
                       "Training will be significantly slower.")
    else:
        params['device'] = torch.device("cpu")
        logger.info("Using CPU for computation.")

    ##############################################################################
    # WEIGHT QUANTIZATION SETUP (Optional)
    ##############################################################################

    # Configure the shared symmetric quantizer after CLI/resume/NNI merging.
    configure_weight_quantization(params, logger)

    ##############################################################################
    # RANDOM SEED CONFIGURATION (For Reproducibility)
    ##############################################################################

    # Set random seeds for reproducible experiments
    if params["seed"] is not None:
        seed = int(params["seed"])
        os.environ['PYTHONHASHSEED'] = str(seed % 2**32)
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        logger.info(f"Seed set to {seed}")
    else:
        logger.info("Shuffle data randomly")

    # Capture the revision that actually executes training, not the exporter.
    capture_runtime_provenance(params)
    params['run_id'] = run_id
    # Save experiment parameters to JSON for reproducibility
    params['rng_run_seed'] = run_seed(params)
    params['rng_policy'] = RNG_VERSION
    params_to_save = params.copy()
    # Convert non-serializable objects to string representations
    params_to_save['device'] = str(params['device'])
    params_to_save['dtype_torch'] = str(params['dtype_torch'])
    params_to_save.pop('_explicit_cli_dests', None)
    params_to_save['run_id'] = run_id
    params_to_save['timestamp'] = datetime.now().isoformat()

    params_file = os.path.join(results_dir, 'experiment_parameters.json')
    try:
        save_json_record(params_file, params_to_save)
        logger.info(f"Parameters saved to {params_file}")
    except Exception as e:
        logger.error(f"Failed to save parameters to {params_file}: {str(e)}")
        record_failure(results_dir, 0, "persistence", e)
        raise

    ##############################################################################
    # DATA FILE CONFIGURATION
    ##############################################################################

    # Use a trial-specific encoded file when provided by the NNI backbone.
    if encoded_data_path is not None and params.get('encoded_file') is not None:
        if Path(encoded_data_path).expanduser().resolve() != Path(params['encoded_file']).expanduser().resolve():
            raise ValueError('Conflicting explicit encoded dataset paths')
    if encoded_data_path is None:
        encoded_data_path = params.get('encoded_file')
    if encoded_data_path is not None:
        encoded_path = Path(encoded_data_path).expanduser().resolve()
        if not encoded_path.is_file():
            raise FileNotFoundError(f"Encoded data file not found: {encoded_path}")
        file_name = str(encoded_path)
    else:
        file_dir_data = params['input_data_path']
        if params["encoding_type"] == 'mechanoreceptor':
            file_name = os.path.join(file_dir_data, 'mechanoreceptor_encoded.pkl')
        else:
            file_type = 'data_braille_letters_100Hz_th'
            file_thr = str(params["threshold"])
            file_name = os.path.join(file_dir_data, file_type + file_thr + '.pkl')

    logger.info(f"Encoded input file: {file_name}")

    """
    Main training pipeline execution.

    This block orchestrates the complete training workflow:
    1. For each repetition:
       a. Load and preprocess tactile sensor data
       b. Build and train the SRNN (using either e-prop or BPTT)
       c. Evaluate on validation/test set and compute confusion matrix
       d. Save model weights and training metrics
       e. Generate visualizations (learning curves, confusion matrix, network activity)
    2. After all repetitions complete, generate aggregate performance plots

    Data flow:
    - Raw braille letter data (mechanoreceptor or sigma-delta encoded)
    - Pre-processed into train/test splits (with optional validation set)
    - Fed through SRNN in batches
    - Predictions compared to labels
    - Metrics and plots saved to timestamped results directory

    Output artifacts:
    - Trained model weights: models/<timestamp>/best_model_*.pt
    - Metrics and loss curves: results/<timestamp>/*.npz
    - Visualizations: figures/<timestamp>/*.png
    - Experiment configuration: results/<timestamp>/experiment_parameters.json
    """
    ##########################################################################
    # MAIN TRAINING PIPELINE
    ##########################################################################

    # Display learning algorithm configuration
    logger.info(f"\n{'='*60}")
    logger.info(
        f"Training with: {'e-prop' if params['eprop'] else 'BPTT (Backpropagation Through Time)'}")
    if params['eprop']:
        logger.info(f"E-prop mode: {params.get('eprop_mode', 'frenkel')}")
    logger.info(f"Artifact saving mode (weights + traces): {params.get('save_artifacts_for', 'best')}")
    logger.info(f"{'='*60}\n")

    # Generate descriptive string for output files based on letter set
    if all_letters:
        str_letters = 'all_letters'
    else:
        str_letters = '_'.join(letters)

    nb_hidden = params['nb_hidden']

    loss_hist_repetition = []
    accs_hist_repetition = []
    selection_acc_repetition = []
    train_acc_repetition = []
    test_acc_repetition = []
    best_selection_acc: float | None = None
    best_test_acc: float | None = None
    best_repetition: int | None = None
    best_checkpoint = None
    best_trace_params = None
    best_layers_for_traces: list | None = None
    best_ds_train: TensorDataset | None = None
    best_ds_test: TensorDataset | None = None
    best_initial_weights: dict[str, np.ndarray] | None = None
    best_acc_train_hist: np.ndarray | None = None
    best_acc_selection_hist: np.ndarray | None = None
    best_loss_train_hist: np.ndarray | None = None

    save_artifacts_mode = params.get('save_artifacts_for', 'best')

    def _report_model(
        validation_accuracy: float,
        training_accuracy: float,
    ) -> None:
        if intermediate_result_callback is None or not params["validation"]:
            return

        intermediate_result_callback(make_accuracy_metrics(
            validation_accuracy=validation_accuracy,
            training_accuracy=training_accuracy,
        ))

    def _save_weight_artifacts(
        rep: int,
        layers_to_save: list,
        initial_weights_to_save: dict[str, np.ndarray] | None,
        checkpoint,
    ) -> None:
        if params.get('inference_only', False):
            return
        try:
            if initial_weights_to_save is None or checkpoint is None:
                raise ValueError("Selected model or initial weights are missing.")
            if checkpoint.metadata["repetition"] != rep:
                raise ValueError("Checkpoint repetition mismatch")
            save_weight_export(
                os.path.join(models_dir, f'initial_weights_{nb_hidden}_neurons_{str_letters}_rep_{rep}.npz'),
                initial_weights_to_save)
            from utils.train_snn import save_weights
            best_model_weights = save_weights(
                layers_to_save, quantize_weights=checkpoint.metadata["config"]["quantize_weights"])
            save_weight_export(
                os.path.join(models_dir, f'best_model_weights_{nb_hidden}_neurons_{str_letters}_rep_{rep}.npz'),
                best_model_weights)
            config = dict(checkpoint.metadata["config"], dtype_torch=layers_to_save[0].dtype,
                          split_fingerprint=checkpoint.metadata["split_fingerprint"])
            save_connectivity(
                os.path.join(models_dir, f'best_model_connectivity_{nb_hidden}_neurons_{str_letters}_rep_{rep}.npz'),
                layers_to_save, config, rep)
            # Publish the authoritative master checkpoint last. NPZ files are exports.
            save_model_checkpoint(
                os.path.join(models_dir, f'best_model_{nb_hidden}_neurons_{str_letters}_rep_{rep}.pt'),
                checkpoint)
        except Exception as e:
            logger.error(f"Failed to save weight artifacts (rep {rep}): {e}")
            record_failure(results_dir, rep-1, "persistence", e)
            raise

    def _save_trace_artifacts(
        rep: int,
        test_acc_value: float,
        layers_to_save: list,
        ds_train_local: TensorDataset,
        ds_test_local: TensorDataset,
        acc_train_hist_local: np.ndarray | None,
        acc_selection_hist_local: np.ndarray | None,
        loss_train_hist_local: np.ndarray | None,
        trace_params: dict,
    ) -> None:
        # The selected repetition owns its seed, split, maps and scientific metadata.
        params = trace_params
        try:
            records = {}
            metadata = {}
            for split, dataset in (("train", ds_train_local), ("test", ds_test_local)):
                records[split], metadata[split] = capture_classification(
                    dataset, layers_to_save, evaluation_params(params, "trace_"+split))
            arrays = {}
            for split, batches in records.items():
                for key, values in batches.items():
                    name = split+"_"+key if key.startswith("network_input") else key+"_"+split
                    arrays[name] = np.concatenate(values, axis=0)
            from hashlib import sha256
            master_hashes = {key: sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                             for key, value in zip(("rec_ff_weights","rec_rec_weights","out_weights"),
                                (layers_to_save[0].ff_weights,layers_to_save[0].rec_weights,layers_to_save[1].ff_weights))}
            trace_meta = dict(schema="rsnn-trace-v2", run_id=run_id, repetition=rep,
                              dataset_identifier=params["dataset_identifier"],
                              preprocessing_identifier=params["preprocessing_identifier"],
                              preprocessing=params["preprocessing"],
                              split_fingerprint=params["split_fingerprint"],
                              split_seed=params["split_seed"],
                              master_sha256=master_hashes,
                              allow_autapses=params.get('allow_autapses', False),
                              readout_kind=metadata["test"]["readout_kind"],
                              time_step=params["time_step"], ref_per_timesteps=params["ref_per_timesteps"],
                              tau_mem=params["tau_mem"], tau_mem_rec=params["tau_mem_rec"],
                              summary_test_purpose="test_final", summary_test_accuracy=float(test_acc_value),
                              summary_test_realization_id=f"{run_id}:rep:{rep}:test_final",
                              traces=metadata)
            results_trace_file = os.path.join(
                results_dir, f"best_model_traces_{nb_hidden}_neurons_{str_letters}_rep_{rep}.npz")
            arrays.update(
                trace_schema_version=np.array(2), metadata_json=np.array(json.dumps(trace_meta, sort_keys=True, allow_nan=False)),
                run_id=run_id, record_mode=save_artifacts_mode, repetition=rep,
                readout_kind=trace_meta["readout_kind"],
                summary_test_accuracy=float(test_acc_value),
                eval_acc=metadata["test"]["accuracy"],
                train_acc=metadata["train"]["accuracy"], test_acc=metadata["test"]["accuracy"],
                train_accuracy_expected=metadata["train"]["accuracy_expected"],
                train_accuracy_discrete=metadata["train"]["accuracy_discrete"],
                test_accuracy_expected=metadata["test"]["accuracy_expected"],
                test_accuracy_discrete=metadata["test"]["accuracy_discrete"],
                acc_train=acc_train_hist_local if acc_train_hist_local is not None else np.array([]),
                acc_selection=acc_selection_hist_local if params["validation"] and acc_selection_hist_local is not None else np.array([]),
                acc_validation=acc_selection_hist_local if params["validation"] and acc_selection_hist_local is not None else np.array([]),
                acc_test=np.array([]),
                loss_train=loss_train_hist_local if loss_train_hist_local is not None else np.array([]),
            )
            _atomic_publish(results_trace_file, lambda f: np.savez_compressed(f, **arrays))
            logger.info("Saved aligned train/test diagnostic realizations for repetition %d to %s", rep, results_trace_file)

            for split, batches in records.items():
                hidden_batches = batches["spk_rec_hidden"]
                n_batches = len(hidden_batches)
                batch_selection = (range(n_batches) if NB_BATCHES_TO_PLOT >= n_batches else
                                   np.random.choice(n_batches, NB_BATCHES_TO_PLOT, replace=False))
                for batch_idx in batch_selection:
                    hidden = hidden_batches[batch_idx]
                    trial_selection = (range(len(hidden)) if NB_TRIALS_TO_PLOT >= len(hidden) else
                                       np.random.choice(len(hidden), NB_TRIALS_TO_PLOT, replace=False))
                    for trial_idx in trial_selection:
                        spr_recs = [hidden[trial_idx]]
                        layer_names = ["Hidden layer"]
                        if not params["eprop"]:
                            spr_recs.append(batches["spk_rec_readout"][batch_idx][trial_idx])
                            layer_names.append("Readout layer")
                        plot_network_activity(spr_recs=spr_recs, layer_names=layer_names, params=params,
                            figname=os.path.join(figures_dir,
                                f"best_model_{nb_hidden}_neurons_{str_letters}_network_activity_{split}_batch_{batch_idx}_trial_{trial_idx}_rep_{rep}"))

            if params.get("debug", False):
                _save_debug_neuron_level_plots(
                    rep=rep, split_name="test", network_input=arrays["test_network_input"],
                    spk_rec_hidden=arrays["spk_rec_hidden_test"],
                    spk_rec_readout=arrays.get("spk_rec_readout_test"),
                    mem_rec_hidden=arrays["mem_rec_hidden_test"],
                    mem_rec_readout=arrays["mem_rec_readout_test"],
                    syn_rec_hidden=arrays["syn_rec_hidden_test"],
                    syn_rec_readout=arrays["syn_rec_readout_test"],
                    params=params, figures_dir=figures_dir, logger=logger)
        except Exception as e:
            logger.error("Failed to save detailed traces for repetition %d: %s", rep, e)
            record_failure(results_dir, rep-1, "trace", e)
            raise

    resume_weights = None
    inference_layers = None
    source_checkpoint = None
    if params.get("resume_from"):
        try:
            require_source_success(Path(params["resume_params"]).parent)
            source_checkpoint = load_model_checkpoint(params["resume_from"])
            params["split_seed"] = source_split_seed(
                source_checkpoint, params.get("split_seed"), explicit=("split_seed" in params.get("_explicit_cli_dests", []) or split_seed is not None))
            write_import_manifest(Path(results_dir) / "model_import.json", source_checkpoint,
                                  params["resume_from"], "inference" if params.get("inference_only") else "warm-start")
        except Exception as e:
            record_failure(results_dir, 0, "persistence", e)
            raise
        logger.info("Selected-model import: inference restoration or fresh optimizer/RNG warm start; not exact continuation.")

    rng_run_seed = params['rng_run_seed']
    configured_split_seed = params.get("split_seed")
    for repetition in range(params['repetitions']):
        repetition_started = time.perf_counter()
        repetition_started_at = utc_now()
        begin_repetition(params, rng_run_seed, repetition, split_seed=configured_split_seed,
                         explicit_seed=seeds[repetition] if repetition_seeds is not None else None)
        if repetition_seeds is not None:
            # Retain external callback/global seed compatibility. The actual
            # initialization, sampler, noise and metrics use private streams.
            rep_seed = seeds[repetition]
            random.seed(rep_seed)
            np.random.seed(rep_seed % 2**32)
            torch.manual_seed(rep_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(rep_seed)
            logger.info('Repetition training seed: %d; fixed split seed: %d', rep_seed, split_seed)
        else:
            logger.info('Realized repetition RNG seed: %d; split seed: %d',
                        params['repetition_seed'], params['split_seed'])
        logger.info(
            f"\n{'#'*20} Starting repetition {repetition + 1} of {params['repetitions']} {'#'*20}\n")

        ##########################################################################
        # DATA LOADING AND PREPROCESSING
        ##########################################################################

        # Load and preprocess tactile sensor data
        # This also computes and stores in params:
        #   - 'data_steps': Number of simulation timesteps
        #   - 'time_step': Duration of each simulation timestep (seconds)
        #   - 'delayed_output': Optional parameter for e-prop (final timesteps used for gradient computation)
        try:
            ds_train, ds_validation, ds_test, labels = load_and_extract(
                params=params, file_name=file_name, letter_written=letters)
        except Exception as e:
            logger.error(f"Failed to load data from {file_name}: {str(e)}")
            record_failure(results_dir, repetition, "data", e)
            raise

        try:
            write_data_manifest(params, results_dir, repetition)
        except Exception as e:
            record_failure(results_dir, repetition, "persistence", e)
            raise
        if source_checkpoint is not None:
            try:
                require_compatible(source_checkpoint, params)
                if params.get("inference_only", False):
                    inference_layers = restore_model(source_checkpoint, params)
                else:
                    resume_weights = source_checkpoint
            except Exception as e:
                record_failure(results_dir, repetition, "persistence", e)
                raise

        dataset_steps = None
        if len(ds_train) > 0:
            dataset_steps = int(ds_train.tensors[0].shape[1])
        elif len(ds_test) > 0:
            dataset_steps = int(ds_test.tensors[0].shape[1])
        elif params["validation"] and ds_validation is not None and len(ds_validation) > 0:
            dataset_steps = int(ds_validation.tensors[0].shape[1])

        if dataset_steps is None or params.get("data_steps") != dataset_steps:
            error = ValueError("Missing or contradictory realized simulation length")
            record_failure(results_dir, repetition, "data", error)
            raise error

        # Clear GPU cache before training
        torch.cuda.empty_cache()

        ##########################################################################
        # DATASET INFORMATION
        ##########################################################################

        # Print comprehensive dataset statistics
        logger.info("Number of training samples %i." % len(ds_train))
        if params["validation"]:
            logger.info("Number of validation samples %i." %
                        len(ds_validation))
        logger.info("Number of testing samples %i." % len(ds_test))
        logger.info("Number of output classes %i." % len(np.unique(labels)))
        logger.info("Number of input features %i." % params["nb_inputs"])
        logger.info("Number of hidden neurons %i." % nb_hidden)
        logger.info("Simulation time step %.3f ms (%.6f s)." %
                    (params["time_step"] * 1000.0, params["time_step"]))
        logger.info(
            "Simulation timesteps (derived from prepared dataset): %i." % params["data_steps"])
        logger.info("Delayed output %s" % params["delayed_output"])

        expected_time_step_s = float(params["time_bin_size"]) * 0.001
        if not np.isclose(params["time_step"], expected_time_step_s):
            logger.warning(
                f"Inconsistent timestep conversion: time_step={params['time_step']:.6f}s "
                f"but expected time_bin_size*0.001={expected_time_step_s:.6f}s")

        # Warn if dataset is very small
        if len(ds_train) < params['batch_size']:
            logger.warning(f"Training set size ({len(ds_train)}) is smaller than batch size ({params['batch_size']}). "
                           "This may cause training issues.")
        if len(ds_test) < 10:
            logger.warning(f"Test set size ({len(ds_test)}) is very small. "
                           "Results may not be statistically significant.")
        if not params["synapse"]:
            logger.info(f"No synaptic dynamics.")
        if params["lower_bound"] is not None:
            logger.info(f"Clamp membrane voltage to: {params['lower_bound']}.")
        if params["linear_decay"]:
            logger.info(f"Use linear decay.")
        else:
            logger.info(f"Use exponential decay.")
        if params["ref_per_timesteps"]:
            ref_steps_text = _format_timestep_count(
                params['ref_per_timesteps'])
            logger.info(
                f"Refractory period set to {ref_steps_text} "
                f"({params['ref_per_ms']:g} ms target, "
                f"{params['ref_per_timesteps'] * float(params['time_bin_size']):g} ms effective).")
        else:
            logger.info("Refractory period disabled (0.0 ms, 0 timesteps).")
        total_duration_s = params["data_steps"] * params["time_step"]
        total_duration_ms = total_duration_s * 1000.0
        logger.info(
            "Simulation duration %.3f ms (%.6f s)." %
            (total_duration_ms, total_duration_s))
        logger.info("---------------------------\n")

        ##########################################################################
        # NETWORK TRAINING
        ##########################################################################

        # Build network architecture and train with specified algorithm
        # Canonical LIF e-prop derives its eligibility decays directly from
        # tau_mem_rec (hidden traces) and tau_mem (readout traces).
        loss_hist_epochs = []
        metric_history = {}
        accs_hist = [[], []]
        training_started = time.perf_counter()
        initial_weights: dict[str, np.ndarray] | None = None

        if params.get('inference_only', False):
            if inference_layers is None:
                logger.error(
                    "Inference-only mode requires a loaded resume model.")
                error = ValueError("Inference-only mode requires a compatible selected model.")
                record_failure(results_dir, repetition, "persistence", error)
                raise error
            best_layers = inference_layers
            logger.info(
                "Inference-only mode: skipping training and running evaluation only.")
        else:
            try:
                epoch_writer = epoch_jsonl_writer(
                    os.path.join(results_dir, f"epoch_metrics_rep_{repetition + 1:03d}.jsonl"),
                    params, repetition + 1, params['repetition_seed'])
                sample_kwargs = {}
                if params.get('validation_samples'):
                    sample_kwargs['validation_sample_callback'] = validation_sample_writer(
                        os.path.join(results_dir, f'validation_samples_rep_{repetition + 1:03d}.jsonl'),
                        ds_validation, params, repetition + 1)
                loss_hist_epochs, accs_hist, best_layers, _eprop_decays, initial_weights = build_and_train(
                    params=params,
                    ds_train=ds_train,
                    ds_test=ds_test,
                    resume_weights=resume_weights,
                    ds_validation=ds_validation if params["validation"] else None,
                    metric_history=metric_history,
                    epoch_callback=epoch_writer,
                    **sample_kwargs,
                    model_callback=_report_model,
                )
            except Exception as e:
                logger.error(f"Training failed for repetition {repetition + 1}: {str(e)}")
                record_failure(results_dir, repetition, "training", e)
                raise

            write_rng_manifest(params, results_dir, repetition)
            loss_hist_repetition.append(loss_hist_epochs)
            accs_hist_repetition.append(accs_hist)

        ##########################################################################
        # MODEL EVALUATION
        ##########################################################################

        evaluation_started = time.perf_counter()
        # Validation selects epochs; without validation retain the final epoch.
        # Test is used only for evaluation of the selected model.
        try:
            train_acc, _, _ = compute_classification_accuracy(
                dataset=ds_train, layers=best_layers, params=evaluation_params(params, "train_final"))
            if params["validation"]:
                validation_acc, _, _ = compute_classification_accuracy(
                    dataset=ds_validation, layers=best_layers, params=evaluation_params(params, 'selection'))
                selection_acc = (
                    float(validation_acc)
                    if params.get('inference_only', False)
                    else float(np.max(accs_hist[1]))
                )
                selection_split = "validation"
            else:
                validation_acc = None
                selection_split = "training_final"
    
            test_diagnostics = {}
            test_acc, trues, preds = compute_classification_accuracy(
                dataset=ds_test, layers=best_layers, params=evaluation_params(params, 'test_final'),
                diagnostics=test_diagnostics)
            train_acc = float(train_acc)
            test_acc = float(test_acc)
        except Exception as e:
            record_failure(results_dir, repetition, 'evaluation', e)
            raise
        finalization_started = time.perf_counter()
        if validation_acc is None:
            # For artifact selection across repetitions, use training accuracy
            # of the final-epoch model, never test accuracy.
            selection_acc = train_acc

        if repetition_seeds is not None:
            if not loss_hist_epochs or not np.isfinite(loss_hist_epochs).all():
                raise RuntimeError('Non-finite or missing training loss in HPO repetition.')
            if sum(len(batch) for batch in trues) != len(ds_test) or sum(len(batch) for batch in preds) != len(ds_test):
                raise RuntimeError('Incomplete test evaluation in HPO repetition.')
            make_accuracy_metrics(validation_accuracy=selection_acc, training_accuracy=train_acc)
            if not math.isfinite(test_acc) or not 0 <= test_acc <= 1:
                raise RuntimeError('Invalid test accuracy in HPO repetition.')
        if repetition_result_callback is not None and params["validation"]:
            repetition_result_callback({
                'validation_accuracy': float(selection_acc),
                'training_accuracy': train_acc,
                'test_accuracy': test_acc,
                'training_loss': float(loss_hist_epochs[-1]),
                **repetition_metric_summary(params, metric_history, accs_hist[1], loss_hist_epochs),
                'test_accuracy_expected': test_diagnostics["accuracy_expected"],
                'test_accuracy_discrete': test_diagnostics["accuracy_discrete"],
            })
        selection_acc_repetition.append(selection_acc)
        train_acc_repetition.append(train_acc)
        test_acc_repetition.append(test_acc)
        if validation_acc is not None:
            logger.info(
                "Repetition %d selected-model metrics - training: %.2f%%, "
                "validation: %.2f%%, final test: %.2f%%",
                repetition + 1,
                train_acc * 100,
                float(validation_acc) * 100,
                test_acc * 100,
            )
        else:
            logger.info(
                "Repetition %d selected-model metrics - training: %.2f%%, "
                "test (final evaluation, no validation split): %.2f%%",
                repetition + 1,
                train_acc * 100,
                test_acc * 100,
            )

        selected_checkpoint = None
        if not params.get("inference_only", False) and save_artifacts_mode in ("all", "best"):
            try:
                selected_checkpoint = capture_model(best_layers, params, repetition + 1)
            except Exception as e:
                record_failure(results_dir, repetition, "persistence", e)
                raise
        if best_selection_acc is None or selection_acc > best_selection_acc:
            best_checkpoint = selected_checkpoint
            best_trace_params = deepcopy(params) if save_artifacts_mode == 'best' else None
            best_selection_acc = selection_acc
            best_test_acc = test_acc
            best_repetition = int(repetition + 1)
            best_layers_for_traces = best_layers
            best_ds_train = ds_train
            best_ds_test = ds_test
            best_initial_weights = {
                key: np.array(value, copy=True)
                for key, value in (initial_weights.items() if initial_weights is not None else [])
            } if not params.get('inference_only', False) else None
            best_acc_train_hist = np.array(accs_hist[0], copy=True)
            best_acc_selection_hist = np.array(accs_hist[1], copy=True)
            best_loss_train_hist = np.array(loss_hist_epochs, copy=True)
            logger.info(
                f"New best repetition so far: rep {repetition + 1} with "
                f"{selection_split} selection accuracy {selection_acc*100:.2f}%")

        # Warn if final accuracy is low
        num_classes = len(params['letters'])
        chance_level = 1.0 / num_classes
        if test_acc < (chance_level + 0.10):  # Less than 10% above chance
            if params.get('inference_only', False):
                logger.warning(
                    f"Final test accuracy ({test_acc*100:.2f}%) is near chance level ({chance_level*100:.2f}%).")
            else:
                logger.warning(f"Selected model test accuracy ({test_acc*100:.2f}%) is near chance level ({chance_level*100:.2f}%). "
                               f"Poor weight initialization or insufficient training.")

        ##########################################################################
        # SAVE RESULTS
        ##########################################################################

        if save_artifacts_mode == 'all':
            _save_weight_artifacts(
                rep=repetition + 1,
                layers_to_save=best_layers,
                initial_weights_to_save=initial_weights,
                checkpoint=selected_checkpoint,
            )

        # Results path for this repetition
        results_file = os.path.join(
            results_dir,
            f"braille_reading_rsnn_{nb_hidden}_neurons_{str_letters}_rep_{repetition+1}.npz")

        ##########################################################################
        # GENERATE VISUALIZATIONS
        ##########################################################################

        if not params.get('inference_only', False):
            # Plot training curves (loss and accuracy over epochs)
            plot_training_performance(
                path=os.path.join(
                    figures_dir, f"{nb_hidden}_neurons_{str_letters}_training_performance_rep_{repetition+1}"),
                acc_train=np.array(accs_hist[0]),
                acc_test=np.array(accs_hist[1]),
                loss_train=np.array(loss_hist_epochs),
                evaluation_label="Validation" if params["validation"] else "No validation")

        # Generate confusion matrix showing classification performance per letter
        plot_confusion_matrix(
            path=os.path.join(
                figures_dir, f"best_model_{nb_hidden}_neurons_{str_letters}_confusion_matrix_rep_{repetition+1}"),
            trues=trues,
            preds=preds,
            labels=letters)

        ##########################################################################
        # NETWORK ACTIVITY VISUALIZATION (Raster Plots)
        ##########################################################################

        # Save per-repetition metrics and predictions.
        # Detailed train/test trace recordings are exported once, for the best repetition only.
        try:
            trues_array = np.concatenate(trues, axis=0)
            preds_array = np.concatenate(preds, axis=0)
            network_input = ds_test.tensors[0].detach().cpu().numpy()
            network_input_labels = ds_test.tensors[1].detach().cpu().numpy()

            np.savez_compressed(results_file,
                                **history_metadata(params, metric_history, accs_hist[1]),
                                **metric_history,
                                acc_train=accs_hist[0],
                                acc_selection=accs_hist[1] if params["validation"] else np.array([]),
                                acc_validation=accs_hist[1] if params["validation"] else np.array([]),
                                acc_test=np.array([]),
                                loss_train=loss_hist_epochs,
                                validation_accuracy=(
                                    float(validation_acc)
                                    if validation_acc is not None else np.nan
                                ),
                                test_acc=test_acc,
                                test_accuracy=test_acc,
                                evaluation_realization_purpose="test_final",
                                evaluation_realization_id=f"{run_id}:rep:{repetition+1}:test_final",
                                test_accuracy_expected=test_diagnostics["accuracy_expected"],
                                test_accuracy_discrete=test_diagnostics["accuracy_discrete"],
                                selection_accuracy=selection_acc,
                                selection_split=selection_split,
                                val_acc=(
                                    float(validation_acc)
                                    if validation_acc is not None else np.nan
                                ),
                                trues=trues_array,
                                preds=preds_array,
                                repetition=repetition + 1,
                                nb_hidden=nb_hidden,
                                nb_epochs=params['epochs'],
                                learning_rate=params['learning_rate'],
                                batch_size=params['batch_size'],
                                letters=str_letters,
                                eprop=params['eprop'],
                                eprop_mode=params.get('eprop_mode', 'frenkel'),
                                run_id=run_id,
                                network_input=network_input,
                                network_input_labels=network_input_labels)

            logger.info(
                f"Per-repetition results saved to {results_file} "
                f"[input={network_input.shape}]")
        except Exception as e:
            logger.error(f"Failed to save results to {results_file}: {str(e)}")
            if repetition_seeds is not None:
                raise

        if save_artifacts_mode == 'all':
            _save_trace_artifacts(
                rep=repetition + 1,
                test_acc_value=test_acc,
                layers_to_save=best_layers,
                ds_train_local=ds_train,
                ds_test_local=ds_test,
                acc_train_hist_local=np.array(accs_hist[0], copy=True),
                acc_selection_hist_local=np.array(accs_hist[1], copy=True),
                loss_train_hist_local=np.array(loss_hist_epochs, copy=True),
                trace_params=params,
            )

        ##########################################################################
        # CLEANUP AND COMPLETION
        ##########################################################################

        # Free GPU memory
        torch.cuda.empty_cache()

        logger.info(f"\n{'='*60}")
        try:
            write_repetition_timing(
                results_dir, repetition+1, repetition_started_at, repetition_started,
                training_started-repetition_started, evaluation_started-training_started,
                finalization_started-evaluation_started, finalization_started,
                seed=params.get("repetition_seed"))
        except OSError as exc:
            logger.warning("Could not save repetition timing: %s", exc)
        logger.info(
            f"Repetition {repetition + 1}/{params['repetitions']} complete! Results saved to {results_file}")
        logger.info(f"{'='*60}")

    if save_artifacts_mode == 'best':
        if (
            best_layers_for_traces is not None
            and best_ds_train is not None
            and best_ds_test is not None
            and best_repetition is not None
            and best_selection_acc is not None
            and best_test_acc is not None
        ):
            if not params.get('inference_only', False):
                _save_weight_artifacts(
                    rep=best_repetition,
                    layers_to_save=best_layers_for_traces,
                    initial_weights_to_save=best_initial_weights,
                    checkpoint=best_checkpoint,
                )

            _save_trace_artifacts(
                rep=best_repetition,
                test_acc_value=best_test_acc,
                layers_to_save=best_layers_for_traces,
                ds_train_local=best_ds_train,
                ds_test_local=best_ds_test,
                acc_train_hist_local=best_acc_train_hist,
                acc_selection_hist_local=best_acc_selection_hist,
                loss_train_hist_local=best_loss_train_hist,
                trace_params=best_trace_params,
            )
        else:
            logger.warning(
                "No best repetition available for artifact saving mode 'best'.")

    # Plot training curves (loss and accuracy over epochs)
    if not params.get('inference_only', False):
        if len(accs_hist_repetition) == 0 or len(loss_hist_repetition) == 0:
            logger.warning(
                "No successful repetitions completed; skipping summary performance plot.")
        else:
            plot_training_performance_repetitive_runs(
                path=os.path.join(
                    figures_dir, f"{nb_hidden}_neurons_{str_letters}_training_performance_{params['repetitions']}_rep"),
                acc_train=[history[0] for history in accs_hist_repetition],
                acc_test=[history[1] for history in accs_hist_repetition],
                loss_train=loss_hist_repetition,
                evaluation_label="Validation" if params["validation"] else "No validation")

    ##########################################################################
    # FINAL PERFORMANCE REPORT
    ##########################################################################

    logger.info(f"\n\n{'='*80}")
    logger.info(f"FINAL PERFORMANCE REPORT")
    logger.info(f"{'='*80}\n")

    # Experiment configuration summary
    logger.info(f"Experiment Configuration:")
    logger.info(f"  Run ID: {run_id}")
    logger.info(
        f"  Learning Algorithm: {'e-prop' if params['eprop'] else 'BPTT'}")
    if params['eprop']:
        logger.info(f"  E-prop Mode: {params.get('eprop_mode', 'frenkel')}")
    logger.info(f"  Letters: {str_letters} ({len(params['letters'])} classes)")
    logger.info(f"  Hidden Neurons: {nb_hidden}")
    logger.info(f"  Training Epochs: {params['epochs']}")
    logger.info(f"  Batch Size: {params['batch_size']}")
    logger.info(f"  Learning Rate: {params['learning_rate']}")
    logger.info(f"  Device: {params['device']}")
    logger.info("")

    # Report metrics for the selected model, rather than unrelated final-epoch
    # or maximum test-history values.
    if selection_acc_repetition:
        selected_train = np.asarray(train_acc_repetition)
        selected_test = np.asarray(test_acc_repetition)
        selected_metric = np.asarray(selection_acc_repetition)
        logger.info(
            f"Selected-model Summary ({len(selection_acc_repetition)} successful repetitions):")
        logger.info(
            f"  Training: {np.mean(selected_train)*100:.2f}% ± {np.std(selected_train)*100:.2f}%")
        if params["validation"]:
            logger.info(
                f"  Validation (selection): {np.mean(selected_metric)*100:.2f}% ± "
                f"{np.std(selected_metric)*100:.2f}%")
            logger.info(
                f"  Test (final evaluation): {np.mean(selected_test)*100:.2f}% ± "
                f"{np.std(selected_test)*100:.2f}%")
        else:
            logger.info(
                f"  Test (final evaluation): {np.mean(selected_test)*100:.2f}% ± "
                f"{np.std(selected_test)*100:.2f}%")
            logger.warning(
                "  No validation split: final completed epoch retained; training "
                "accuracy selects artifacts across repetitions.")
        if loss_hist_repetition:
            final_losses = np.asarray([history[-1] for history in loss_hist_repetition])
            logger.info(
                f"  Training loss (final epoch): {np.mean(final_losses):.4f} ± "
                f"{np.std(final_losses):.4f}")
        num_classes = len(params['letters'])
        chance_level = 1.0 / num_classes
        logger.info(
            f"  Chance Level: {chance_level*100:.2f}% (1/{num_classes} classes)")
    else:
        logger.warning(f"  No successful repetitions to report.")
        logger.info(f"")

    # Output directories
    logger.info(f"Output Locations:")
    logger.info(f"  Results:  {results_dir}")
    logger.info(f"  Figures:  {figures_dir}")
    logger.info(f"  Models:   {models_dir}")
    logger.info(f"  Logs:     {logs_dir}")

    logger.info(f"\n{'='*80}")
    successful_repetitions = len(selection_acc_repetition)
    logger.info(
        f"ALL TRAINING COMPLETE - {params['repetitions']} repetitions requested, {successful_repetitions} successful")
    logger.info(f"{'='*80}\n")
    if not selection_acc_repetition:
        raise RuntimeError(
            "No training repetition completed successfully; no NNI metric is available."
        )

    if repetition_seeds is not None and successful_repetitions != len(seeds):
        raise RuntimeError('Not all requested HPO repetitions completed.')
    final_metric = float(max(selection_acc_repetition))
    logger.info(f"Returned optimization metric: {final_metric:.6f}")
    return final_metric



if __name__ == "__main__":
    accuracy = run_training(argv=None)
    print(f"Final evaluation accuracy: {accuracy:.6f}")
