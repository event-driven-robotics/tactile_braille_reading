"""load_experiment_data.py

Inspect and validate artifacts from a single Braille RSNN experiment run.

This script loads experiment outputs (metrics/spikes), model checkpoints, and
weight snapshots, then provides:
- normalized in-memory access to saved `.npz` results,
- restricted versioned model checkpoint inspection,
- initial vs final weight change statistics,
- histogram visualizations of weight distributions,
- lightweight structural health checks for key arrays/metadata.

Typical usage is interactive debugging/analysis of one experiment folder by editing
the constants near the top of this file (`experiment_id`, file names) and running
the script directly.
"""

import numpy as np
from typing import Any, Dict, List
import sys
from pathlib import Path
import matplotlib.pyplot as plt


PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


experiment_id = "20260115_0833_exploration/20260303_120143"

data_path = f"./results/{experiment_id}"
data_file_name = "braille_reading_rsnn_5_neurons_A_B_rep_1.npz"

model_path = f"./models/{experiment_id}"
model_file_name = "best_model_5_neurons_A_B_rep_1.pt"
initial_weights_file_name = "initial_weights_5_neurons_A_B_rep_1.npz"
best_model_weights_file_name = "best_model_weights_5_neurons_A_B_rep_1.npz"

def load_experiment_npz(npz_path: str) -> Dict[str, Any]:
    """Load experiment results from `.npz` and normalize key field types.

    Parameters
    ----------
    npz_path : str
        Path to the experiment `.npz` file.

    Returns
    -------
    Dict[str, Any]
        Dictionary of arrays and metadata. Known scalar metadata fields are cast
        to native Python types.

    Notes
    -----
    - Scalar metadata fields are cast to native Python types.
    - Label-like vectors are normalized to 1D to handle both legacy and new file formats.
    """
    scalar_casts: Dict[str, Any] = {
        "val_acc": float,
        "repetition": int,
        "nb_hidden": int,
        "nb_epochs": int,
        "learning_rate": float,
        "batch_size": int,
        "letters": str,
        "eprop": bool,
        "run_id": str,
    }

    unpacked: Dict[str, Any] = {}
    with np.load(npz_path, allow_pickle=True) as data:
        for key in data.files:
            value = data[key]

            if key in {"trues", "preds", "network_input_labels"}:
                if isinstance(value, np.ndarray) and value.dtype == object:
                    try:
                        value = np.concatenate(list(value), axis=0)
                    except Exception:
                        value = np.asarray(value).reshape(-1)
                else:
                    value = np.asarray(value).reshape(-1)

            if key in scalar_casts:
                unpacked[key] = scalar_casts[key](value)
            else:
                unpacked[key] = value

    return unpacked


def load_model_pt(model_pt_path: str, map_location: str = "cpu"):
    """Inspect verified master weights and metadata, not executable layer objects."""
    from utils.rsnn_checkpoint import load_model_checkpoint
    if str(map_location) != "cpu":
        raise ValueError("Checkpoint inspection is CPU-only")
    return load_model_checkpoint(model_pt_path)


def load_weights_npz(weights_npz_path: str) -> Dict[str, np.ndarray]:
    """Load weight arrays from a `.npz` file.

    Parameters
    ----------
    weights_npz_path : str
        Path to a weight archive file.

    Returns
    -------
    Dict[str, np.ndarray]
        Mapping from weight name to numpy array.
    """
    with np.load(weights_npz_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _weight_stats(array: np.ndarray) -> Dict[str, Any]:
    """Compute descriptive distribution statistics for one weight tensor.

    Parameters
    ----------
    array : np.ndarray
        Weight tensor to summarize.

    Returns
    -------
    Dict[str, Any]
        Summary including shape, mean, std, min, max, abs_mean, and l2_norm.

    Why these metrics:
    - mean: detects global bias/drift in weights.
    - std: measures spread/dispersion (capacity usage and regularization effects).
    - min/max: catches clipping/saturation and outliers.
    - abs_mean: magnitude summary independent of sign cancellation.
    - l2_norm: global energy/size of the parameter tensor.
    """
    arr = np.asarray(array)
    return {
        "shape": arr.shape,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "abs_mean": float(np.mean(np.abs(arr))),
        "l2_norm": float(np.linalg.norm(arr)),
    }


def summarize_weight_changes(
    initial_weights: Dict[str, np.ndarray],
    final_weights: Dict[str, np.ndarray]
) -> Dict[str, Dict[str, Any]]:
    """Compare initial vs final weights and summarize update magnitudes.

    Parameters
    ----------
    initial_weights : Dict[str, np.ndarray]
        Initial weight matrices keyed by matrix name.
    final_weights : Dict[str, np.ndarray]
        Final/best weight matrices keyed by matrix name.

    Returns
    -------
    Dict[str, Dict[str, Any]]
        Per-matrix summary containing initial/final stats and delta stats.
        If shapes differ, marks `shape_mismatch=True` and omits delta metrics.

    Delta metrics show *how much* a weight tensor moved during training.
    """
    summary: Dict[str, Dict[str, Any]] = {}
    common_keys = sorted(set(initial_weights.keys()) & set(final_weights.keys()))
    for key in common_keys:
        initial = np.asarray(initial_weights[key])
        final = np.asarray(final_weights[key])

        if initial.shape != final.shape:
            summary[key] = {
                "initial": _weight_stats(initial),
                "final": _weight_stats(final),
                "shape_mismatch": True,
            }
            continue

        delta = final - initial
        summary[key] = {
            "initial": _weight_stats(initial),
            "final": _weight_stats(final),
            "delta": {
                # mean: direction of average update (positive/negative drift)
                "mean": float(np.mean(delta)),
                # std: heterogeneity of updates across weights
                "std": float(np.std(delta)),
                # min/max: strongest negative/positive single-weight updates
                "min": float(np.min(delta)),
                "max": float(np.max(delta)),
                # abs_mean: average update magnitude regardless of sign
                "abs_mean": float(np.mean(np.abs(delta))),
                # l2_norm: total update energy for the whole tensor
                "l2_norm": float(np.linalg.norm(delta)),
            },
            "shape_mismatch": False,
        }
    return summary


def plot_weight_histograms(
    initial_weights: Dict[str, np.ndarray],
    final_weights: Dict[str, np.ndarray],
    output_dir: str,
    bins: int = 60
) -> List[str]:
    """Plot and save initial vs final weight histograms for shared matrices.

    Parameters
    ----------
    initial_weights : Dict[str, np.ndarray]
        Initial weight matrices keyed by matrix name.
    final_weights : Dict[str, np.ndarray]
        Final/best weight matrices keyed by matrix name.
    output_dir : str
        Directory where histogram image files are written.
    bins : int, optional
        Number of histogram bins (default: 60).

    Returns
    -------
    List[str]
        List of saved figure paths.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    saved_files: List[str] = []
    common_keys = sorted(set(initial_weights.keys()) & set(final_weights.keys()))

    for key in common_keys:
        initial = np.asarray(initial_weights[key]).reshape(-1)
        final = np.asarray(final_weights[key]).reshape(-1)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(initial, bins=bins, alpha=0.55, label="Initial", density=True)
        ax.hist(final, bins=bins, alpha=0.55, label="Final", density=True)
        ax.set_title(f"Weight Distribution: {key}")
        ax.set_xlabel("Weight value")
        ax.set_ylabel("Density")
        ax.legend(loc="best")
        ax.grid(alpha=0.2)

        save_path = output_path / f"{key}_initial_vs_final_hist.png"
        fig.tight_layout()
        fig.savefig(save_path, dpi=200)
        plt.close(fig)

        saved_files.append(str(save_path))

    return saved_files


def run_health_checks(experiment: Dict[str, Any]) -> List[str]:
    """Run structural/integrity checks on loaded experiment content.

    Parameters
    ----------
    experiment : Dict[str, Any]
        Loaded experiment dictionary from `load_experiment_npz`.

    Returns
    -------
    List[str]
        Warning messages for detected inconsistencies.

    Returns a list of warning strings. Empty list means all checks passed.
    """
    warnings: List[str] = []

    def _shape_or_na(value: Any) -> Any:
        return getattr(value, "shape", "n/a")

    val_acc = experiment.get("val_acc")
    if val_acc is not None and np.isfinite(float(val_acc)) and not (0.0 <= float(val_acc) <= 1.0):
        warnings.append(f"val_acc out of [0, 1] range: {val_acc}")

    trues = experiment.get("trues")
    preds = experiment.get("preds")
    if trues is not None and preds is not None and len(trues) != len(preds):
        warnings.append(f"trues/preds length mismatch: {len(trues)} vs {len(preds)}")

    network_input = experiment.get("network_input")
    network_input_labels = experiment.get("network_input_labels")
    spk_rec_hidden = experiment.get("spk_rec_hidden")
    spk_rec_readout = experiment.get("spk_rec_readout")

    if network_input is not None and getattr(network_input, "ndim", 0) != 3:
        warnings.append(f"network_input expected 3D [samples, time, channels], got shape {_shape_or_na(network_input)}")

    if network_input_labels is not None and getattr(network_input_labels, "ndim", 0) != 1:
        warnings.append(f"network_input_labels expected 1D [samples], got shape {_shape_or_na(network_input_labels)}")

    if spk_rec_hidden is not None and getattr(spk_rec_hidden, "ndim", 0) != 3:
        warnings.append(f"spk_rec_hidden expected 3D [samples, time, neurons], got shape {_shape_or_na(spk_rec_hidden)}")

    if spk_rec_readout is not None and getattr(spk_rec_readout, "ndim", 0) != 3:
        warnings.append(f"spk_rec_readout expected 3D [samples, time, neurons], got shape {_shape_or_na(spk_rec_readout)}")

    if network_input is not None and network_input_labels is not None:
        if network_input.shape[0] != network_input_labels.shape[0]:
            warnings.append(
                "network_input/network_input_labels sample mismatch: "
                f"{network_input.shape[0]} vs {network_input_labels.shape[0]}"
            )

    if network_input is not None and spk_rec_hidden is not None:
        if network_input.shape[0] != spk_rec_hidden.shape[0]:
            warnings.append(
                "network_input/spk_rec_hidden sample mismatch: "
                f"{network_input.shape[0]} vs {spk_rec_hidden.shape[0]}"
            )
        if network_input.shape[1] != spk_rec_hidden.shape[1]:
            warnings.append(
                "network_input/spk_rec_hidden timestep mismatch: "
                f"{network_input.shape[1]} vs {spk_rec_hidden.shape[1]}"
            )

    if network_input is not None and spk_rec_readout is not None:
        if network_input.shape[0] != spk_rec_readout.shape[0]:
            warnings.append(
                "network_input/spk_rec_readout sample mismatch: "
                f"{network_input.shape[0]} vs {spk_rec_readout.shape[0]}"
            )
        if network_input.shape[1] != spk_rec_readout.shape[1]:
            warnings.append(
                "network_input/spk_rec_readout timestep mismatch: "
                f"{network_input.shape[1]} vs {spk_rec_readout.shape[1]}"
            )

    if trues is not None and network_input_labels is not None and len(trues) != len(network_input_labels):
        warnings.append(f"trues/network_input_labels length mismatch: {len(trues)} vs {len(network_input_labels)}")

    nb_epochs = experiment.get("nb_epochs")
    acc_train = experiment.get("acc_train")
    acc_test = experiment.get("acc_test")
    acc_validation = experiment.get("acc_validation")
    acc_selection = experiment.get("acc_selection")
    loss_train = experiment.get("loss_train")

    if nb_epochs is not None:
        if acc_train is not None and len(acc_train) not in (0, int(nb_epochs)):
            warnings.append(f"acc_train length ({len(acc_train)}) differs from nb_epochs ({nb_epochs})")
        if acc_test is not None and len(acc_test) not in (0, int(nb_epochs)):
            warnings.append(f"acc_test length ({len(acc_test)}) differs from nb_epochs ({nb_epochs})")
        if acc_validation is not None and len(acc_validation) not in (0, int(nb_epochs)):
            warnings.append(
                f"acc_validation length ({len(acc_validation)}) differs from nb_epochs ({nb_epochs})"
            )
        if acc_selection is not None and len(acc_selection) not in (0, int(nb_epochs)):
            warnings.append(
                f"acc_selection length ({len(acc_selection)}) differs from nb_epochs ({nb_epochs})"
            )
        if loss_train is not None and len(loss_train) not in (0, int(nb_epochs)):
            warnings.append(f"loss_train length ({len(loss_train)}) differs from nb_epochs ({nb_epochs})")

    return warnings

def load_selected_trace(trace_path, checkpoint, split="test"):
    """Read the selected model's separate, aligned diagnostic realization."""
    from utils.rsnn_trace import load_trace_archive
    metadata, arrays = load_trace_archive(trace_path, split)
    for key in ("repetition", "split_fingerprint"):
        if metadata[key] != checkpoint.metadata[key]:
            raise ValueError(f"Trace/checkpoint mismatch: {key}")
    for key in ("dataset_identifier", "preprocessing_identifier"):
        if metadata[key] != checkpoint.metadata["config"][key]:
            raise ValueError(f"Trace/checkpoint mismatch: {key}")
    if metadata.get("allow_autapses", False) != checkpoint.metadata["config"].get("allow_autapses", False):
        raise ValueError("Trace/checkpoint topology mismatch")
    if metadata["master_sha256"] != checkpoint.metadata["weight_sha256"]:
        raise ValueError("Trace/checkpoint master checksum mismatch")
    return metadata, arrays


if __name__ == "__main__":
    from utils.rsnn_connectivity import load_active_connectivity

    experiment = load_experiment_npz(f"{data_path}/{data_file_name}")
    checkpoint = load_model_pt(f"{model_path}/{model_file_name}")
    initial = load_weights_npz(f"{model_path}/{initial_weights_file_name}")
    final = {k: v.numpy().copy() for k,v in checkpoint.weights.items()}
    suffix = Path(model_file_name).stem.removeprefix("best_model_")
    connectivity_file = Path(model_path)/f"best_model_connectivity_{suffix}.npz"
    active, masks, connectivity_meta = load_active_connectivity(connectivity_file)
    if connectivity_meta.get("allow_autapses", False) != checkpoint.metadata["config"].get("allow_autapses", False):
        raise ValueError("Connectivity/checkpoint topology mismatch")
    if connectivity_meta["master_sha256"] != checkpoint.metadata["weight_sha256"]:
        raise ValueError("Connectivity/checkpoint master checksum mismatch")
    print("Selected repetition:", checkpoint.metadata["repetition"])
    print("Per-repetition summary metric:", experiment.get("test_accuracy"))
    trace_path = Path(data_path)/f"best_model_traces_{suffix}.npz"
    if trace_path.exists():
        trace_meta, traces = load_selected_trace(trace_path, checkpoint)
        record = trace_meta["traces"]["test"]
        key = "spk_rec_readout" if record["readout_kind"]=="spikes" else "prob_rec_readout"
        print("Independent diagnostic realization:", record["realization_id"], record["purpose"])
        print("Trace accuracy (expected/discrete):",record["accuracy_expected"],record["accuracy_discrete"])
        print("Hidden emitted spikes:",traces["spk_rec_hidden"].shape)
        print("Readout",record["readout_kind"]+":",traces[key].shape)
    else:
        print("No selected-model trace archive requested or available.")
    for warning in run_health_checks(experiment):
        print("Warning:",warning)
    # Compare like with like: initial master -> selected master, not master -> Q.
    for key,stats in summarize_weight_changes(initial,final).items():
        print(key,"master change:",stats.get("delta"))
        print(key,"active entries:",int(masks[key].sum()),"of",masks[key].size)
    folder = f"./figures/{experiment_id}/weight_analysis"
    for path in plot_weight_histograms(initial_weights=initial, final_weights=final,
                                       output_dir=folder, bins=60):
        print(path)
