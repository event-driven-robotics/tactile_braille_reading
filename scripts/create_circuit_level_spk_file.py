"""create_circuit_level_spk_file.py

Export trained RSNN spike activity into circuit-level event text files.

This utility reads experiment outputs from a single `.npz` results file and writes
per-trial event streams for downstream circuit-level tooling. It currently exports
spikes for:
- output layer (`spk_rec_readout`)
- hidden layer (`spk_rec_hidden`)

Generated files include:
- one event file per trial and layer (`*_trial_<idx>.txt`)
- optional debug dumps of `np.where(spk > 0)` for early trials
- optional flat weight table from selected best/final weight file

The event file header timing fields are inferred from `experiment_parameters.json`
and the prepared spike tensor length, so exported timing remains consistent with the
training run configuration.

Notes
-----
- Layer order is assumed to be output -> hidden for address assignment.
- Neuron addresses are reversed within each layer to match expected circuit layout.
- A periodic clock event with fixed address `7` is emitted at every timestep.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np

experiment_id = "20260115_0833_exploration/20260318_161545"
results_file_name = "best_model_traces_5_neurons_A_B_rep_1.npz"

header_name = "Tactile Braille Reading"
header_data = date.today().isoformat()
DEBUG = True
EXPORT_LAYERS = ("output_layer", "hidden_layer")
EXPORT_WEIGHTS = True  # Explicitly disable for spike-only historical export
# Set only from verified historical run provenance; never infer from values.
LEGACY_READOUT_KIND = None
debug_npwhere_samples = 2

results_file = Path(f"./results/{experiment_id}/{results_file_name}")
params_file = results_file.parent / "experiment_parameters.json"
output_dir = Path(f"./results/{experiment_id}/circuit_level_spk")
model_dir = Path(f"./models/{experiment_id}")


def _binary_spikes(array):
    if (array.ndim != 3 or min(array.shape) <= 0
            or not np.isfinite(array).all() or not np.isin(array, (0, 1)).all()):
        raise ValueError("Circuit export requires finite binary emitted spike histories")
    return array


def load_spike_records(npz_path: Path, *, layers=("output_layer", "hidden_layer"),
                       legacy_readout_kind=None) -> list[tuple[str, np.ndarray]]:
    """Read emitted spikes only; legacy semantics require a verified declaration."""
    if not layers or len(set(layers)) != len(layers) or not set(layers) <= {"output_layer","hidden_layer"}:
        raise ValueError("Invalid circuit layer selection")
    if any(Path(npz_path).parent.glob("failed_rep_*.json")):
        raise ValueError("Source run has failure markers")
    with np.load(npz_path, allow_pickle=False) as data:
        if "trace_schema_version" in data.files:
            if data["trace_schema_version"].item() != 2:
                raise ValueError("Unknown trace schema")
            meta = json.loads(data["metadata_json"].item())
            kind = meta["readout_kind"]
            if meta.get("schema") != "rsnn-trace-v2" or data["readout_kind"].item() != kind:
                raise ValueError("Contradictory trace semantics")
            if ("spk_rec_readout_test" in data.files) != (kind == "spikes"):
                raise ValueError("Contradictory readout fields")
            if ("prob_rec_readout_test" in data.files) != (kind == "probability"):
                raise ValueError("Contradictory probability fields")
        elif "legacy_trace_schema_version" in data.files:
            if data["legacy_trace_schema_version"].item()!=1 or data["legacy_same_forward_verified"].item():
                raise ValueError("Invalid legacy trace migration metadata")
            kind = data["legacy_readout_kind"].item()
            if legacy_readout_kind is not None and legacy_readout_kind != kind:
                raise ValueError("Contradictory legacy readout declaration")
        else:
            kind = legacy_readout_kind
        if "eprop" in data.files and kind is not None and bool(data["eprop"].item()) != (kind=="probability"):
            raise ValueError("Readout declaration contradicts source metadata")
        if kind not in ("spikes", "probability"):
            raise ValueError("Unknown legacy readout semantics: explicit verified declaration required")
        if "output_layer" in layers and kind != "spikes":
            raise ValueError("Nonspiking probability readout cannot be exported as circuit spikes")
        result = []
        for name,key in (("output_layer","spk_rec_readout_test"),("hidden_layer","spk_rec_hidden_test")):
            if name in layers:
                result.append((name,_binary_spikes(np.asarray(data[key]))))
        if len({a.shape[:2] for _,a in result}) != 1:
            raise ValueError("Spike histories must share sample/time axes")
        return result


def trace_address_maps(npz_path, selected, *, legacy_readout_kind=None):
    """Keep the original output block offset even for hidden-only export."""
    with np.load(npz_path, allow_pickle=False) as data:
        if "trace_schema_version" in data.files:
            meta = json.loads(data["metadata_json"].item())
            output_size = len(meta["preprocessing"]["class_map"])
        elif "legacy_trace_schema_version" in data.files:
            key = "prob_rec_readout_test" if data["legacy_readout_kind"].item()=="probability" else "spk_rec_readout_test"
            output_size = data[key].shape[2]
        else:
            if legacy_readout_kind not in ("spikes","probability"):
                raise ValueError("Legacy readout semantics must be declared")
            output_size = data["spk_rec_readout_test"].shape[2]
        hidden_size = data["spk_rec_hidden_test"].shape[2]
    all_maps = dict(zip(("output_layer","hidden_layer"),neuron_id_map([output_size,hidden_size])))
    return [all_maps[name] for name,_ in selected]


def neuron_id_map(layer_sizes: list[int]) -> list[dict[int, int]]:
    """Build contiguous neuron address maps for all layers.

    Parameters
    ----------
    layer_sizes : list[int]
        Number of neurons per layer, ordered as exported (typically output->hidden).

    Returns
    -------
    list[dict[int, int]]
        One mapping dictionary per layer: `local_neuron_idx -> global_address`.
        Addresses are contiguous across layers and reversed within each layer.

    Notes
    -----
    For a layer with `N` neurons, local index `0` maps to the highest address in
    that layer block and index `N-1` maps to the lowest.
    """
    address_maps: list[dict[int, int]] = []
    next_addr = 0
    for n_neurons in layer_sizes:
        mapping = {idx: next_addr + (n_neurons - 1 - idx)
                   for idx in range(n_neurons)}
        address_maps.append(mapping)
        next_addr += n_neurons
    return address_maps


def load_experiment_parameters(json_path: Path) -> dict:
    """Load experiment parameters from JSON.

    Parameters
    ----------
    json_path : Path
        Path to `experiment_parameters.json`.

    Returns
    -------
    dict
        Parsed experiment parameter dictionary.
    """
    with json_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def infer_timing_header_values(params: dict, n_steps: int) -> dict[str, float]:
    """Infer all timing-related header values used in export files.

    Parameters
    ----------
    params : dict
        Experiment parameter dictionary (typically loaded from JSON).
    n_steps : int
        Number of simulation timesteps present in exported spike records.

    Returns
    -------
    dict[str, float]
        Dictionary containing: `t_clock`, `t_ref_min`, `t_ref_max`,
        `t_leak_min`, `t_leak_max`, `t_end`.

    Notes
    -----
    Inference rules:
    - T_CLOCK: `time_step` if available, else `time_bin_size * 1e-3`.
    - T_REF_MIN/MAX: `ref_per_timesteps * T_CLOCK`.
    - T_LEAK_MIN/MAX: use `tau_mem` and `tau_mem_rec` (min/max).
    - T_END: derived from prepared spike data as `n_steps * T_CLOCK`.
    """
    t_clock = float(params.get(
        "time_step", params.get("time_bin_size", 1) * 1.0e-3))

    ref_steps_raw = params.get("ref_per_timesteps")
    if ref_steps_raw is None:
        ref_per_timesteps = 0
    else:
        ref_per_timesteps = int(ref_steps_raw)
    t_ref = max(0, ref_per_timesteps) * t_clock

    tau_mem = float(params.get("tau_mem", 0.06))
    tau_mem_rec = float(params.get("tau_mem_rec", tau_mem))
    t_leak_min = min(tau_mem, tau_mem_rec)
    t_leak_max = max(tau_mem, tau_mem_rec)

    t_end = float(n_steps) * t_clock

    return {
        "t_clock": t_clock,
        "t_ref_min": t_ref,
        "t_ref_max": t_ref,
        "t_leak_min": t_leak_min,
        "t_leak_max": t_leak_max,
        "t_end": t_end,
    }


def write_circuit_spike_file(
    layer_spk: np.ndarray,
    layer_address_map: dict[int, int],
    sample_idx: int,
    file_path: Path,
    name_value: str,
    data_value: str,
    header_timing: dict[str, float],
) -> None:
    """Write one circuit-level event file for a specific layer and trial.

    Parameters
    ----------
    layer_spk : np.ndarray
        Spike tensor with shape `[samples, time, neurons]`.
    layer_address_map : dict[int, int]
        Mapping from local neuron index to exported circuit address.
    sample_idx : int
        Trial/sample index to export.
    file_path : Path
        Destination text file path.
    name_value : str
        Value written into the `NAME` header field.
    data_value : str
        Value written into the `DATA` header field.
    header_timing : dict[str, float]
        Precomputed timing values (from `infer_timing_header_values`).

    Returns
    -------
    None

    Raises
    ------
    IndexError
        If `sample_idx` is out of range for `layer_spk`.

    Notes
    -----
    - Emits a clock event (address `7`) for every timestep.
    - Emits spike events at the same timestamp with delta `0.0`.
    - Writes UTF-8 text and ensures destination directory exists.
    """
    n_samples = layer_spk.shape[0]
    n_steps = layer_spk.shape[1]
    t_clock = float(header_timing["t_clock"])

    if sample_idx < 0 or sample_idx >= n_samples:
        raise IndexError(
            f"sample_idx={sample_idx} out of range [0, {n_samples - 1}]")

    _binary_spikes(layer_spk[sample_idx:sample_idx+1])
    tab2 = "\t\t"
    lines = [
        f"NAME{tab2}{name_value}",
        f"DATA{tab2}{data_value}",
        f"C_RATIO{tab2}20~21",
        f"T_REF_MIN{tab2}{header_timing['t_ref_min']:.1e}",
        f"T_REF_MAX{tab2}{header_timing['t_ref_max']:.1e}",
        f"T_LEAK_MIN{tab2}{header_timing['t_leak_min']:.1e}",
        f"T_LEAK_MAX{tab2}{header_timing['t_leak_max']:.1e}",
        f"T_CLOCK{tab2}{header_timing['t_clock']:.1e}",
        f"T_END{tab2}{header_timing['t_end']:.1f}",
        "",
        f"TIME{tab2}DELTA{tab2}ADDRESS",
    ]

    last_event_time = 0.0
    for step in range(n_steps):
        current_t = step * t_clock
        delta_clock = current_t - last_event_time
        lines.append(f"{current_t:.6f}{tab2}{delta_clock:.6e}{tab2}{7}")
        last_event_time = current_t

        active_neurons = np.where(layer_spk[sample_idx, step] > 0)[0]
        for neuron_idx in active_neurons:
            address = layer_address_map[int(neuron_idx)]
            lines.append(f"{current_t:.6f}{tab2}{0.0:.6e}{tab2}{address}")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_npwhere_debug_file(
    layer_spk: np.ndarray,
    layer_address_map: dict[int, int],
    sample_idx: int,
    file_path: Path,
    t_clock: float,
) -> None:
    """Write a debug dump of active spike coordinates for one trial.

    Parameters
    ----------
    layer_spk : np.ndarray
        Spike tensor with shape `[samples, time, neurons]`.
    layer_address_map : dict[int, int]
        Mapping from local neuron index to exported circuit address.
    sample_idx : int
        Trial/sample index to inspect.
    file_path : Path
        Destination debug text file path.
    t_clock : float
        Timestep duration in seconds for converting index -> time.

    Returns
    -------
    None

    Raises
    ------
    IndexError
        If `sample_idx` is out of range for `layer_spk`.
    """
    n_samples = layer_spk.shape[0]
    if sample_idx < 0 or sample_idx >= n_samples:
        raise IndexError(
            f"sample_idx={sample_idx} out of range [0, {n_samples - 1}]")

    _binary_spikes(layer_spk[sample_idx:sample_idx+1])
    spk = layer_spk[sample_idx]
    time_indices, channel_indices = np.where(spk > 0)

    lines = [
        f"sample_idx: {sample_idx}",
        f"spk_shape: {spk.shape}",
        "",
        "np.where(spk > 0):",
        f"time_indices: {time_indices.tolist()}",
        f"channel_indices: {channel_indices.tolist()}",
        "",
        "time_step, time_s, channel, address:",
    ]

    for time_idx, channel_idx in zip(time_indices, channel_indices):
        time_s = float(time_idx) * t_clock
        channel = int(channel_idx)
        address = layer_address_map[channel]
        lines.append(f"{int(time_idx)}\t{time_s:.6f}\t{channel}\t{address}")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def infer_weights_suffix_from_results_name(npz_name: str) -> str:
    """Extract model weight filename suffix from a results filename.

    Parameters
    ----------
    npz_name : str
        Results filename, expected to start with `best_model_traces_`.

    Returns
    -------
    str
        Filename suffix after the prefix, used to locate matching weight files.

    Raises
    ------
    ValueError
        If the filename does not match expected format.
    """
    stem = Path(npz_name).stem
    prefix = "best_model_traces_"
    if not stem.startswith(prefix):
        raise ValueError(f"Unexpected results filename format: {npz_name}")
    return stem[len(prefix):]


def load_selected_deployment(model_path: Path, suffix: str, *, trace_path=None):
    """Use only the validated active deployment representation (no legacy Q fallback)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.rsnn_connectivity import load_active_connectivity
    selected_path = model_path / f"best_model_connectivity_{suffix}.npz"
    active, masks, metadata = load_active_connectivity(selected_path)
    if trace_path is not None:
        with np.load(trace_path, allow_pickle=False) as archive:
            trace = json.loads(archive["metadata_json"].item())
        if type(trace.get("allow_autapses", False)) is not bool or trace.get("allow_autapses", False) != metadata.get("allow_autapses", False):
            raise ValueError("Trace/connectivity topology mismatch")
        for key in ("repetition", "dataset_identifier", "preprocessing_identifier", "split_fingerprint", "master_sha256"):
            if trace[key] != metadata[key]:
                raise ValueError(f"Trace/connectivity identity mismatch: {key}")
    return selected_path, active, masks, metadata


def load_selected_final_weights(model_path: Path, suffix: str, *, trace_path=None):
    path, active, _, _ = load_selected_deployment(model_path, suffix, trace_path=trace_path)
    return path, active


def write_weights_debug_table(weights: dict[str, np.ndarray], selected_weights_path: Path, file_path: Path) -> None:
    """Write a flat, human-readable table of all selected weight values.

    Parameters
    ----------
    weights : dict[str, np.ndarray]
        Mapping of matrix name -> ndarray values.
    selected_weights_path : Path
        Path of the source weight file included in the debug header.
    file_path : Path
        Destination debug text file path.

    Returns
    -------
    None
    """
    lines = [
        f"source_weights_file\t{selected_weights_path}",
        "column_separator\ttab",
        "id_convention\treceiver_id=index[0], sender_id=index[1] for 2D matrices",
        "matrix\treceiver_id\tsender_id\tindex\tvalue",
    ]

    for matrix_name in sorted(weights.keys()):
        matrix = np.asarray(weights[matrix_name])
        for idx in np.ndindex(matrix.shape):
            idx_text = ",".join(str(i) for i in idx)
            value = float(matrix[idx])
            if len(idx) >= 2:
                receiver_id = str(idx[0])
                sender_id = str(idx[1])
            else:
                receiver_id = "NA"
                sender_id = "NA"
            lines.append(
                f"{matrix_name}\t{receiver_id}\t{sender_id}\t{idx_text}\t{value:.10g}"
            )

    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    layers_spikes = load_spike_records(results_file, layers=EXPORT_LAYERS,
                                      legacy_readout_kind=LEGACY_READOUT_KIND)

    params = load_experiment_parameters(params_file)
    with np.load(results_file, allow_pickle=False) as archive:
        if "trace_schema_version" in archive.files:
            meta = json.loads(archive["metadata_json"].item())
            for key in ("time_step","tau_mem","tau_mem_rec","ref_per_timesteps"):
                params[key] = meta[key]
    n_steps = layers_spikes[0][1].shape[1]
    header_timing = infer_timing_header_values(params=params, n_steps=n_steps)

    address_maps = trace_address_maps(results_file, layers_spikes,
                                      legacy_readout_kind=LEGACY_READOUT_KIND)

    n_trials = layers_spikes[0][1].shape[0]
    for _, layer in layers_spikes[1:]:
        if layer.shape[0] != n_trials:
            raise ValueError(
                "All layer spike arrays must have the same number of trials.")

    selected_weights_path = None
    if EXPORT_WEIGHTS:
        suffix = infer_weights_suffix_from_results_name(results_file_name)
        selected_weights_path, final_weights, masks, deployment_meta = load_selected_deployment(
            model_dir, suffix, trace_path=results_file)
    output_dir.mkdir(parents=True, exist_ok=True)
    if EXPORT_WEIGHTS:
        from utils.rsnn_checkpoint import _atomic_publish
        payload = {"active_"+k: v for k,v in final_weights.items()}
        payload.update({"mask_"+k: v for k,v in masks.items()})
        payload["metadata_json"] = np.array(json.dumps(deployment_meta,sort_keys=True,allow_nan=False))
        _atomic_publish(output_dir/"active_connectivity.npz",lambda f: np.savez_compressed(f,**payload))
    address_metadata = {
        "clock_address": 7,
        "clock_address_overlap_unresolved": True,
        "layers": {name: {"local_to_address": mapping,
                         "address_to_local": {addr: idx for idx, addr in mapping.items()}}
                   for (name, _), mapping in zip(layers_spikes, address_maps)},
    }
    (output_dir/"address_map.json").write_text(json.dumps(address_metadata, indent=2)+"\n")
    created_count = 0
    debug_count = 0
    for trial_idx in range(n_trials):
        trial_name = f"{header_name} Trial {trial_idx}"
        for layer_idx, (layer_name, layer_spk) in enumerate(layers_spikes):
            out_file = output_dir / f"{layer_name}_trial_{trial_idx}.txt"
            write_circuit_spike_file(
                layer_spk=layer_spk,
                layer_address_map=address_maps[layer_idx],
                sample_idx=trial_idx,
                file_path=out_file,
                name_value=trial_name,
                data_value=header_data,
                header_timing=header_timing,
            )
            created_count += 1

            if DEBUG and trial_idx < debug_npwhere_samples:
                debug_file = output_dir / \
                    f"{layer_name}_trial_{trial_idx}_npwhere_debug.txt"
                write_npwhere_debug_file(
                    layer_spk=layer_spk,
                    layer_address_map=address_maps[layer_idx],
                    sample_idx=trial_idx,
                    file_path=debug_file,
                    t_clock=header_timing["t_clock"],
                )
                debug_count += 1

    weights_debug_file = output_dir / "selected_final_weights_debug_table.txt"
    if DEBUG and EXPORT_WEIGHTS:
        write_weights_debug_table(
            weights=final_weights,
            selected_weights_path=selected_weights_path,
            file_path=weights_debug_file,
        )

    print(f"Created {created_count} files in: {output_dir}")
    if DEBUG:
        print(
            f"Created {debug_count} debug np.where files (first {debug_npwhere_samples} trials) in: {output_dir}"
        )
        if selected_weights_path is not None:
            print(f"Created debug weights table from: {selected_weights_path}")
            print(f"Weights debug table: {weights_debug_file}")
