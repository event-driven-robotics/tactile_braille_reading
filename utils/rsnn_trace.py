"""D31: inspect aligned v2 diagnostic traces without object deserialization."""
import json
from pathlib import Path

import numpy as np

from .data_loader import _identity


def load_trace_archive(path, split="test"):
    """Read one split and independently validate its recorded predictions/scores.

    This is inspection, not regeneration of a historical RNG realization.
    Probability sums are checked with a documented cross-backend tolerance.
    """
    if split not in ("train", "test"):
        raise ValueError("Unknown trace split")
    if any(Path(path).parent.glob("failed_rep_*.json")):
        raise ValueError("Source run has failure markers")
    with np.load(path, allow_pickle=False) as archive:
        if archive["trace_schema_version"].item() != 2:
            raise ValueError("Expected aligned trace schema v2")
        meta = json.loads(archive["metadata_json"].item())
        if (meta["schema"] != "rsnn-trace-v2"
                or meta["repetition"] != archive["repetition"].item()
                or meta["readout_kind"] != archive["readout_kind"].item()
                or _identity(meta["preprocessing"]) != meta["preprocessing_identifier"]):
            raise ValueError("Contradictory trace metadata")
        keys = ("spk_rec_hidden", "mem_rec_hidden", "mem_rec_readout",
                "syn_rec_hidden", "syn_rec_readout", "scores", "trues", "preds",
                "threshold_rec_hidden", "threshold_rec_readout",
                "refractory_rec_hidden", "refractory_rec_readout",
                "spk_rec_readout", "prob_rec_readout")
        arrays = {key: archive[key+"_"+split] for key in keys if key+"_"+split in archive.files}
        for key in ("network_input", "network_input_labels"):
            arrays[key] = archive[split+"_"+key]
    validate_trace_split(meta, arrays, split)
    return meta, arrays


def validate_trace_split(meta, a, split):
    record = meta["traces"][split]
    kind = meta["readout_kind"]
    if kind not in ("spikes", "probability") or record["readout_kind"] != kind:
        raise ValueError("Unknown readout semantics")
    x, y = a["network_input"], a["network_input_labels"]
    if x.ndim != 3 or min(x.shape) <= 0:
        raise ValueError("Invalid trace input shape")
    n, t, i = x.shape
    p = meta["preprocessing"]
    c = len(p["class_map"])
    if t != p["steps"] or i != len(p["feature_map"]) or meta["time_step"] != p["bin_ms"]*.001:
        raise ValueError("Trace dimensions contradict realized map/grid")
    if not all(np.isfinite(v).all() for v in a.values()):
        raise FloatingPointError("Nonfinite trace")
    hidden = a["spk_rec_hidden"]
    if hidden.ndim != 3 or hidden.shape[:2] != (n,t) or not np.isin(hidden,(0,1)).all():
        raise ValueError("Invalid hidden spike history")
    h = hidden.shape[2]
    readout_key = "spk_rec_readout" if kind=="spikes" else "prob_rec_readout"
    other_key = "prob_rec_readout" if kind=="spikes" else "spk_rec_readout"
    if other_key in a or a[readout_key].shape != (n,t,c):
        raise ValueError("Invalid readout history/semantics")
    readout = a[readout_key]
    if kind == "spikes":
        if not np.isin(readout,(0,1)).all():
            raise ValueError("Nonbinary readout spikes")
    elif ((readout<0).any() or (readout>1).any()
          or not np.allclose(readout.sum(axis=2),1,rtol=2e-6,atol=2e-6)):
        raise ValueError("Invalid readout probabilities")
    for layer, width in (("hidden",h),("readout",c)):
        for prefix in ("mem_rec_", "syn_rec_"):
            if a[prefix+layer].shape != (n,t,width):
                raise ValueError("Invalid membrane/synaptic history shape")
        threshold_key, ref_key = "threshold_rec_"+layer, "refractory_rec_"+layer
        spiking = layer=="hidden" or kind=="spikes"
        if not spiking:
            if threshold_key in a or ref_key in a:
                raise ValueError("Nonspiking readout has no threshold/refractory history")
            continue
        if a[threshold_key].shape != (n,t):
            raise ValueError("Invalid threshold history")
        refractory = meta.get("ref_per_timesteps")
        if refractory is not None and refractory > 0:
            mask = a[ref_key]
            spikes = hidden if layer=="hidden" else readout
            if mask.shape != spikes.shape or mask.dtype != np.bool_ or np.any(spikes[mask]!=0):
                raise ValueError("Invalid refractory history")
        elif ref_key in a:
            raise ValueError("Unexpected refractory history")
    scores, true, pred = a["scores"], a["trues"], a["preds"]
    if (scores.shape != (n,c) or y.shape != (n,) or not np.array_equal(y,true)
            or pred.shape != (n,) or pred.dtype.kind not in "iu" or true.dtype.kind not in "iu"
            or (pred<0).any() or (pred>=c).any() or (true<0).any() or (true>=c).any()):
        raise ValueError("Invalid aligned scores/labels/predictions")
    window = record["classification_window_steps"]
    if type(window) is not int or not 0 <= window <= t:
        raise ValueError("Invalid supervision window")
    reference = readout[:, -window if window else 0:, :].sum(axis=1,dtype=np.float64)
    if kind=="spikes":
        same = np.array_equal(reference,scores)
    else:
        same = np.allclose(reference,scores,rtol=5e-6,atol=5e-6)
    if not same:
        raise ValueError("Scores contradict captured readout")
    maxima = scores==scores.max(axis=1,keepdims=True)
    if not maxima[np.arange(n),pred].all():
        raise ValueError("Prediction is not a recorded score winner")
    if not record["random_tie_breaking"] and not np.array_equal(pred,scores.argmax(axis=1)):
        raise ValueError("Prediction contradicts deterministic tie policy")
    expected = float((maxima[np.arange(n),true]/maxima.sum(axis=1)).mean())
    discrete = float((true==pred).mean())
    if (not np.isclose(expected,record["accuracy_expected"],rtol=0,atol=1e-12)
            or not np.isclose(discrete,record["accuracy_discrete"],rtol=0,atol=1e-12)):
        raise ValueError("Accuracy contradicts aligned records")
    metric = record["evaluation_metric"]
    if metric not in ("expected_accuracy","legacy_accuracy"):
        raise ValueError("Unknown trace metric")
    reported = expected if metric=="expected_accuracy" else discrete
    if not np.isclose(reported,record["accuracy"],rtol=0,atol=1e-12):
        raise ValueError("Trace metric mismatch")
    sizes = record["batch_sizes"]
    if not sizes or any(type(s) is not int or s<=0 for s in sizes) or sum(sizes)!=n:
        raise ValueError("Trace batch partition mismatch")
    start=0
    for size in sizes:
        for layer in ("hidden","readout"):
            key="threshold_rec_"+layer
            if key in a and not np.all(a[key][start:start+size]==a[key][start]):
                raise ValueError("Thresholds contradict shared per-batch realization")
        start+=size
    return True
