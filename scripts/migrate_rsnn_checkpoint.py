#!/usr/bin/env python3
"""Explicit trusted conversion of the narrowly certified D25/D27 predecessor.

This is the only supported legacy object-pickle import. Never use on an
untrusted file. The user must verify source identity and trust the actual
pickle, parameter JSON and matching repetition data manifest before invoking.
A hash is integrity evidence, not proof of authenticity.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.rsnn_checkpoint import DTYPES, capture_model, save_model_checkpoint
from utils.data_loader import _identity

# Identical scientific source: accepted D25/D27, followed only by docs.
CERTIFIED = {
    "179a1830bb94fd6b8dc742c73d58723a0f046719",
    "1d31870adaa35215d3a36ecc75b2ea775ab39db9",
    "41e83bb046b564022a989687d611ae91c4f3af40",
}


def convert(legacy, results, output, expected_sha256, *, trust_legacy_pickle=False):
    if not trust_legacy_pickle:
        raise ValueError("Explicit trust in the legacy executable pickle is required")
    legacy, results, output = map(Path, (legacy, results, output))
    if output.exists():
        raise FileExistsError(output)
    if output.suffix != ".pt":
        raise ValueError("Output must be a new .pt path")
    matched = re.fullmatch(r"best_model_.+_rep_([1-9][0-9]*)\.pt", legacy.name)
    if not matched:
        raise ValueError("Expected historical selected-model filename with one-based repetition")
    rep = int(matched.group(1))
    params_path = results / "experiment_parameters.json"
    manifest_path = results / f"data_manifest_rep_{rep-1}.json"
    p_bytes, m_bytes = params_path.read_bytes(), manifest_path.read_bytes()
    params, manifest = json.loads(p_bytes), json.loads(m_bytes)
    if params.get("repository_commit") not in CERTIFIED or params.get("repository_dirty") is not False:
        raise ValueError("No certified clean D25/D27 source revision; do not guess historical mapping")
    if (results / f"failed_rep_{rep-1}.json").exists():
        raise ValueError("Source repetition has a failure marker")
    p = manifest["preprocessing"]
    if manifest.get("preprocessing_identifier") != _identity(p):
        raise ValueError("Source preprocessing fingerprint mismatch")
    dataset = manifest["dataset_identifier"]
    ordered = manifest["split_source_rows"]
    fingerprint = "ordered-source-membership-v2:" + _identity(
        dict(dataset=dataset.removeprefix("sha256:"), classes=list(params["letters"]), ordered=ordered))
    if manifest["split_fingerprint"] != fingerprint:
        raise ValueError("Source ordered split fingerprint mismatch")
    if params.get("split_seed") is not None and params["split_seed"] != manifest["split_seed"]:
        raise ValueError("Source configured and realized split seed mismatch")
    selected = p["selected_taxels"]
    if params.get("selected_channels") is not None and params["selected_channels"] != selected:
        raise ValueError("Source selected taxels mismatch")
    if params["time_bin_size"] != p["bin_ms"] or params["max_time"] != p["max_time_ms"]:
        raise ValueError("Source simulation grid mismatch")
    params.update({k: manifest[k] for k in ("preprocessing", "preprocessing_identifier",
                  "dataset_identifier", "split_fingerprint", "split_seed")})
    params.update(nb_inputs=len(p["feature_map"]), selected_channels=selected,
                  data_steps=p["steps"], time_step=p["bin_ms"]*.001,
                  dtype_torch=DTYPES[params["dtype_torch"]])
    if str(params["dtype_torch"]) != "torch."+params["dtype"]:
        raise ValueError("Contradictory source precision")
    # Verify the exact bytes before the deliberate unsafe operation.
    with legacy.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError("Legacy pickle checksum mismatch")
        stream.seek(0)
        layers = torch.load(stream, map_location="cpu", weights_only=False)
    checkpoint = capture_model(layers, params, rep, migration=dict(
        legacy_sha256=digest, parameters_sha256=hashlib.sha256(p_bytes).hexdigest(),
        manifest_sha256=hashlib.sha256(m_bytes).hexdigest()))
    save_model_checkpoint(output, checkpoint)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--source-results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--trust-legacy-pickle", action="store_true", required=True)
    args = parser.parse_args()
    convert(args.legacy, args.source_results_dir, args.output, args.expected_sha256,
            trust_legacy_pickle=args.trust_legacy_pickle)
    print(f"Published {args.output}; source pickle unchanged.")


if __name__ == "__main__":
    main()
