"""Regression tests for the two training CLIs and checkpoint lookup."""
from pathlib import Path

import pytest

from scripts import braille_reading_rsnn as cli
from utils import nni_braille_reading_rsnn as nni_cli


@pytest.fixture(params=[cli, nni_cli], ids=["training", "nni"])
def entrypoint(request):
    return request.param


@pytest.mark.smoke
def test_cli_defaults(entrypoint):
    args = entrypoint.parse_arguments([])
    assert args["model_path"] == "./models"
    assert args["quantize_weights"] is None


@pytest.mark.parametrize("alias, expected", [("experimental", "frenkel"), ("traditional", "bellec")])
def test_mode_alias_normalization(entrypoint, alias, expected):
    assert entrypoint.parse_arguments(["--eprop_mode", alias])["eprop_mode"] == expected


def test_inference_bool_and_record_mode_parse(entrypoint):
    assert entrypoint.parse_arguments(["--inference-only"])["inference_only"] is True
    args = entrypoint.parse_arguments(["--inference_only=false", "--save_artifacts_for", "none"])
    assert args["inference_only"] is False
    assert args["save_artifacts_for"] == "none"


@pytest.mark.parametrize("argv, expected", [
    (["--quantize_weights"], 8),
    (["--quantize_weights", "1"], 1),
    (["--quantize_weights", "32"], 32),
    (["--quantize_weights", "64"], 64),
    (["--quantize_weights", "None"], None),
])
def test_quantization_argument(entrypoint, argv, expected):
    args = entrypoint.parse_arguments(argv)
    assert args["quantize_weights"] == expected
    assert "quantize_weights" in args["_explicit_cli_dests"]


@pytest.mark.parametrize("bits", ["0", "65", "invalid"])
def test_invalid_quantization_argument(entrypoint, bits):
    with pytest.raises(SystemExit) as exc:
        entrypoint.parse_arguments(["--quantize_weights", bits])
    assert exc.value.code == 2


def test_resolve_resume_paths(entrypoint, tmp_path: Path):
    run_id = "run_x"
    model_dir = tmp_path / "models" / run_id
    results_dir = tmp_path / "results" / run_id
    model_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)
    model_file = model_dir / "best_model_10_neurons_A_B_rep_1.pt"
    model_file.write_bytes(b"dummy")
    params_file = results_dir / "experiment_parameters.json"
    params_file.write_text("{}")

    params = {
        "model_path": str(tmp_path / "models"),
        "results_path": str(tmp_path / "results"),
        "resume_model_name": "",
    }
    resume_from, resume_params = entrypoint._resolve_resume_paths(run_id, params)
    assert Path(resume_from) == model_file
    assert Path(resume_params) == params_file
