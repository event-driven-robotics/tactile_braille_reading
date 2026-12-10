"""Controlled grid planning and validation-only reporting without NNI."""
import json

import pytest

from scripts import run_controlled_rsnn_experiment as controlled
from utils import nni_training_param_optimization_backbone as backbone


def test_multiclass_plan_defaults():
    args = controlled.parse_arguments(["--letters", "G", "H", "I", "J"])
    plan = controlled.build_plan(args)
    assert plan["fixed_parameters"]["letters"] == ["G", "H", "I", "J"]
    assert plan["fixed_parameters"]["evaluation_metric"] == "expected_accuracy"
    assert plan["fixed_parameters"]["early_stop_epochs"] == 0
    assert len(plan["conditions"]) == 9
    assert plan["planned_repetitions"] == 27
    assert plan["planned_epochs"] == 810
    assert plan["seeds"] == [42, 43, 44]
    assert len({c["trial_id"] for c in plan["conditions"]}) == 9


@pytest.mark.parametrize("extra", [
    ["--learning-rates", "0"], ["--learning-rates", ".1", ".1"],
    ["--reg-neurons", "-1"], ["--reg-spikes", "nan"],
    ["--seeds", "42", "42"], ["--epochs", "0"],
])
def test_invalid_grid(extra):
    with pytest.raises(SystemExit):
        controlled.parse_arguments(["--letters", "G", "H", "I", *extra])


def test_dry_run_does_not_create_results(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(controlled, "REPO_ROOT", tmp_path)
    controlled.main(["--letters", "G", "H", "I", "--dry-run"])
    assert not (tmp_path / "results").exists()
    assert json.loads(capsys.readouterr().out)["planned_repetitions"] == 27


def test_fixed_grid_uses_identical_seeds_and_validation_ranking(monkeypatch, tmp_path):
    data = tmp_path / "encoded.pkl"
    data.touch()
    monkeypatch.setattr(controlled, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(controlled, "generate_run_id", lambda: "test")
    calls = []

    def fake_training(**kwargs):
        calls.append(kwargs)
        return {"default": kwargs["overrides"]["reg_neurons"], "validation_accuracy": .5}

    monkeypatch.setattr(backbone, "train_and_evaluate", fake_training)
    controlled.main(["--letters", "G", "H", "I", "--encoded-data", str(data),
                     "--learning-rates", ".01", "--reg-neurons", "0", ".001", "--cpu"])
    assert len(calls) == 2
    assert calls[0]["seeds"] == calls[1]["seeds"] == (42, 43, 44)
    assert calls[0]["split_seed"] == calls[1]["split_seed"] == 42
    assert calls[0]["overrides"]["cuda"] is False
    output = tmp_path / "results" / "controlled_rsnn_test"
    ranked = json.loads((output / "validation_ranking.json").read_text())
    assert ranked[0]["reg_neurons"] == .001
    assert all(row["status"] == "SUCCEEDED" for row in ranked)
