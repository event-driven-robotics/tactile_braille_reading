"""Controlled grid planning and validation-only reporting without NNI."""
import json

import pytest

from scripts import run_controlled_rsnn_experiment as controlled
import torch
from utils import nni_training_param_optimization_backbone as backbone


@pytest.fixture(autouse=True)
def unmasked_devices(monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)


def test_multiclass_plan_defaults():
    args = controlled.parse_arguments(["--letters", "G", "H", "I", "J"])
    plan = controlled.build_plan(args)
    assert plan["fixed_parameters"]["letters"] == ["G", "H", "I", "J"]
    assert plan["fixed_parameters"]["evaluation_metric"] == "expected_accuracy"
    assert plan["fixed_parameters"]["early_stop_epochs"] == 0
    assert plan["fixed_parameters"]["train_eval_interval"] == 5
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


def test_worker_uses_identical_seeds(monkeypatch, tmp_path):
    data = tmp_path / "encoded.pkl"
    data.touch()
    monkeypatch.setattr(controlled, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    calls = []
    monkeypatch.setattr(backbone, "train_and_evaluate", lambda **kwargs: calls.append(kwargs))
    args = controlled.parse_arguments(["--letters", "G", "H", "I", "--encoded-data", str(data),
                                       "--learning-rates", ".01", "--reg-neurons", "0", ".001", "--cpu"])
    plan = controlled.build_plan(args)
    output = tmp_path / "results" / "controlled_rsnn_test"
    output.mkdir(parents=True)
    plan_path = output / "experiment_plan.json"
    controlled.write_json(plan_path, plan)
    for condition in plan["conditions"]:
        controlled.worker(plan_path, condition["trial_id"])
    assert len(calls) == 2
    assert calls[0]["seeds"] == calls[1]["seeds"] == (42, 43, 44)
    assert calls[0]["split_seed"] == calls[1]["split_seed"] == 42
    assert calls[0]["overrides"]["cuda"] is False
    assert calls[1]["overrides"]["reg_neurons"] == .001


def test_gpu_slots_and_worker_environment(monkeypatch):
    args = controlled.parse_arguments(["--letters", "G", "H", "I",
                                       "--gpu-indices", "0", "1", "--trials-per-gpu", "2"])
    assert args.device_slots == {"0": 2, "1": 2}
    args = controlled.parse_arguments(["--letters", "G", "H", "I", "--gpu-slots", "0:4", "1:2"])
    assert args.device_slots == {"0": 4, "1": 2}
    assert controlled.build_plan(args)["scheduler"]["max_concurrent_conditions"] == 6
    env = controlled.worker_environment("1", 2)
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "2"
    assert controlled.worker_environment("cpu", 1)["CUDA_VISIBLE_DEVICES"] == ""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert controlled.parse_arguments(["--letters", "G", "H"]).device_slots == {"1": 1}
    with pytest.raises(SystemExit):
        controlled.parse_arguments(["--letters", "G", "H", "--gpu-indices", "0", "1"])


@pytest.mark.parametrize("extra", [
    ["--gpu-slots", "0:0"], ["--gpu-slots", "0:2", "0:3"],
    ["--gpu-slots", "invalid"], ["--gpu-indices", "-1"],
    ["--gpu-indices", "0", "0"], ["--threads-per-job", "0"],
    ["--cpu", "--gpu-indices", "0"], ["--gpu-slots", "0:2", "--trials-per-gpu", "2"],
])
def test_invalid_scheduler(extra):
    with pytest.raises(SystemExit):
        controlled.parse_arguments(["--letters", "G", "H", *extra])


@pytest.mark.parametrize("failed", [False, True])
def test_dynamic_scheduler_capacity_and_failure(monkeypatch, tmp_path, failed):
    args = controlled.parse_arguments(["--letters", "G", "H", "I", "--gpu-slots", "0:3", "1:2"])
    plan = controlled.build_plan(args)
    active = {"0": 0, "1": 0}
    peak = dict(active)
    launched = []

    class FakeProcess:
        def __init__(self, device, row):
            self.device = device
            self.row = row
            self.pid = len(launched)
            self.polls = 0

        def poll(self):
            self.polls += 1
            if self.polls == 1:
                return None
            active[self.device] -= 1
            return 1 if failed and self.row["trial_id"] == "fixed_002" else 0

    def fake_launch(plan_path, row, device, threads):
        active[device] += 1
        peak[device] = max(peak[device], active[device])
        assert active[device] <= args.device_slots[device]
        launched.append((row["trial_id"], device))
        return FakeProcess(device, row)

    def fake_objective(output, trial_id, plan):
        return {"default": int(trial_id.split("_")[-1]) / 10}

    monkeypatch.setattr(controlled, "launch_condition", fake_launch)
    monkeypatch.setattr(controlled, "load_objective", fake_objective)
    monkeypatch.setattr(controlled.time, "sleep", lambda _: None)
    if failed:
        with pytest.raises(RuntimeError, match="Incomplete grid"):
            controlled.schedule(plan, tmp_path)
        assert not (tmp_path / "validation_ranking.json").exists()
    else:
        controlled.schedule(plan, tmp_path)
        ranked = json.loads((tmp_path / "validation_ranking.json").read_text())
        assert ranked[0]["trial_id"] == "fixed_009"
    results = json.loads((tmp_path / "condition_results.json").read_text())
    assert len(launched) == len(results) == 9
    assert peak == {"0": 3, "1": 2}
    assert active == {"0": 0, "1": 0}
    assert sum(row["status"] == "FAILED" for row in results) == int(failed)
    assert launched[:2] == [("fixed_001", "0"), ("fixed_002", "1")]


def test_joint_grid_and_worker_coefficients(monkeypatch, tmp_path):
    args = controlled.parse_arguments(["--letters","G","H","I","J","K","L",
        "--learning-rates",".07944159","--reg-spikes-grid","0",".0015",".015",".15",
        "--reg-neurons","0",".003",".01","--gradient-sample-interval","5","--cpu"])
    plan = controlled.build_plan(args)
    assert "reg_spikes" not in plan["fixed_parameters"]
    assert plan["planned_epochs"] == 1080 and plan["planned_repetitions"] == 36
    assert len({(r["reg_spikes"],r["reg_neurons"]) for r in plan["conditions"]}) == 12
    monkeypatch.setattr(controlled,"REPO_ROOT",tmp_path)
    monkeypatch.setattr(torch,"set_num_threads",lambda _:None)
    monkeypatch.setattr(torch,"set_num_interop_threads",lambda _:None)
    calls=[]
    monkeypatch.setattr(backbone,"train_and_evaluate",lambda **kw:calls.append(kw))
    p=tmp_path/"experiment_plan.json"
    controlled.write_json(p,plan)
    for condition in plan["conditions"]:
        controlled.worker(p,condition["trial_id"])
    assert [(r["overrides"]["reg_spikes"],r["overrides"]["reg_neurons"]) for r in calls] == [
        (r["reg_spikes"],r["reg_neurons"]) for r in plan["conditions"]]
    assert all(r["seeds"]==(42,43,44) and r["split_seed"]==42 for r in calls)
    assert all(r["overrides"]["gradient_sample_interval"] == 5 for r in calls)


@pytest.mark.parametrize("extra", [
    ["--reg-spikes-grid","0","0"],
    ["--reg-spikes-grid","-1"],
    ["--reg-spikes-grid","nan"],
    ["--reg-spikes",".01","--reg-spikes-grid","0",".01"],
])
def test_invalid_joint_l1(extra):
    with pytest.raises(SystemExit):
        controlled.parse_arguments(["--letters","G","H","I",*extra])


def test_worker_wires_validation_capture(monkeypatch, tmp_path):
    plan = controlled.build_plan(controlled.parse_arguments(
        ["--letters", "G", "H", "--cpu", "--validation-samples"]))
    assert plan["metrics_schema_version"] == 5
    assert plan["fixed_parameters"]["validation_samples"] is True
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    calls = []
    monkeypatch.setattr(backbone, "train_and_evaluate", lambda **kw: calls.append(kw))
    path = tmp_path / "experiment_plan.json"
    controlled.write_json(path, plan)
    controlled.worker(path, plan["conditions"][0]["trial_id"])
    assert calls[0]["overrides"]["validation_samples"] is True
