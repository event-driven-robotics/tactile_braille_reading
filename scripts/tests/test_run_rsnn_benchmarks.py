"""Orchestration safety and reporting tests; never launch a GPU process."""
import json
from types import SimpleNamespace
import zipfile

import pytest

from scripts import plan_rsnn_benchmarks as planner
from scripts import run_rsnn_benchmarks as orchestration
from scripts import run_controlled_rsnn_experiment as runner


@pytest.fixture
def setup(tmp_path,monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES",raising=False)
    data=tmp_path/"encoded data.pkl"
    data.write_bytes(b"fixture")
    pilot=tmp_path/"pilot"
    pilot.mkdir()
    planned=runner.build_plan(runner.parse_arguments(["--letters",*list("GHIJKL"),
                                                       "--encoded-data",str(data)]))
    orchestration.write(pilot/"experiment_plan.json",planned)
    orchestration.write(pilot/"condition_results.json",
                        [{**c,"status":"SUCCEEDED"} for c in planned["conditions"]])
    orchestration.write(pilot/"scheduler_timing.json",{"status":"SUCCEEDED"})
    args=SimpleNamespace(letters=list("GHIJKL"),epochs=6,seeds=[42],split_seed=42,
                         nb_hidden=12,batch_size=128,quantize_weights=8,reg_spikes=.0015,
                         threads=2,encoded_data=None,gpu=1)
    proposed=planner.build_plan(args)
    return pilot,data,planned,proposed


def test_preview_only_and_original_dataset(setup,tmp_path,monkeypatch,capsys):
    pilot,data,planned,proposed=setup
    p=tmp_path/"plan.json"
    orchestration.write(p,proposed)
    monkeypatch.setattr(orchestration,"verify_checkout",lambda _:None)
    def no_launch(*args,**kwargs):
        pytest.fail("Preview must never execute a subprocess")
    monkeypatch.setattr(orchestration,"run_arm",no_launch)
    out=tmp_path/"output"
    orchestration.main([str(p),"--pilot-run",str(pilot),"--expected-commit","abc",
                        "--output",str(out)])
    assert not out.exists()
    assert "PREVIEW ONLY" in capsys.readouterr().out
    arms=[orchestration.prepare_arm(a,data,planned) for a in orchestration.selected_arms(proposed,"cadence",False)]
    assert len(arms)==4 and sum(a["plan"]["planned_epochs"] for a in arms)==24
    orchestration.verify_matching(arms)
    assert all(a["plan"]["encoded_data"]==str(data) and a["argv"][-1]==str(data) for a in arms)


def test_pilot_must_finish(setup):
    pilot,*_=setup
    orchestration.write(pilot/"scheduler_timing.json",{"status":"RUNNING"})
    with pytest.raises(ValueError,match="not successfully finished"):
        orchestration.pilot_dataset(pilot)


def test_reject_arbitrary_commands_and_mismatches(setup):
    pilot,data,planned,proposed=setup
    bad={**proposed["arms"][0],"command":"python other.py --dry-run"}
    with pytest.raises(ValueError,match="Only the controlled runner"):
        orchestration.prepare_arm(bad,data,planned)
    bad={**proposed["arms"][0],"planned_epochs":999}
    with pytest.raises(ValueError,match="budget mismatch"):
        orchestration.prepare_arm(bad,data,planned)
    bad={**proposed["arms"][0],"command":proposed["arms"][0]["command"].replace("--train-eval-interval 0","--train-eval-interval 1")}
    with pytest.raises(ValueError,match="arm mismatch"):
        orchestration.prepare_arm(bad,data,planned)


def test_concurrency_is_explicit(setup):
    *_,proposed=setup
    assert len(orchestration.selected_arms(proposed,"concurrency",False))==3
    assert len(orchestration.selected_arms(proposed,"concurrency",True))==4
    with pytest.raises(ValueError,match="only for concurrency"):
        orchestration.selected_arms(proposed,"cadence",True)


def test_sequential_rounds_and_report(setup,tmp_path,monkeypatch):
    pilot,data,planned,proposed=setup
    p=tmp_path/"plan.json"
    orchestration.write(p,proposed)
    monkeypatch.setattr(orchestration,"verify_checkout",lambda _:None)
    monkeypatch.setattr(orchestration,"gpu_inventory",lambda _:[{"index":"1"}])
    called=[]
    def mock_run(arm,folder,interval):
        folder.mkdir()
        (folder/"gpu_samples.jsonl").write_text("{}\n")
        (folder/"scheduler.log").write_text("not exported")
        called.append(arm["name"])
        return {"epochs_per_minute":6.,"scheduler_wall_seconds":60.,
                "trajectory":[{"trial_id":"fixed_001","seed":42,"epoch":1,
                               "acc_validation":.5,"loss_train":1.,"split_fingerprint":"x",
                               "repository_commit":"abc"}]}
    monkeypatch.setattr(orchestration,"run_arm",mock_run)
    out=tmp_path/"output"
    orchestration.main([str(p),"--pilot-run",str(pilot),"--expected-commit","abc",
                        "--output",str(out),"--rounds","2","--execute"])
    assert called==orchestration.STAGES["cadence"]+list(reversed(orchestration.STAGES["cadence"]))
    records=orchestration.read(out/"benchmark_results.json")
    assert len(records)==8 and all(r["trajectory_comparison"]["comparable"] for r in records)
    assert orchestration.read(out/"benchmark_summary.json")["status"]=="SUCCEEDED"
    with zipfile.ZipFile(out/"benchmark_report.zip") as z:
        assert "benchmark_results.csv" in z.namelist()
        assert not any(n.endswith("scheduler.log") for n in z.namelist())


def test_stop_after_failure_and_preserve_partial_report(setup,tmp_path,monkeypatch):
    pilot,_,_,proposed=setup
    p=tmp_path/"plan.json"
    orchestration.write(p,proposed)
    monkeypatch.setattr(orchestration,"verify_checkout",lambda _:None)
    monkeypatch.setattr(orchestration,"gpu_inventory",lambda _:[])
    called=[]
    def fail(arm,folder,interval):
        called.append(arm["name"])
        raise ValueError("fixture failure")
    monkeypatch.setattr(orchestration,"run_arm",fail)
    out=tmp_path/"output"
    with pytest.raises(ValueError,match="fixture failure"):
        orchestration.main([str(p),"--pilot-run",str(pilot),"--expected-commit","abc",
                            "--output",str(out),"--execute"])
    assert called==["interval_0"]
    assert orchestration.read(out/"benchmark_summary.json")["status"]=="INCOMPLETE"
    assert (out/"benchmark_report.zip").is_file()


@pytest.fixture
def legacy_pilot(setup):
    import numpy as np
    pilot,data,plan,_=setup
    plan["metrics_schema_version"]=3
    orchestration.write(pilot/"experiment_plan.json",plan)
    (pilot/"scheduler_timing.json").unlink()
    status=[{**c,"status":"SUCCEEDED","validation_objective":{"default":.5},
             "exit_code":0} for c in plan["conditions"]]
    orchestration.write(pilot/"condition_results.json",status)
    orchestration.write(pilot/"validation_ranking.json",status)
    for condition in status:
        folder=pilot/condition["trial_id"]
        folder.mkdir()
        for rep in range(1,len(plan["seeds"])+1):
            n=plan["fixed_parameters"]["epochs"]
            np.savez(folder/f"braille_reading_rsnn_12_rep_{rep}.npz",
                     repetition=rep,loss_train=np.ones(n),acc_validation=np.full(n,.5))
    return pilot,data,plan,status


def test_completed_legacy_pilot_without_scheduler_timing(legacy_pilot,capsys):
    pilot,data,plan,_=legacy_pilot
    assert orchestration.pilot_dataset(pilot)==(data,plan)
    assert "scheduler wall timing unavailable" in capsys.readouterr().out
    assert not (pilot/"scheduler_timing.json").exists()


@pytest.mark.parametrize("failure,pattern",[
    ("missing_ranking","no final validation ranking"),
    ("incomplete_history","incomplete or conflicting exact histories"),
    ("wrong_objective","objective disagrees"),
    ("wrong_ranking","ranking disagrees"),
    ("running","not successfully finished"),
    ("modern","non-legacy"),
    ("explicit_incomplete","not successfully finished"),
])
def test_legacy_guard_rejects_unverified_runs(legacy_pilot,failure,pattern):
    pilot,_,plan,status=legacy_pilot
    if failure=="missing_ranking":
        (pilot/"validation_ranking.json").unlink()
    elif failure=="incomplete_history":
        next(pilot.glob("*/braille_reading_rsnn_*.npz")).unlink()
    elif failure=="wrong_objective":
        for row in status:
            row["validation_objective"]["default"]=.6
        orchestration.write(pilot/"condition_results.json",status)
        orchestration.write(pilot/"validation_ranking.json",status)
    elif failure=="wrong_ranking":
        orchestration.write(pilot/"validation_ranking.json",status[:-1])
    elif failure=="running":
        status[0]["status"]="RUNNING"
        orchestration.write(pilot/"condition_results.json",status)
    elif failure=="modern":
        plan["metrics_schema_version"]=4
        orchestration.write(pilot/"experiment_plan.json",plan)
    elif failure=="explicit_incomplete":
        orchestration.write(pilot/"scheduler_timing.json",{"status":"INCOMPLETE"})
    with pytest.raises(ValueError,match=pattern):
        orchestration.pilot_dataset(pilot)
