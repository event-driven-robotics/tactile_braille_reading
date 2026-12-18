"""Opt-in sample records, strict portable export, and tie-aware sample analysis."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils import validate_snn as evaluation
from utils.classification_metrics import ClassificationMetrics
from utils.validation_samples import validation_sample_writer
from scripts import analyze_controlled_rsnn as aggregate
from scripts import analyze_validation_samples as samples
from scripts import run_controlled_rsnn_experiment as runner


def example():
    # Deliberately non-sorted IDs, short final batch, exact ties and silent output.
    scores = torch.tensor([[2., 2., 0.], [1., 3., 3.], [0., 0., 0.], [1., 0., 4.]],
                          dtype=torch.float64)
    targets = torch.tensor([0, 0, 1, 2])
    hidden = torch.ones(4, 2, 2, dtype=torch.float64)
    ds = TensorDataset(scores[:, None, :], targets)
    from utils.data_loader import _identity
    ds.validation_source_rows = (12, 4, 27, 8)
    ordered = {"train": [1, 2, 3], "validation": list(ds.validation_source_rows)}
    labels = ["G", "H", "I"]
    params = {"validation":True, "validation_samples":True, "evaluation_metric":"expected_accuracy", "letters":labels,
              "split_fingerprint":"ordered-source-membership-v2:" + _identity(dict(dataset="a"*64, classes=labels, ordered=ordered)),
              "dataset_identifier":"sha256:"+"a"*64, "preprocessing_identifier":"b"*64, "split_source_rows":ordered,
              "repository_commit":"fixture", "repetition_seed":42, "eprop":False, "data_steps":1,
              "device":"cpu", "batch_size":3, "random_tie_breaking":True, "rng_evaluation_purpose":"selection"}
    return scores, targets, hidden, ds, params


def collect(scores, targets, hidden):
    out = []
    collector = ClassificationMetrics(eprop=False, capture_samples=True)
    collector.update(scores[:3], targets[:3], hidden[:3])
    collector.update(scores[3:], targets[3:], hidden[3:])
    metrics = collector.summarize(sample_callback=out.append)
    return metrics, {**out[0], "sample_ids": [12, 4, 27, 8]}


def test_capture_matches_aggregate_and_detaches():
    scores, targets, hidden, _, _ = example()
    scores.requires_grad_()
    metrics, payload = collect(scores, targets, hidden)
    baseline = ClassificationMetrics(eprop=False)
    baseline.update(scores[:3], targets[:3], hidden[:3])
    baseline.update(scores[3:], targets[3:], hidden[3:])
    assert metrics == baseline.summarize()
    assert payload["scores"] == scores.detach().tolist()
    assert payload["expected_correctness"] == pytest.approx([.5, 0, 1/3, 1])
    assert payload["margin"] == [0, -2, 0, 3]
    assert payload["hidden_spikes_mean"] == [2]*4
    assert scores.grad is None


@pytest.mark.parametrize("eprop", [False, True])
def test_capture_does_not_change_forward_count_rng_or_metrics(monkeypatch, eprop):
    _, _, _, ds, params = example()
    params["eprop"] = eprop
    calls=[]
    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, pin_memory=False)
        return DataLoader(*args, **kwargs)
    def forward(inputs, layers, params):
        calls.append(len(inputs))
        noisy = inputs + (torch.rand_like(inputs)>.5).to(inputs.dtype)
        hidden = torch.ones(len(inputs), 1, 2, dtype=inputs.dtype)
        return noisy, [hidden, hidden, noisy]
    monkeypatch.setattr(evaluation, "DataLoader", loader)
    monkeypatch.setattr(evaluation, "run_snn", forward)
    def no_draw(*a, **k):
        pytest.fail("Internal expected validation must not draw discrete predictions")
    monkeypatch.setattr(evaluation, "compute_winning_neuron", no_draw)
    before = torch.get_rng_state().clone()
    plain, captured, payload = {}, {}, []
    a, _, _ = evaluation.compute_classification_accuracy(ds, [], params, diagnostics=plain,
                                                           return_predictions=False)
    b, _, _ = evaluation.compute_classification_accuracy(ds, [], params, diagnostics=captured,
                                                           return_predictions=False, sample_callback=payload.append)
    assert a == b
    for key in plain:
        np.testing.assert_equal(plain[key], captured[key])
    assert calls == [3,1,3,1]
    assert torch.equal(before, torch.get_rng_state())
    assert payload[0]["targets"] == ds.tensors[1].tolist()
    assert len(payload[0]["scores"]) == 4


def test_writer_scope_identity_and_no_overwrite(tmp_path):
    scores, targets, hidden, ds, params = example()
    _, payload = collect(scores, targets, hidden)
    p = tmp_path/"samples.jsonl"
    writer = validation_sample_writer(p, ds, params, 1)
    writer(1, payload)
    record = json.loads(p.read_text())
    assert record["sample_schema_version"] == 2
    assert record["sample_id_kind"] == "encoded_source_row"
    assert record["sample_ids"] == [12,4,27,8]
    assert record["targets"] == targets.tolist()
    assert record["split"] == "validation"
    assert record["seed"] == 42
    with pytest.raises(ValueError,match="Noncontiguous"):
        writer(3,payload)
    with pytest.raises(ValueError,match="order"):
        writer(2,{**payload,"targets":list(reversed(payload["targets"]))})
    with pytest.raises(FileExistsError):
        validation_sample_writer(p,ds,params,1)
    with pytest.raises(ValueError,match="membership"):
        validation_sample_writer(tmp_path/"no_ids",TensorDataset(*ds.tensors),params,1)
    with pytest.raises(ValueError,match="expected-accuracy"):
        validation_sample_writer(tmp_path/"legacy",ds,{**params,"evaluation_metric":"legacy_accuracy"},1)
    with pytest.raises(ValueError,match="expected-accuracy"):
        validation_sample_writer(tmp_path/"inference",ds,{**params,"inference_only":True},1)


def make_grid(tmp_path):
    scores, targets, hidden, ds, params = example()
    root = tmp_path/"controlled_fixture"
    folder = root/"fixed_001"
    folder.mkdir(parents=True)
    writer = validation_sample_writer(folder/"validation_samples_rep_001.jsonl", ds, params, 1)
    metrics, payload = collect(scores,targets,hidden)
    rows=[]
    for epoch in (1,2):
        writer(epoch,payload)
        rid = aggregate.identity(root.name,folder.name,1)
        row = {"experiment_id":root.name,"trial_id":folder.name,"repetition":1,"seed":42,
               "epoch":epoch,"epoch_id":aggregate.identity(root.name,folder.name,1,epoch),
               "repetition_id":rid,"source":"npz","evaluation_metric":"expected_accuracy",
               "loss_objective_version":"bptt_batch_mean_l2_v2","class_labels":params["letters"],
               "repository_commit":params["repository_commit"],"split_fingerprint":params["split_fingerprint"],
               "dataset_identifier":params["dataset_identifier"],"preprocessing_identifier":params["preprocessing_identifier"],
               "score_type":"output_spike_count",
               "classification_window_steps":0,"nb_hidden":2,
               "learning_rate":.01,"reg_neurons":.001,"acc_validation":metrics["accuracy_expected"],
               "loss_train":2.,"loss_train_classification":1.,"loss_train_reg_spikes":.25,
               "loss_train_reg_neurons":.75,
               **{"validation_"+k:v for k,v in metrics.items() if k!="loss_classification"},
               "loss_validation_classification":metrics["loss_classification"]}
        rows.append(row)
    plan={"fixed_parameters":{"epochs":2,"letters":params["letters"],"validation":True,"eprop":False,
                              "evaluation_metric":"expected_accuracy","early_stop_epochs":0,"validation_samples":True},
          "seeds":[42],"planned_epochs":2,"planned_repetitions":1,
          "loss_objective_version":"bptt_batch_mean_l2_v2"}
    conditions=[{"trial_id":folder.name,"learning_rate":.01,"reg_neurons":.001,"status":"SUCCEEDED","gpu":"0"}]
    repetitions=[{"repetition_id":rid,"trial_id":folder.name,"seed":42,"observed_epochs":2,
                  "planned_epochs":2,"exact_full_budget":True}]
    members={"experiment_plan.json":json.dumps(plan),"conditions.json":json.dumps(conditions),
             "repetitions.json":json.dumps(repetitions),"epochs.jsonl":"\n".join(map(json.dumps,rows)),
             "issues.json":"[]"}
    manifest={"experiment_id":root.name,"export_schema_version":1,"kind":"controlled","exported_at":"2026-12-11",
              "observed_epochs":2,"observed_repetitions":1,"condition_count":1,
              "sha256":{k:hashlib.sha256(v.encode()).hexdigest() for k,v in members.items()}}
    research=tmp_path/"research.zip"
    with zipfile.ZipFile(research,"w") as z:
        z.writestr("manifest.json",json.dumps(manifest,allow_nan=False))
        for k,v in members.items():
            z.writestr(k,v)
    return root,research,folder/"validation_samples_rep_001.jsonl"


def test_companion_round_trip_and_fractional_confusion(tmp_path):
    root, research, _ = make_grid(tmp_path)
    output=tmp_path/"samples.zip"
    header=samples.export_samples(root,research,output)
    assert header["sample_export_schema_version"] == 2
    assert header["observed_epochs"]==2 and header["observed_samples"]==8
    out=tmp_path/"analysis"
    summary=samples.analyze_samples(research,output,out)
    assert summary["sample_repetition_count"]==4 and summary["phase_sample_count"]==8
    assert summary["spike_summary_count"]>0
    import csv
    with (out/"expected_confusion.csv").open() as f:
        rows=list(csv.DictReader(f))
    gg=next(r for r in rows if r["phase"]=="selected" and r["true_class"]=="G" and r["predicted_class"]=="G")
    gh=next(r for r in rows if r["phase"]=="selected" and r["true_class"]=="G" and r["predicted_class"]=="H")
    assert float(gg["expected_count"])==.5
    assert float(gh["expected_count"])==1
    assert float(gg["expected_fraction"])==.25
    with (out/"sample_spike_summary.csv").open() as f:
        spike_rows=list(csv.DictReader(f))
    all_samples=next(r for r in spike_rows if r["phase"]=="selected" and r["group"]=="all")
    assert float(all_samples["hidden_spikes_mean"])==4.
    assert float(all_samples["output_spikes_mean"])==4.
    assert float(all_samples["emitted_spikes_mean"])==8.
    with pytest.raises(FileExistsError):
        samples.export_samples(root,research,output)
    with pytest.raises(ValueError,match="outside source"):
        samples.export_samples(root,research,root/"bad.zip")


@pytest.mark.parametrize("error,match", [
    ("missing_epoch","epoch count"), ("duplicate_id","Invalid sample IDs"),
    ("wrong_score","correctness or margin"), ("wrong_split","metadata mismatch"),
    ("wrong_membership","membership/labels changed"), ("same_class_swap","membership/labels changed"),
    ("wrong_preprocessing","metadata mismatch"), ("test_field","Unexpected local"),
    ("truncated","Incomplete sample journal"),
])
def test_companion_rejects_bad_sample_records(tmp_path,error,match):
    root,research,p=make_grid(tmp_path)
    rows=[json.loads(line) for line in p.read_text().splitlines()]
    if error=="missing_epoch":
        rows.pop()
    elif error=="duplicate_id":
        rows[1]["sample_ids"][0]=rows[1]["sample_ids"][1]
    elif error=="wrong_score":
        rows[1]["scores"][0][0]=10
    elif error=="wrong_split":
        rows[1]["split_fingerprint"]="ordered-source-membership-v2:"+"c"*64
    elif error=="wrong_membership":
        rows[1]["sample_ids"][0]=999
    elif error=="same_class_swap":
        rows[1]["sample_ids"][0], rows[1]["sample_ids"][1] = rows[1]["sample_ids"][1], rows[1]["sample_ids"][0]
    elif error=="wrong_preprocessing":
        rows[1]["preprocessing_identifier"] = "c"*64
    elif error=="test_field":
        rows[1]["test_accuracy"]=.5
    p.write_text("\n".join(map(json.dumps,rows))+("" if error=="truncated" else "\n"))
    with pytest.raises(ValueError,match=match):
        samples.export_samples(root,research,tmp_path/"bad.zip")


def test_capture_is_opt_in(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES",raising=False)
    assert runner.build_plan(runner.parse_arguments(["--letters","G","H","I","--cpu"]))["fixed_parameters"]["validation_samples"] is False
    assert runner.build_plan(runner.parse_arguments(["--letters","G","H","I","--cpu","--validation-samples"]))["fixed_parameters"]["validation_samples"] is True


def test_reader_preserves_historical_v1_companion(tmp_path):
    root, research, journal = make_grid(tmp_path)
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    with zipfile.ZipFile(research) as z:
        manifest = json.loads(z.read("manifest.json"))
        members = {k: z.read(k) for k in aggregate.MEMBERS}
    rows = [json.loads(line) for line in members["epochs.jsonl"].splitlines()]
    for record, row in zip(records, rows):
        record["sample_schema_version"] = 1
        for key in ("sample_id_kind", "preprocessing_identifier", "classification_window_steps"):
            record.pop(key)
        for obj in (record, row):
            obj["split_fingerprint"] = "filtered-membership-v1:fixture"
            obj["dataset_identifier"] = "stat-v1:fixture"
    journal.write_text("".join(json.dumps(r)+"\n" for r in records))
    members["epochs.jsonl"] = "\n".join(map(json.dumps, rows)).encode()
    manifest["sha256"] = {k: hashlib.sha256(raw).hexdigest() for k,raw in members.items()}
    with zipfile.ZipFile(research, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        for k, raw in members.items():
            z.writestr(k, raw)
    companion = tmp_path/"historical.zip"
    assert samples.export_samples(root,research,companion)["sample_export_schema_version"] == 1
    assert samples.analyze_samples(research,companion,tmp_path/"analysis")["sample_repetition_count"] == 4


def test_same_class_reordered_loader_rejected_before_forward(monkeypatch):
    _, _, _, ds, params = example()
    def loader(*args, **kwargs):
        kwargs.pop("shuffle")
        kwargs.update(num_workers=0, pin_memory=False, sampler=[1, 0, 2, 3])
        return DataLoader(*args, **kwargs)
    monkeypatch.setattr(evaluation, "DataLoader", loader)
    monkeypatch.setattr(evaluation, "run_snn", lambda **kw: pytest.fail("Wrong source-row order must fail before forward"))
    with pytest.raises(ValueError, match="source-row order"):
        evaluation.compute_classification_accuracy(ds, [], params, diagnostics={},
                                                   return_predictions=False, sample_callback=lambda _: None)


def test_wrong_selection_purpose_rejected():
    _, _, _, ds, params = example()
    with pytest.raises(ValueError, match="validation selection"):
        evaluation.compute_classification_accuracy(ds, [], {**params, "rng_evaluation_purpose":"test_final"},
                                                   diagnostics={}, sample_callback=lambda _: None)
