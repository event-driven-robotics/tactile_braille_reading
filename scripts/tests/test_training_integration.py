"""Tiny real CPU training runs: optimizer, validation and checkpoint contracts."""
from pathlib import Path
import copy

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts import braille_reading_rsnn as cli
from utils import train_snn as training
from utils import validate_snn as validation
from utils.snn import run_snn
from utils.data_loader import _feature_maps, _identity
from utils.rsnn_checkpoint import capture_model, save_model_checkpoint, load_model_checkpoint, restore_model


def _params(mode, bits):
    params = cli.parse_arguments([])
    params.update(
        device=torch.device("cpu"), dtype_torch=torch.float64, cuda=False,
        eprop=mode != "bptt", eprop_mode="bellec" if mode == "bellec" else "frenkel",
        quantize_weights=bits, selected_channels=[0], letters=["A", "B"],
        nb_hidden=2, nb_input_copies=1, batch_size=4, epochs=8,
        data_steps=6, time_step=0.001, tau_mem=0.001 / np.log(2),
        tau_mem_rec=0.001 / np.log(2), spike_threshold=0.5,
        threshold_noise_std=0.0, soft_reset=True, ref_per_timesteps=None,
        delayed_output=None, learning_rate=0.10, gamma=2.0,
        reg_spikes=0.0, reg_neurons=0.0, train_rec_rec=False,
        validation=True, debug=False,
    )
    return params


def _weights():
    return {
        "rec_ff_weights": np.array([[0.80, 0.02], [0.02, 0.80]]),
        "rec_rec_weights": np.array([[0.0, 0.10], [0.10, 0.0]]),
        "out_weights": np.array([[0.30, 0.26], [0.26, 0.30]]),
    }


def _dataset():
    labels = torch.tensor([0, 1, 0, 1])
    spikes = torch.nn.functional.one_hot(labels, num_classes=2).to(torch.float64)
    spikes = spikes[:, None, :].repeat(1, 6, 1)
    return TensorDataset(spikes, labels)


@pytest.fixture
def cpu_loaders(monkeypatch):
    # Use real DataLoader iteration without creating worker processes for
    # every tiny batch. Keep the actual training/evaluation code unchanged.
    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, pin_memory=False)
        return DataLoader(*args, **kwargs)

    monkeypatch.setattr(training, "DataLoader", loader)
    monkeypatch.setattr(validation, "DataLoader", loader)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("mode", ["bptt", "bellec", "frenkel"])
@pytest.mark.parametrize("bits", [None, 4])
def test_real_training_and_checkpoint_roundtrip(mode, bits, cpu_loaders, monkeypatch, tmp_path):
    params = _params(mode, bits)
    initial = _weights()
    train_set, val_set, test_set = _dataset(), _dataset(), _dataset()
    callbacks, selected, steps = [], [], []
    actual_accuracy = training.compute_classification_accuracy
    actual_step = torch.optim.Adamax.step

    def observe_accuracy(dataset, layers, params, **kwargs):
        assert dataset is not test_set, "Held-out test data used during training"
        result = actual_accuracy(dataset, layers, params, **kwargs)
        if kwargs.get("return_predictions", True):
            assert sum(len(batch) for batch in result[1]) == len(dataset)
        else:
            assert not result[1] and not result[2]
        if dataset is val_set:
            selected.append((float(result[0]), training.save_weights(layers)))
        return result

    def observe_step(optimizer, *args, **kwargs):
        for group in optimizer.param_groups:
            for weight in group["params"]:
                assert weight.dtype == torch.float64 and weight.is_leaf
                assert weight.grad is not None
                assert torch.isfinite(weight.grad).all()
        steps.append(1)
        return actual_step(optimizer, *args, **kwargs)

    if mode != "bptt" and bits is not None:
        actual_grads = training.grads_batch

        def observe_gradients(**kwargs):
            m = (1 << (bits - 1)) - 1
            targets = kwargs["grad_targets"]
            assert targets is not None
            for key, master in zip(("input_math_weights", "recurrent_math_weights", "readout_math_weights"), targets):
                proxy = kwargs[key]
                assert proxy is not master
                expected = np.rint(np.clip(master.detach().numpy(), -1, 1) * m) / m
                np.testing.assert_array_equal(proxy.detach().numpy(), expected)
            return actual_grads(**kwargs)

        monkeypatch.setattr(training, "grads_batch", observe_gradients)

    monkeypatch.setattr(training, "compute_classification_accuracy", observe_accuracy)
    monkeypatch.setattr(torch.optim.Adamax, "step", observe_step)
    losses, accuracy, best, _, saved_initial = training.build_and_train(
        params, train_set, test_set, resume_weights=initial, ds_validation=val_set,
        model_callback=lambda selection, train: callbacks.append((selection, train)),
    )
    assert len(steps) == params["epochs"]
    assert len(losses) == len(selected) == len(callbacks) == params["epochs"]
    assert np.isfinite(losses).all()
    assert losses[-1] < losses[0], "Controlled two-class problem should learn"
    assert np.isfinite(accuracy).all()
    np.testing.assert_allclose(accuracy[1], [value for value, _ in selected])
    np.testing.assert_allclose(callbacks, list(zip(accuracy[1], accuracy[0])))

    # The latest epoch wins ties, matching the documented selection logic.
    best_epoch = max(range(len(selected)), key=lambda i: (selected[i][0], i))
    best_weights = training.save_weights(best)
    for name in initial:
        np.testing.assert_array_equal(saved_initial[name], initial[name])
        np.testing.assert_array_equal(best_weights[name], selected[best_epoch][1][name])
    np.testing.assert_array_equal(best_weights["rec_rec_weights"], initial["rec_rec_weights"])
    assert not np.array_equal(best_weights["out_weights"], initial["out_weights"])
    if bits is not None:
        # The optimizer must not replace the floating-point master with its grid.
        exported = training.save_weights(best, quantize_weights=bits)
        assert not np.array_equal(exported["out_weights"], best_weights["out_weights"])

    # Use the versioned production checkpoint and explicitly declared synthetic identity.
    feature, expanded = _feature_maps("fa-sa-rows", [0], 1)
    mapping = dict(version="rsnn-event-grid-v1", layout="fa-sa-rows", channel_base=0,
                   source_channel_base=0, time_unit="seconds", time_origin="trial-relative",
                   time_boundary="decimal-shortest-roundtrip-half-open-floor",
                   max_time_ms=6, bin_ms=1, steps=6, simulation_horizon_ms=6,
                   selected_taxels=[0], feature_map=feature, expanded_feature_map=expanded,
                   class_map=[dict(class_id=0, letter="A"), dict(class_id=1, letter="B")])
    params.update(preprocessing=mapping, preprocessing_identifier=_identity(mapping),
                  dataset_identifier="sha256:"+"a"*64, split_seed=42,
                  split_fingerprint="ordered-source-membership-v2:"+"b"*64)
    model_dir = tmp_path / "models" / "run"
    model_dir.mkdir(parents=True)
    checkpoint = model_dir / "best_model_test.pt"
    with torch.no_grad():
        reference, traces = run_snn(test_set.tensors[0], best, params)
        save_model_checkpoint(checkpoint, capture_model(best, params, 1))
        selected_checkpoint = load_model_checkpoint(checkpoint)
        restored = restore_model(selected_checkpoint, params)
        output, restored_traces = run_snn(test_set.tensors[0], restored, params)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    for expected, actual in zip(traces, restored_traces):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Exercise the production resume helpers and verify all matrices round-trip.
    loaded_weights = training.load_weights_from_model(str(checkpoint))
    for name, value in best_weights.items():
        np.testing.assert_array_equal(loaded_weights[name], value)
    fresh = training.copy_layers(restored)
    with torch.no_grad():
        fresh[0].ff_weights.zero_()
        fresh[0].rec_weights.zero_()
        fresh[1].ff_weights.zero_()
        training.apply_resume_weights(fresh, selected_checkpoint, params)
        resumed_output, _ = run_snn(test_set.tensors[0], fresh, params)
    torch.testing.assert_close(resumed_output, reference, rtol=0, atol=0)
    final_accuracy, true, predicted = validation.compute_classification_accuracy(
        test_set, restored, params
    )
    assert sum(map(len, true)) == sum(map(len, predicted)) == len(test_set)
    assert final_accuracy == pytest.approx(np.mean(np.concatenate(true) == np.concatenate(predicted)))

    # Matched new training from the same master tensors. The checkpoint route
    # must start a fresh Adamax/RNG schedule, not continue selected-epoch state.
    warm_params = copy.deepcopy(params)
    warm_params.update(epochs=1, rng_master_seed=987)
    baseline_params = copy.deepcopy(warm_params)
    baseline_params.pop("preprocessing")
    baseline_params.pop("preprocessing_identifier")
    warm = training.build_and_train(warm_params, train_set, test_set,
                                    resume_weights=selected_checkpoint, ds_validation=val_set)
    baseline = training.build_and_train(baseline_params, train_set, test_set,
                                        resume_weights=loaded_weights, ds_validation=val_set)
    np.testing.assert_array_equal(warm[0], baseline[0])
    np.testing.assert_array_equal(warm[1], baseline[1])
    for key in loaded_weights:
        np.testing.assert_array_equal(warm[4][key], loaded_weights[key])
        np.testing.assert_array_equal(baseline[4][key], loaded_weights[key])
        np.testing.assert_array_equal(training.save_weights(warm[2])[key],
                                      training.save_weights(baseline[2])[key])
    assert warm_params["rng_training_state"] == baseline_params["rng_training_state"]



def test_selects_earlier_best_validation_epoch(cpu_loaders, monkeypatch):
    """Later weight updates must not overwrite an earlier best checkpoint."""
    params = _params("bellec", None)
    params["epochs"] = 3
    train_set, val_set, test_set = _dataset(), _dataset(), _dataset()
    actual_accuracy = training.compute_classification_accuracy
    scores = iter([0.75, 0.25, 0.50])
    snapshots = []

    def observe_accuracy(dataset, layers, params, **kwargs):
        assert dataset is not test_set
        if dataset is val_set:
            snapshots.append(training.save_weights(layers))
            return next(scores), [], []
        return actual_accuracy(dataset, layers, params, **kwargs)

    monkeypatch.setattr(training, "compute_classification_accuracy", observe_accuracy)
    _, history, best, _, _ = training.build_and_train(
        params, train_set, test_set, resume_weights=_weights(), ds_validation=val_set
    )
    assert history[1] == [0.75, 0.25, 0.50]
    for name, value in training.save_weights(best).items():
        np.testing.assert_array_equal(value, snapshots[0][name])
    assert not np.array_equal(snapshots[0]["out_weights"], snapshots[-1]["out_weights"])


def test_expected_accuracy_train_evaluation_cadence_preserves_optimization(cpu_loaders, monkeypatch):
    """Skipping training inference must not alter seeded CPU optimization or validation."""
    train_set, val_set, test_set = _dataset(), _dataset(), _dataset()
    actual_accuracy = training.compute_classification_accuracy
    counts = {"train": 0, "validation": 0}

    def observe_accuracy(dataset, layers, params, **kwargs):
        assert dataset is not test_set
        counts["train" if dataset is train_set else "validation"] += 1
        return actual_accuracy(dataset, layers, params, **kwargs)

    monkeypatch.setattr(training, "compute_classification_accuracy", observe_accuracy)
    results = []
    for interval, expected_train_calls, telemetry_enabled in [(0, 0, False), (1, 3, False), (5, 1, False), (0, 0, True)]:
        params = _params("bptt", 4)
        params.update(epochs=3, train_eval_interval=interval, weight_telemetry=telemetry_enabled,
                      evaluation_metric="expected_accuracy", random_tie_breaking=True)
        counts.update(train=0, validation=0)
        history = {}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            losses, accuracy, best, _, _ = training.build_and_train(
                params, train_set, test_set, resume_weights=_weights(),
                ds_validation=val_set, metric_history=history,
            )
        assert counts == {"train": expected_train_calls, "validation": 3}
        mask = np.asarray(history["train_epoch_evaluated"], dtype=bool)
        assert int(mask.sum()) == expected_train_calls
        assert np.isnan(np.asarray(history["train_epoch_accuracy"])[~mask]).all()
        if telemetry_enabled:
            assert len(history["weight_input_effective_changed_fraction"]) == 3
            assert all(0 <= v <= 1 for v in history["weight_input_effective_changed_fraction"])
        else:
            assert "weight_input_effective_changed_fraction" not in history
        results.append((losses, accuracy, training.save_weights(best)))
    for losses, accuracy, weights in results[1:]:
        np.testing.assert_array_equal(losses, results[0][0])
        np.testing.assert_array_equal(accuracy, results[0][1])
        for name, value in weights.items():
            np.testing.assert_array_equal(value, results[0][2][name])


@pytest.mark.parametrize("bits,train_recurrent", [(None,False),(4,True)])
def test_gradient_telemetry_preserves_actual_bptt_updates(cpu_loaders, monkeypatch, bits, train_recurrent):
    train_set, val_set, test_set = _dataset(), _dataset(), _dataset()
    results = []
    actual_step = torch.optim.Adamax.step
    steps = []
    def observe(optimizer, *args, **kwargs):
        steps.append([w.grad.detach().clone() for g in optimizer.param_groups for w in g["params"]])
        return actual_step(optimizer,*args,**kwargs)
    monkeypatch.setattr(torch.optim.Adamax,"step",observe)
    for interval in (0, 3):
        params = _params("bptt",bits)
        params.update(epochs=4, batch_size=2, train_eval_interval=0,
                      evaluation_metric="expected_accuracy", random_tie_breaking=True,
                      reg_spikes=.0015, reg_neurons=.01, train_rec_rec=train_recurrent,
                      gradient_sample_interval=interval)
        history = {}
        steps.clear()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            losses, accuracy, best, _, _ = training.build_and_train(
                params, train_set,test_set,resume_weights=_weights(),
                ds_validation=val_set,metric_history=history)
        results.append((losses,accuracy,training.save_weights(best),list(steps),history))
    a,b=results
    np.testing.assert_array_equal(a[0],b[0])
    np.testing.assert_array_equal(a[1],b[1])
    for key in a[2]:
        np.testing.assert_array_equal(a[2][key],b[2][key])
    assert len(a[3])==len(b[3])==8
    for step_a,step_b in zip(a[3],b[3]):
        for ga,gb in zip(step_a,step_b):
            torch.testing.assert_close(ga,gb,rtol=0,atol=0)
    for key in a[4]:
        if not key.startswith("timing_"):
            np.testing.assert_equal(a[4][key],b[4][key])
    hist=b[4]
    assert hist["gradient_sampled"]==[True,False,True,True]
    assert "gradient_sampled" not in a[4]
    mask=np.array(hist["gradient_sampled"])
    assert np.isnan(np.asarray(hist["gradient_batch_index"])[~mask]).all()
    assert np.asarray(hist["gradient_batch_index"])[mask].tolist()==[1,1,1]
    assert np.asarray(hist["gradient_batch_size"])[mask].tolist()==[2,2,2]
    if not train_recurrent:
        assert np.isnan(hist["gradient_recurrent_total_l2_norm"]).all()
    for matrix in (("input","recurrent","output") if train_recurrent else ("input","output")):
        total=np.asarray(hist[f"gradient_{matrix}_total_l2_norm"])[mask]
        residual=np.asarray(hist[f"gradient_{matrix}_sum_residual_l2_norm"])[mask]
        assert np.all(residual <= 1e-10 + 1e-8 * total)
    assert np.asarray(hist["gradient_output_l2_l2_norm"])[mask].tolist()==[0,0,0]


def test_gradient_telemetry_rejects_eprop(cpu_loaders):
    params=_params("bellec",None)
    params["gradient_sample_interval"]=1
    with pytest.raises(ValueError,match="requires BPTT"):
        training.build_and_train(params,_dataset(),_dataset(),resume_weights=_weights(),
                                 ds_validation=_dataset(),metric_history={})


@pytest.mark.parametrize("mode", ["bptt", "bellec", "frenkel"])
def test_validation_sample_capture_preserves_seeded_optimizer_and_checkpoint(cpu_loaders, monkeypatch, tmp_path, mode):
    """Real synthetic training: no added evaluations or test access, exact same weights."""
    import json
    from utils.validation_samples import validation_sample_writer

    train_set, val_set, test_set = _dataset(), _dataset(), _dataset()
    from utils.data_loader import _identity
    val_set.validation_source_rows = (9, 3, 12, 4)
    actual_accuracy = training.compute_classification_accuracy
    counts = {"train":0,"validation":0}
    def observe(dataset, layers, params, **kwargs):
        assert dataset is not test_set
        counts["train" if dataset is train_set else "validation"] += 1
        assert kwargs.get("sample_callback") is None or dataset is val_set
        return actual_accuracy(dataset, layers, params, **kwargs)
    monkeypatch.setattr(training, "compute_classification_accuracy", observe)
    results = []
    journal = tmp_path/"validation_samples_rep_001.jsonl"
    for enabled in (False, True):
        params = _params(mode, 4)
        ordered = {"train":[0,1,2], "validation":list(val_set.validation_source_rows)}
        params.update(epochs=3, train_eval_interval=1, evaluation_metric="expected_accuracy",
                      random_tie_breaking=True, validation_samples=enabled,
                      split_source_rows=ordered, dataset_identifier="sha256:"+"a"*64,
                      preprocessing_identifier="b"*64, repetition_seed=7,
                      split_fingerprint="ordered-source-membership-v2:"+_identity(dict(dataset="a"*64, classes=params["letters"], ordered=ordered)))
        counts.update(train=0, validation=0)
        history = {}
        kwargs = {}
        if enabled:
            kwargs["validation_sample_callback"] = validation_sample_writer(journal,val_set,params,1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            losses, accuracy, best, _, _ = training.build_and_train(
                params, train_set, test_set,
                ds_validation=val_set, metric_history=history, **kwargs)
        assert counts == {"train":3,"validation":3}
        if not enabled:
            assert not journal.exists()
        results.append((losses, accuracy, training.save_weights(best), history))
    np.testing.assert_array_equal(results[0][0],results[1][0])
    np.testing.assert_array_equal(results[0][1],results[1][1])
    for name,value in results[0][2].items():
        np.testing.assert_array_equal(value,results[1][2][name])
    for key,value in results[0][3].items():
        if not key.startswith("timing_"):
            np.testing.assert_equal(value,results[1][3][key])
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [1,2,3]
    assert all(r["sample_ids"]==list(val_set.validation_source_rows) for r in rows)
    assert all(r["sample_schema_version"] == 2 for r in rows)
    assert all(r["score_type"] == ("output_spike_count" if mode == "bptt" else "summed_membrane_softmax") for r in rows)
    np.testing.assert_array_equal([np.mean(r["expected_correctness"]) for r in rows],results[1][1][1])


@pytest.mark.parametrize("backend", ["ordinary", "nni"])
@pytest.mark.parametrize("explicit", [False, True])
def test_resume_research_instrumentation_is_per_invocation(tmp_path, monkeypatch, backend, explicit):
    """Saved instrumentation must not unexpectedly enable capture on a new invocation."""
    import json
    import runpy
    import sys
    from utils import gradient_telemetry
    from utils import nni_braille_reading_rsnn as pipeline

    model = tmp_path / "models" / "old"
    results = tmp_path / "results" / "old"
    model.mkdir(parents=True)
    results.mkdir(parents=True)
    (model/"best_model_fixture.pt").touch()
    (results/"experiment_parameters.json").write_text(json.dumps({
        "gradient_sample_interval": 7, "validation_samples": True,
        "eprop": False, "validation": True, "evaluation_metric": "expected_accuracy"}))
    argv = ["--model_path", str(model.parent), "--results_path", str(results.parent),
            "--resume-run-id", "old"]
    if explicit:
        argv += ["--gradient-sample-interval", "3", "--validation-samples"]
    else:
        argv += ["--inference-only"]

    class ObservedConfiguration(Exception):
        pass

    def observe(params):
        assert params["gradient_sample_interval"] == (3 if explicit else 0)
        assert params["validation_samples"] is explicit
        assert params["inference_only"] is (not explicit)
        raise ObservedConfiguration()

    monkeypatch.setattr(gradient_telemetry, "validate_gradient_interval", observe)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "")
    with pytest.raises(ObservedConfiguration):
        if backend == "ordinary":
            monkeypatch.setattr(sys, "argv", [str(cli.__file__), *argv])
            runpy.run_path(str(cli.__file__), run_name="__main__")
        else:
            pipeline.run_training(argv=argv)
