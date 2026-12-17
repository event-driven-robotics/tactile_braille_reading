"""Data splitting and metric aggregation with small synthetic datasets."""
import pickle

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils.data_loader import load_and_extract
from utils import validate_snn as validation


@pytest.mark.parametrize("encoding", ["mechanoreceptor", "sigma-delta"])
@pytest.mark.parametrize("use_validation", [False, True])
def test_stratified_disjoint_splits(tmp_path, encoding, use_validation):
    # Encode a unique trial ID as an 8-bin spike pattern. A second channel
    # records its class so feature/label misalignment is also detectable.
    letters = ["B", "A"]  # Deliberately non-alphabetical class mapping.
    ids = list(range(1, 101))
    classes = [int(i > 50) for i in ids]
    labels = [letters[c] for c in classes]
    times = [[(b + 0.1) / 1000 for b in range(7) if i & (1 << b)] for i in ids]
    second = [[0.0071] if c else [] for c in classes]
    if encoding == "mechanoreceptor":
        def events(t):
            return np.array([[v, 1] for v in t], dtype=float).reshape(-1, 2)
        payload = {
            "letter": labels, "taxel_data": [np.zeros((1, 1)) for _ in ids],
            "fa_spikes": [events(t) for t in times],
            "sa_spikes": [events(t) for t in second],
        }
    else:
        payload = {"letter": labels, "events": [[[a, b]] for a, b in zip(times, second)]}
    filename = tmp_path / "synthetic.pkl"
    with filename.open("wb") as handle:
        pickle.dump(payload, handle)
    params = {
        "max_time": 8, "time_bin_size": 1, "encoding_type": encoding,
        "selected_channels": [0], "dtype_torch": torch.float64,
        "validation": use_validation, "debug": False, "split_seed": 42,
        # This historical fixture deliberately uses one-based FA/SA row IDs.
        "source_channel_base": 1 if encoding == "mechanoreceptor" else None,
        "source_schema_provenance": "synthetic historical one-based fixture",
    }
    train, val, test, all_labels = load_and_extract(params, str(filename), letters)
    # Unrelated random draws must not alter fixed train/validation/test membership.
    rng = np.random.get_state()
    try:
        np.random.seed(1234)
        np.random.random(100)
        repeated = load_and_extract(dict(params), str(filename), letters)
    finally:
        np.random.set_state(rng)
    for first, second in zip((train, val, test), repeated[:3]):
        if first is None:
            assert second is None
        else:
            for a, b in zip(first.tensors, second.tensors):
                assert torch.equal(a, b)
    assert len(all_labels) == 100
    assert params["nb_inputs"] == 2 and params["data_steps"] == 8
    assert params["time_step"] == pytest.approx(0.001)
    if use_validation:
        assert val is not None
        splits = [(train, 70), (val, 20), (test, 10)]
    else:
        assert val is None
        splits = [(train, 80), (test, 20)]

    seen = set()
    for dataset, count in splits:
        features, targets = dataset.tensors
        assert features.shape == (count, 8, 2)
        assert features.dtype == torch.float64 and targets.dtype == torch.long
        assert torch.bincount(targets, minlength=2).tolist() == [count // 2] * 2
        recovered = (features[:, :7, 0] * (2 ** torch.arange(7))).sum(dim=1).long()
        assert torch.equal(targets, (recovered > 50).long())
        assert torch.equal(targets, features[:, 7, 1].long())
        values = set(recovered.tolist())
        assert len(values) == count and seen.isdisjoint(values)
        seen.update(values)
    assert seen == set(ids)


def test_accuracy_weights_unequal_batches_by_sample(monkeypatch):
    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, pin_memory=False)
        return DataLoader(*args, **kwargs)

    monkeypatch.setattr(validation, "DataLoader", loader)

    # Three known predictions, two correct in the first batch and one wrong
    # in the shorter final batch. The correct accuracy is 2/3, not 1/2.
    def known_forward(inputs, layers, params):
        # D27 requires complete finite hidden/readout histories.
        hidden = torch.zeros_like(inputs)
        return inputs, [hidden, hidden, inputs]

    monkeypatch.setattr(validation, "run_snn", known_forward)
    inputs = torch.tensor([[[1., 0.]], [[0., 1.]], [[1., 0.]]])
    labels = torch.tensor([0, 1, 1])
    params = {
        "device": torch.device("cpu"), "batch_size": 2, "eprop": False,
        "delayed_output": None, "random_tie_breaking": False,
    }
    accuracy, true, predicted = validation.compute_classification_accuracy(
        TensorDataset(inputs, labels), [], params
    )
    assert accuracy == pytest.approx(2 / 3)
    np.testing.assert_array_equal(np.concatenate(true), [0, 1, 1])
    np.testing.assert_array_equal(np.concatenate(predicted), [0, 1, 0])
