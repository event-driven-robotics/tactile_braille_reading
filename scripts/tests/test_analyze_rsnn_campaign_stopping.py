"""Synthetic tests only; actual campaign replay is operator-local."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_rsnn_campaign_stopping import (
    ACC, SPIKES, DIAGNOSTICS, best_indices, compare_prefix, rankings,
    replay_pruning, summarize_repetitions, top_set,
)


def history(cell, seed, a):
    return pd.DataFrame(dict(cell_id=cell, seed=seed, epoch=range(1, len(a)+1),
                             learning_rate=.03, reg_spikes=.0015, reg_neurons=.02,
                             **{ACC: a, SPIKES: np.arange(len(a))+100,
                                **{v: np.full(len(a), .5) for v in DIAGNOSTICS.values()}}))


def test_latest_tied_selection_and_regret():
    d = history("a", 42, [.1, .5, .5, .8, .8])
    assert best_indices(d[ACC].to_numpy()) == (3, 4)
    r = compare_prefix(d, 3, "plateau", "test")
    assert r["retained_epoch"] == 3 and r["full_selected_epoch"] == 5
    assert r["regret"] == pytest.approx(.3)
    assert r["saved_epochs"] == 2 and r["spike_delta"] == -2


def test_tied_checkpoint_spike_delta_without_accuracy_regret():
    d = history("a", 42, [.1, .8, .8])
    r = compare_prefix(d, 2, "oracle", "oracle")
    assert r["regret"] == 0 and r["spike_delta"] == -1


def test_top_set_boundary_ties():
    assert top_set(pd.Series({"a": 3, "b": 2, "c": 2, "d": 1}), 2) == {"a", "b", "c"}


def test_rankings_require_all_seeds_and_full_recovery():
    rows = []
    for i in range(10):
        for seed in (42, 43, 44):
            rows.append(dict(cell_id=str(i), seed=seed, full_accuracy=i/10,
                             retained_accuracy=i/10, full_spikes=100, retained_spikes=100))
    d = pd.DataFrame(rows)
    r, q = rankings(d)
    assert r["spearman"] == pytest.approx(1) and r["top10_recovery"] == 1
    assert r["winner_full_regret_pp"] == 0 and len(q) == 10
    with pytest.raises(ValueError, match="three seeds"):
        rankings(d.iloc[1:])


def test_pruning_causal_and_all_seed_ties():
    histories = {}
    for seed in (42, 43, 44):
        histories["a", seed] = history("a", seed, [.2]*10 + [.9]*20)
        histories["b", seed] = history("b", seed, [.4]*30)
        histories["c", seed] = history("c", seed, [.4]*30)
    stopped, active, rows = replay_pruning(histories, [(10, 1)])
    assert active == {"b", "c"} and stopped == {"a": 10, "b": 30, "c": 30}
    for seed in (42, 43, 44):
        histories["a", seed].loc[10:, ACC] = 0
    assert replay_pruning(histories, [(10, 1)]) == (stopped, active, rows)


def test_false_stop_denominators():
    d = history("a", 42, [.1]*20 + [.9]*10)
    a = compare_prefix(d, 20, "plateau", "test")
    b = compare_prefix(d, 30, "full_budget", "test")
    m = summarize_repetitions(pd.DataFrame([a, b]))
    assert m["gt5pp_count"] == 1 and m["gt5pp_fraction_all"] == .5
    assert m["gt5pp_fraction_stopped"] == 1
    assert np.isnan(summarize_repetitions(pd.DataFrame([b]))["any_fraction_stopped"])
