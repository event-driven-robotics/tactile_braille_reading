"""Guard the supported neuron dynamics for the e-prop recursions."""
import pytest

from utils.train_snn import _validate_eprop_decay_mode


@pytest.mark.parametrize("mode", ["frenkel", "bellec"])
@pytest.mark.parametrize("unsupported, message", [
    ("linear_decay", "requires exponential membrane decay"),
    ("synapse", "two-state synaptic-current"),
])
def test_eprop_rejects_unsupported_dynamics(mode, unsupported, message):
    params = {"eprop": True, "eprop_mode": mode, unsupported: True}
    with pytest.raises(ValueError, match=message):
        _validate_eprop_decay_mode(params)


@pytest.mark.parametrize("mode", ["frenkel", "bellec"])
def test_eprop_allows_exponential_decay(mode):
    _validate_eprop_decay_mode({
        "eprop": True, "eprop_mode": mode, "linear_decay": False, "synapse": False
    })


def test_bptt_still_allows_linear_decay():
    _validate_eprop_decay_mode({"eprop": False, "linear_decay": True})
