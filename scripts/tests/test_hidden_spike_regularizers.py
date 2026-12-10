"""Regression tests for batch-normalized hidden-spike regularization."""
import pytest
import torch

from utils.train_snn import hidden_spike_regularizers


def test_regularizer_values_and_gradients():
    # Three hidden neurons, two samples, three timesteps.
    spikes = torch.tensor(
        [[[1., 0., 1.], [1., 0., 1.], [0., 0., 1.]],
         [[0., 1., 0.], [0., 1., 0.], [0., 0., 0.]]],
        dtype=torch.float64, requires_grad=True,
    )
    l1, l2 = hidden_spike_regularizers(spikes)
    # Counts [[2,0,3],[0,2,0]], neuron means [1,1,1.5].
    assert l1.item() == pytest.approx(7 / 6)
    assert l2.item() == pytest.approx(4.25 / 3)
    l1_grad, = torch.autograd.grad(l1, spikes, retain_graph=True)
    l2_grad, = torch.autograd.grad(l2, spikes)
    torch.testing.assert_close(l1_grad, torch.full_like(spikes, 1 / 6))
    expected = torch.tensor([1 / 3, 1 / 3, 1 / 2], dtype=spikes.dtype)
    torch.testing.assert_close(l2_grad, expected.expand_as(spikes))


@pytest.mark.parametrize("copies", [1, 2, 5, 64])
def test_regularizers_invariant_to_batch_replication(copies):
    spikes = torch.tensor([[[1., 0., 1.]], [[0., 1., 0.]]],
                          dtype=torch.float64, requires_grad=True)
    l1, l2 = hidden_spike_regularizers(spikes)
    baseline_grad, = torch.autograd.grad(l1 + l2, spikes)
    duplicated = spikes.detach().repeat(copies, 1, 1).requires_grad_()
    dup_l1, dup_l2 = hidden_spike_regularizers(duplicated)
    torch.testing.assert_close(dup_l1, l1)
    torch.testing.assert_close(dup_l2, l2)
    dup_grad, = torch.autograd.grad(dup_l1 + dup_l2, duplicated)
    torch.testing.assert_close(
        dup_grad.reshape(copies, *spikes.shape).sum(dim=0), baseline_grad)


def test_l2_is_square_of_mean_not_mean_of_squares():
    spikes = torch.tensor([[[0.], [0.]], [[1.], [1.]]])
    l1, l2 = hidden_spike_regularizers(spikes)
    assert l1.item() == 1.
    assert l2.item() == 1.


def test_single_sample_and_silence():
    l1, l2 = hidden_spike_regularizers(torch.zeros(1, 4, 3))
    assert l1.item() == l2.item() == 0.
    l1, l2 = hidden_spike_regularizers(torch.ones(1, 4, 3))
    assert l1.item() == 4.
    assert l2.item() == 16.
