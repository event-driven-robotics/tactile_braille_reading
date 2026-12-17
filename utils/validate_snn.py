"""validate_snn.py

Validation and visualization utilities for spiking neural networks.

Provides functions for model evaluation, classification accuracy computation, confusion
matrix generation, network activity visualization (raster plots), and training performance
plotting. Supports analysis of recurrent spiking neural networks trained for tactile
braille letter classification with detailed metrics and diagnostic visualizations.

Key Components:
- compute_classification_accuracy: Evaluate network performance on datasets
- plot_training_performance: Visualize training/selection accuracy and loss over epochs
- plot_confusion_matrix: Generate confusion matrix heatmaps from predictions
- get_network_activity: Record spike trains from all network layers
- plot_network_activity: Create raster plots of neuronal spike activity

Visualization Features:
- Multi-run statistics (mean ± std) with best trial highlighting
- Normalized confusion matrices with accuracy metrics
- Spike raster plots for temporal activity analysis
- PDF output for publication-ready figures

Author: Simon F. Muller-Cleve
Date: January 15, 2026
"""
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sn
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from .snn import compute_winning_neuron, run_snn
from .rsnn_integrity import (check_masters, check_batch, check_activity, finite_tensors,
                             temporal_sum, probability_softmax, require_accuracy)
from .rsnn_rng import current_generator, evaluation_scope, evaluation_streams, derive_seed
from .classification_metrics import ClassificationMetrics, classification_window, expected_correctness, resolve_supervision


def compute_classification_accuracy(dataset: TensorDataset, layers: list, params: dict,
                                    *, diagnostics: dict | None = None,
                                    return_predictions: bool = True, capture: dict | None = None) -> tuple:
    """Evaluate once, optionally collecting detached multiclass diagnostics.

    Legacy accuracy is discrete prediction accuracy; expected accuracy is the
    mean uniform tie correctness. Returned predictions always follow the
    discrete prediction policy and need not reproduce expected accuracy.
    Internal expected-mode selection can omit predictions and tie draws.
    Both algorithms respect the final delayed_output classification window.
    """
    mode = params.get("evaluation_metric", "legacy_accuracy")
    if mode not in ("legacy_accuracy", "expected_accuracy"):
        raise ValueError(f"Unknown evaluation metric: {mode}")
    # Configuration errors must not be swallowed by legacy per-batch error handling.
    if "data_steps" in params:
        params = dict(params, delayed_output=resolve_supervision(params, params["data_steps"]))
    # Both metric modes use a fixed, purpose-specific evaluation replay.
    # Noise and tie streams are independent of training and of each other.
    if capture is not None:
        if capture or not return_predictions:
            raise ValueError("Capture requires an empty destination and predictions")
        params = dict(params, return_extended_recs=True)
    with evaluation_scope(params, "classification"):
        return _evaluate_classification(dataset, layers, params, diagnostics,
                                        return_predictions, mode, capture)


@torch.no_grad()
def _evaluate_classification(dataset, layers, params, diagnostics,
                             return_predictions, mode, capture=None):
    logger = logging.getLogger('braille_training')
    generator = DataLoader(dataset=dataset, batch_size=params["batch_size"], pin_memory=True,
                           shuffle=False, num_workers=4, generator=current_generator("loader"))
    if len(dataset) == 0:
        raise ValueError("Empty evaluation dataset")
    if layers:
        check_masters(layers, params, training=False)
    collector = ClassificationMetrics(eprop=params["eprop"]) if diagnostics is not None else None
    trues, preds, pending_scores, expected_batches = [], [], [], []
    seen = correct = 0
    for batch_count, (x_local, y_local) in enumerate(generator, 1):
        try:
            if x_local.numel() == 0 or y_local.numel() == 0:
                raise ValueError("Empty evaluation batch.")
            x_local, y_local = x_local.to(params["device"]), y_local.to(params["device"])
            check_batch(x_local, y_local, params, layers, training=False)
            readout_activity, recs = run_snn(inputs=x_local, layers=layers, params=params)
            check_activity(readout_activity, recs, x_local, params, layers)
            if bool((y_local >= readout_activity.shape[-1]).any()):
                raise ValueError("Target class ID out of range")
            classification_activity = probability_softmax(recs[2]) if params["eprop"] else readout_activity
            classification_activity = classification_window(classification_activity, resolve_supervision(params, classification_activity.shape[1]))
            if mode == "legacy_accuracy":
                scores, predictions = compute_winning_neuron(classification_activity, params=params)
                finite_tensors([("scores",scores)], "evaluation")
                if predictions.dtype != torch.long or bool(((predictions < 0) | (predictions >= scores.shape[1])).any()):
                    raise ValueError("Invalid predicted class ID")
                if y_local.shape != predictions.shape:
                    raise RuntimeError("Prediction and label shape mismatch during evaluation.")
                correct += int((y_local == predictions).sum().item())
                if return_predictions:
                    trues.append(y_local.detach().cpu().numpy())
                    preds.append(predictions.detach().cpu().numpy())
            else:
                scores = temporal_sum(classification_activity)
                finite_tensors([("scores",scores)], "evaluation")
                if collector is None:
                    expected_batches.append(expected_correctness(scores, y_local))
                if return_predictions:
                    # Defer tie sampling until after all forward passes. This
                    # keeps prediction draws from changing later noisy scores.
                    pending_scores.append(scores.detach().cpu())
                    trues.append(y_local.detach().cpu().numpy())
            if collector is not None:
                collector.update(scores, y_local, recs[1])
            if capture is not None:
                _capture_batch(capture, x_local, y_local, readout_activity, recs, scores, layers, params)
            seen += len(y_local)
        except Exception as exc:
            logger.error("Exception during evaluation in batch %d: %s", batch_count, exc)
            raise
    if seen == 0 or seen != len(dataset):
        raise RuntimeError("Missing samples during evaluation.")
    if mode == "expected_accuracy" and return_predictions:
        for scores, targets in zip(pending_scores, trues):
            _, predictions = compute_winning_neuron(scores.unsqueeze(1), params=params)
            predictions = predictions.numpy()
            preds.append(predictions)
            correct += int(np.sum(targets == predictions))
    metrics = collector.summarize() if collector is not None else {}
    if diagnostics is not None:
        diagnostics.update(metrics)
        if return_predictions or mode == "legacy_accuracy":
            diagnostics["accuracy_discrete"] = correct / seen
    if mode == "expected_accuracy":
        accuracy = metrics["accuracy_expected"] if collector is not None else torch.cat(expected_batches).mean().item()
        if not np.isfinite(accuracy):
            raise FloatingPointError("Non-finite expected accuracy.")
    else:
        accuracy = correct / seen
    require_accuracy(accuracy, "evaluation")
    if return_predictions and (sum(map(len,trues)) != seen or sum(map(len,preds)) != seen):
        raise RuntimeError("Incomplete evaluation predictions")
    return float(accuracy), trues, preds


def _capture_batch(destination, inputs, targets, readout, recs, scores, layers, params):
    """Copy the exact realization used for classification before next forward."""
    if len(recs) != 5:
        raise ValueError("Extended trace histories required")
    eprop = params["eprop"]
    arrays = {
        "network_input": inputs, "network_input_labels": targets,
        "spk_rec_hidden": recs[1], "mem_rec_hidden": recs[0],
        "mem_rec_readout": recs[2], "syn_rec_hidden": recs[3],
        "syn_rec_readout": recs[4], "scores": scores,
        "prob_rec_readout" if eprop else "spk_rec_readout":
            probability_softmax(recs[2]) if eprop else readout,
    }
    for name, layer in zip(("hidden", "readout"), layers):
        if name == "readout" and eprop:
            continue
        thresholds = getattr(layer, "threshold_rec", None)
        if thresholds is None or thresholds.shape != (inputs.shape[1],):
            raise ValueError(f"Missing realized {name} thresholds")
        arrays["threshold_rec_"+name] = thresholds.unsqueeze(0).expand(inputs.shape[0], -1)
        if layer.ref_per is not None and layer.ref_per > 0:
            refractory = getattr(layer, "refractory_rec", None)
            expected = (inputs.shape[0], inputs.shape[1], layer.nb_neurons)
            if refractory is None or tuple(refractory.shape) != expected or refractory.dtype != torch.bool:
                raise ValueError(f"Missing realized {name} refractory mask")
            arrays["refractory_rec_"+name] = refractory
    finite_tensors(list(arrays.items()), "trace capture")
    for name, tensor in arrays.items():
        destination.setdefault(name, []).append(tensor.detach().cpu().numpy().copy())


def capture_classification(dataset, layers, params):
    """One full forward per batch, with aligned scores, predictions and histories.

    Use a purpose distinct from summary evaluation when exporting an independent
    diagnostic realization. The caller must pass the selected repetition params.
    """
    import uuid
    batches, metrics = {}, {}
    accuracy, labels, preds = compute_classification_accuracy(
        dataset, layers, params, diagnostics=metrics, capture=batches)
    batches["trues"] = labels
    batches["preds"] = preds
    if not np.array_equal(np.concatenate(labels), np.concatenate(batches["network_input_labels"])):
        raise RuntimeError("Captured inputs/labels do not align with predictions")
    streams, enabled = evaluation_streams(params, "classification")
    metadata = dict(
        schema="rsnn-trace-v2", realization_id=uuid.uuid4().hex,
        purpose=params.get("rng_evaluation_purpose", "classification"),
        role_seeds={role: derive_seed(streams.master, role) for role in ("noise", "tie", "loader")},
        noise_enabled=enabled, evaluation_metric=params.get("evaluation_metric", "legacy_accuracy"),
        random_tie_breaking=bool(params.get("random_tie_breaking", False)),
        accuracy=float(accuracy), accuracy_discrete=float(metrics["accuracy_discrete"]),
        accuracy_expected=float(metrics["accuracy_expected"]),
        batch_sizes=[len(x) for x in labels],
        classification_window_steps=int(resolve_supervision(params, params["data_steps"]) or 0),
        readout_kind="probability" if params["eprop"] else "spikes",
    )
    return batches, metadata


def plot_training_performance(
    path: str,
    acc_train: np.ndarray,
    acc_test: np.ndarray,
    loss_train: np.ndarray,
    evaluation_label: str = "Test",
) -> None:
    """
    Visualize training performance for a single training run.

    Creates a two-panel figure showing training and model-selection accuracies
    plus training loss over epochs for a single run.

    Parameters
    ----------
    path : str
        File path (without extension) where the PDF figure will be saved
        Example: '/path/to/figures/training_performance'
        Output: '/path/to/figures/training_performance.pdf'

    acc_train : np.ndarray
        Training accuracies with shape [n_epochs]
        Values should be in range [0.0, 1.0] (converted to % internally)

    acc_test : np.ndarray
        Model-selection accuracies with shape [n_epochs]. These are validation
        accuracies when validation is enabled, otherwise test/holdout accuracies.
        Values should be in range [0.0, 1.0] (converted to % internally)

    loss_train : np.ndarray
        Training loss values with shape [n_epochs]
        Typically positive values (NLL loss + regularization)

    Returns
    -------
    None
        Saves figure to {path}.pdf and closes the figure

    Notes
    -----
    **Figure Layout:**
    - Figure size: 8x12 inches (portrait orientation)
    - Top panel: Accuracy plot (training and model-selection split)
    - Bottom panel: Loss plot (training only)

    **Top Panel (Accuracy):**
    - Y-axis: Accuracy in percentage (0-105%)
    - Solid lines for both training and model-selection accuracy
    - Colors: Blue for training, Orange/Red for the selection split
    - Legend text uses ``evaluation_label`` for the selection split

    **Bottom Panel (Loss):**
    - Y-axis: Loss value (auto-scaled)
    - Solid blue line for training loss
    - Color: Blue for training loss

    **Output Format:**
    - Saved as PDF for publication-ready vector graphics
    - Figure is closed after saving to free memory

    Examples
    --------
    >>> # Single run visualization
    >>> acc_train = np.array([0.5, 0.6, 0.7, 0.8])  # shape: [4]
    >>> acc_test = np.array([0.45, 0.55, 0.65, 0.75])
    >>> loss_train = np.array([2.0, 1.5, 1.0, 0.5])
    >>> plot_training_performance('./figures/single_run', acc_train, acc_test, loss_train)

    See Also
    --------
    plot_training_performance_repetitive_runs : For multiple training runs
    train : Function that generates the training history data
    """
    fig = plt.figure(figsize=(8, 12))
    ax = fig.add_subplot(2, 1, 1)
    # Plot training and test accuracy
    ax.plot(range(1, len(acc_train)+1),
            100*np.array(acc_train), color='blue', label="Training")
    if np.isfinite(acc_test).any():
        ax.plot(range(1, len(acc_test)+1), 100 *
                np.array(acc_test), color='orangered', label=evaluation_label)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim((0, 105))
    ax.set_title("Accuracy")
    ax.legend(loc='lower right')

    ax = fig.add_subplot(2, 1, 2)
    ax.plot(range(1, len(loss_train)+1),
            loss_train, color='blue')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim((0, np.max(loss_train)*1.1))
    ax.legend(["Training loss"])
    ax.set_title("Training loss")
    fig.align_ylabels()
    fig.tight_layout()
    fig.savefig(f"{path}.pdf")
    plt.close(fig)


def _pad_epoch_histories(histories):
    """Pad only for cross-repetition plotting; never pad persisted histories."""
    rows = list(histories)
    if rows and np.isscalar(rows[0]):
        rows = [rows]
    result = np.full((len(rows), max((len(row) for row in rows), default=0)), np.nan)
    for i, row in enumerate(rows):
        result[i, :len(row)] = row
    return result


def plot_training_performance_repetitive_runs(
    path: str,
    acc_train: np.ndarray,
    acc_test: np.ndarray,
    loss_train: np.ndarray,
    evaluation_label: str = "Test",
) -> None:
    """
    Visualize training performance with accuracy and loss plots across one or multiple runs.

    Creates a two-panel figure showing training/model-selection accuracies and
    training loss over epochs.
    For single runs, displays only that run. For multiple runs, displays mean ± standard deviation
    and highlights the best trial (highest selection accuracy).

    Parameters
    ----------
    path : str
        File path (without extension) where the PDF figure will be saved
        Example: '/path/to/figures/training_performance'
        Output: '/path/to/figures/training_performance.pdf'

    acc_train : np.ndarray
        Training accuracies with shape [n_runs, n_epochs]
        For single run: shape [1, n_epochs]
        Values should be in range [0.0, 1.0] (converted to % internally)

    acc_test : np.ndarray
        Model-selection accuracies with shape [n_runs, n_epochs]
        For single run: shape [1, n_epochs]
        Values should be in range [0.0, 1.0] (converted to % internally)

    loss_train : np.ndarray
        Training loss values with shape [n_runs, n_epochs]
        For single run: shape [1, n_epochs]
        Typically positive values (NLL loss + regularization)

    Returns
    -------
    None
        Saves figure to {path}.pdf and closes the figure

    Notes
    -----
    **Figure Layout:**
    - Figure size: 8x12 inches (portrait orientation)
    - Top panel: Accuracy plot (training and model-selection split)
    - Bottom panel: Loss plot (training only)

    **Top Panel (Accuracy):**
    - Y-axis: Accuracy in percentage (0-105%)
    - Shaded regions: ± 1 standard deviation around mean
    - Dashed lines: Mean accuracy across all runs
    - Solid lines: Best trial (trial with maximum test accuracy)
    - Colors: Blue for training, Orange/Red for the selection split
    - Legend: Shows mean, std, and best trial

    **Bottom Panel (Loss):**
    - Y-axis: Loss value (auto-scaled, starting at 0)
    - Shaded region: ± 1 standard deviation around mean
    - Dashed line: Mean loss across all runs
    - Solid line: Loss from best trial (same trial as accuracy plot)
    - Color: Blue for training loss

    **Best Trial Selection:**
    - Best trial is defined as the run with maximum selection accuracy
    - If multiple runs achieve same max, selects first occurrence
    - Both accuracy and loss plots show data from this same trial

    **Output Format:**
    - Saved as PDF for publication-ready vector graphics
    - Figure is closed after saving to free memory

    Examples
    --------
    >>> # Multiple runs with statistics
    >>> acc_train = np.random.rand(10, 100)  # 10 runs, 100 epochs
    >>> acc_test = np.random.rand(10, 100)
    >>> loss_train = np.random.rand(10, 100) * 2
    >>> plot_training_performance_repetitive_runs('./figures/multi_run', acc_train, acc_test, loss_train)

    See Also
    --------
    plot_training_performance : For single training run
    train : Function that generates the training history data
    """
    acc_train = _pad_epoch_histories(acc_train)
    acc_test = _pad_epoch_histories(acc_test)
    loss_train = _pad_epoch_histories(loss_train)
    has_selection = np.isfinite(acc_test).any()
    best_trial = None
    if has_selection:
        maxima = np.where(np.isfinite(acc_test), acc_test, -np.inf).max(axis=1)
        best_trial = int(np.argmax(maxima))

    fig = plt.figure(figsize=(8, 12))
    ax = fig.add_subplot(2, 1, 1)

    def plot_band(ax, values, label, color, scale=1):
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
        epochs = np.arange(1, len(mean) + 1)
        ax.fill_between(epochs, scale * (mean - std), scale * (mean + std),
                        color=color, alpha=.2, label=f"{label} std")
        ax.plot(epochs, scale * mean, color=color, linestyle="dashed", label=f"{label} mean")
        if best_trial is not None:
            ax.plot(epochs, scale * values[best_trial], color=color,
                    label=f"{label} at best {evaluation_label.lower()}")

    plot_band(ax, acc_train, "Training", "blue", scale=100)
    if has_selection:
        plot_band(ax, acc_test, evaluation_label, "orangered", scale=100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim((0, 105))
    ax.set_title("Accuracy")
    ax.legend(loc="lower right")

    ax = fig.add_subplot(2, 1, 2)
    plot_band(ax, loss_train, "Training loss", "blue")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_ylim(bottom=0)
    ax.set_title("Training loss")
    ax.legend()
    fig.align_ylabels()
    fig.tight_layout()
    fig.savefig(f"{path}.pdf")
    plt.close(fig)


def plot_confusion_matrix(path: str, trues: list, preds: list, labels: list) -> None:
    """
    Generate and save a normalized confusion matrix heatmap for network predictions.

    Creates a confusion matrix from ground truth and predicted labels, normalizes by true class
    (rows sum to 1.0), and visualizes as a heatmap with overall accuracy in the title.

    Parameters
    ----------
    path : str
        File path (without extension) where the PDF figure will be saved
        Example: '/path/to/figures/confusion_matrix'
        Output: '/path/to/figures/confusion_matrix.pdf'

    trues : list of numpy.ndarray or numpy.ndarray
        Ground truth labels, either:
        - List of arrays (one per batch), each with shape [batch_size]
        - Single flattened array with shape [n_samples]
        Integer class indices (0 to n_classes-1)

    preds : list of numpy.ndarray or numpy.ndarray
        Predicted labels, either:
        - List of arrays (one per batch), each with shape [batch_size]
        - Single flattened array with shape [n_samples]
        Integer class indices (0 to n_classes-1)

    labels : list of str
        List of class label names (e.g., ['A', 'B', 'C', 'D', 'E'])
        Used for axis tick labels
        Length should match number of unique classes

    Returns
    -------
    None
        Saves confusion matrix heatmap to {path}.pdf

    Notes
    -----
    **Confusion Matrix:**
    - Rows: True labels (ground truth)
    - Columns: Predicted labels (network output)
    - Normalization: By true class (each row sums to 1.0)
    - Interpretation: Entry [i,j] = fraction of class i samples predicted as class j
    - Perfect diagonal indicates 100% accuracy

    **Visualization:**
    - Figure size: 12x9 inches (landscape orientation)
    - Colormap: YlGnBu (Yellow-Green-Blue)
    - Annotations: Show normalized values with format '.1g' (1 significant digit)
    - Title: Overall accuracy percentage (e.g., "85.23% Accuracy")
    - No colorbar (cleaner appearance)
    - Square aspect ratio for cells

    **Input Handling:**
    - If trues/preds are lists: automatically flattened via np.concatenate()
    - If already arrays: used directly
    - Must have same total length

    **Accuracy Computation:**
    - Simple element-wise comparison: accuracy = sum(trues == preds) / len(trues)
    - Displayed in title with 2 decimal places

    Examples
    --------
    >>> # From compute_classification_accuracy output
    >>> acc, y_true, y_pred = compute_classification_accuracy(test_data, layers, params)
    >>> labels = ['A', 'B', 'C', 'D', 'E']
    >>> plot_confusion_matrix('./figures/test_confusion', y_true, y_pred, labels)

    >>> # From pre-computed arrays
    >>> y_true = np.array([0, 1, 2, 0, 1, 2])
    >>> y_pred = np.array([0, 1, 1, 0, 1, 2])
    >>> plot_confusion_matrix('./figures/cm', y_true, y_pred, ['Class0', 'Class1', 'Class2'])

    See Also
    --------
    compute_classification_accuracy : Generate predictions for confusion matrix
    sklearn.metrics.confusion_matrix : Underlying function for matrix computation
    """

    # Flatten lists if needed, but preserve type for function signature
    trues_arr = np.concatenate(trues) if isinstance(trues, list) else trues
    preds_arr = np.concatenate(preds) if isinstance(preds, list) else preds

    accs = np.sum(trues_arr == preds_arr) / len(trues_arr)
    cm = confusion_matrix(trues_arr, preds_arr, labels=np.arange(len(labels)), normalize='true')
    cm_df = pd.DataFrame(cm, index=[ii for ii in labels], columns=[
                         jj for jj in labels])
    plt.figure(figsize=(12, 9))
    sn.heatmap(cm_df,
               annot=True,
               fmt='.1g',
               cbar=False,
               square=False,
               cmap="YlGnBu")
    plt.title(f'{accs*100:.2f}% Discrete prediction accuracy\n')
    plt.xlabel('\nPredicted')
    plt.ylabel('True\n')
    plt.xticks(rotation=0)
    plt.savefig(
        f"{path}.pdf")


def get_network_activity(dataset: TensorDataset, layers: list, params: dict) -> tuple:
    """Historical tuple API: independent replay, not aligned classification capture.

    First return is readout activity (probabilities for e-prop, emitted spikes
    for BPTT). New persistent diagnostic traces use capture_classification.
    """
    with evaluation_scope(params, "trace"):
        return _get_network_activity(dataset, layers, params)


def _get_network_activity(dataset: TensorDataset, layers: list, params: dict) -> tuple:
    """
    Record network activity (spike trains) for all samples in a dataset.

    Runs the trained network in inference mode on all samples and collects spike recordings
    from both hidden and output layers for subsequent analysis or visualization. Always uses
    all timesteps for recording (ignores delayed_output setting for complete activity capture).

    Parameters
    ----------
    dataset : TensorDataset
        Dataset containing (input_data, labels) pairs for evaluation
        Input shape: [n_samples, time_steps, n_channels]
        Labels shape: [n_samples] with integer class indices

    layers : list
        List containing [recurrent_layer, feedforward_layer] trained layer objects
        Weights should be in evaluation mode

    params : dict
        Dictionary containing experimental parameters:
        - 'batch_size' : int
            Number of samples per batch for inference
        - 'device' : str
            Device for computation ("cuda:0", "cpu", etc.)
        - 'random_tie_breaking' : bool
            Passed to compute_winning_neuron for prediction
        - Other parameters passed to run_snn for forward pass

    Returns
    -------
    tuple
        (readout_activity_batches, spk_rec_hidden_list, mem_rec_hidden_list,
         mem_rec_readout_list, syn_rec_hidden_list, syn_rec_readout_list) where:

        - readout_activity_batches : list of numpy.ndarray
            Output layer spike trains, one array per batch
            Each array shape: [batch_size, time_steps, n_output_neurons]
            Binary values (0 or 1) indicating spike events
        - spk_rec_hidden_list : list of numpy.ndarray
            Hidden layer spike trains, one array per batch
            Each array shape: [batch_size, time_steps, n_hidden_neurons]
            Binary values (0 or 1) indicating spike events

    Notes
    -----
    **Recording Mode:**
    - Always uses all timesteps for complete activity recording
    - Ignores params["delayed_output"] to capture full temporal dynamics
    - All computations performed with torch.no_grad() for memory efficiency
    - No gradient computation or weight updates occur

    **Data Format:**
    - Returns data as numpy arrays (moved from GPU to CPU)
    - Each list element corresponds to one batch from the dataset
    - Spike trains are binary: 1 indicates spike occurred in that timestep
    - Time dimension preserved for temporal analysis

    **Prediction for Accuracy:**
    - Uses compute_winning_neuron() for consistent winner-take-all selection
    - Always uses all timesteps for prediction (not just delayed_output)
    - Accuracy computed per batch for diagnostic purposes

    **Memory Considerations:**
    - Spike recordings can be large (batch * time * neurons per layer)
    - For long simulations or large batches, consider processing in smaller chunks
    - All recordings stored in memory before returning

    **Use Cases:**
    - Creating raster plots (see plot_network_activity)
    - Analyzing temporal spike patterns
    - Computing spike rate statistics
    - Investigating network dynamics per class
    - Debugging network behavior

    Examples
    --------
    >>> # Record activity on test set
    >>> output_spikes, hidden_spikes = get_network_activity(
    ...     dataset=test_dataset, layers=trained_layers, params=params)
    >>> print(f"Output spikes shape (first batch): {output_spikes[0].shape}")
    >>> print(f"Hidden spikes shape (first batch): {hidden_spikes[0].shape}")

    >>> # Analyze first sample from first batch
    >>> sample_idx = 0
    >>> sample_output = output_spikes[0][sample_idx]  # shape: [time, n_output]
    >>> total_spikes = np.sum(sample_output)
    >>> print(f"Total output spikes for sample {sample_idx}: {total_spikes}")

    See Also
    --------
    plot_network_activity : Visualization function that uses this data
    compute_winning_neuron : Prediction function for accuracy
    run_snn : Forward pass function for spike generation
    """
    generator = DataLoader(dataset=dataset, batch_size=params["batch_size"], pin_memory=True,
                           shuffle=False, num_workers=4, generator=current_generator("loader"))

    readout_activity_batches = []
    spk_rec_hidden_list = []
    mem_rec_hidden_list = []
    mem_rec_readout_list = []
    syn_rec_hidden_list = []
    syn_rec_readout_list = []
    if len(dataset) == 0:
        raise ValueError("Empty trace dataset")
    if layers:
        check_masters(layers, params, training=False)
    seen = 0
    for x_local, y_local in generator:
        x_local, y_local = x_local.to(
            params['device']), y_local.to(params['device'])
        check_batch(x_local, y_local, params, layers, training=False)
        activity_params = dict(params)
        activity_params['return_extended_recs'] = True
        with torch.no_grad():
            readout_activity, recs = run_snn(
                inputs=x_local, layers=layers, params=activity_params)

        check_activity(readout_activity, recs, x_local, params, layers)
        if len(recs) != 5:
            raise RuntimeError("Incomplete extended activity recordings")
        mem_rec_hidden, spk_rec_hidden, mem_rec_readout, syn_rec_hidden, syn_rec_readout = recs
        seen += len(y_local)

        readout_activity_batches.append(readout_activity.detach().cpu().numpy())
        spk_rec_hidden_list.append(spk_rec_hidden.detach().cpu().numpy())
        mem_rec_hidden_list.append(mem_rec_hidden.detach().cpu().numpy())
        mem_rec_readout_list.append(mem_rec_readout.detach().cpu().numpy())
        syn_rec_hidden_list.append(syn_rec_hidden.detach().cpu().numpy())
        syn_rec_readout_list.append(syn_rec_readout.detach().cpu().numpy())

    if seen != len(dataset) or seen == 0:
        raise RuntimeError("Incomplete trace dataset")
    return (
        readout_activity_batches,
        spk_rec_hidden_list,
        mem_rec_hidden_list,
        mem_rec_readout_list,
        syn_rec_hidden_list,
        syn_rec_readout_list,
    )


def plot_network_activity(spr_recs: list, layer_names: list, params: dict, figname: str = './figures') -> None:
    """
    Create and save raster plots visualizing spike activity across network layers.

    Generates a multi-panel figure showing spike raster plots for each layer, where each
    spike is plotted as a vertical line at its occurrence time for the corresponding neuron.
    Useful for analyzing temporal patterns, synchrony, and population dynamics.

    Parameters
    ----------
    spr_recs : list of numpy.ndarray
        List of spike recordings for each layer (one array per layer)
        Each array shape: [time_steps, n_neurons]
        Binary values (0 or 1) where 1 indicates a spike occurred
        Order should match layer_names (e.g., [hidden_spikes, output_spikes])

    layer_names : list of str
        List of layer names for subplot titles
        Example: ['Hidden layer', 'Readout layer']
        Length must match len(spr_recs)

    params : dict
        Dictionary containing experimental parameters:
        - 'time_bin_size' : int
            Size of time bins in milliseconds (for converting to seconds)
        - 'max_time' : int
            Maximum simulation time in milliseconds (for x-axis limits)

    figname : str, optional
        File path (without extension) where the PDF figure will be saved
        Default: './figures'
        Output: '{figname}.pdf'

    Returns
    -------
    None
        Saves figure to {figname}.pdf and closes the figure

    Notes
    -----
    **Figure Layout:**
    - Creates one subplot per layer in vertical arrangement
    - Number of subplots = len(spr_recs) = len(layer_names)
    - Figure size automatically determined by matplotlib
    - All y-labels aligned for clean appearance

    **Raster Plot Details:**
    - X-axis: Time in seconds (0 to max_time * 0.001)
    - Y-axis: Neuron ID (0 to n_neurons-1, one row per neuron)
    - Each spike: Vertical tick mark at spike time
    - Marker: '|' (vertical line) with size 8 for visibility
    - Color: Black for all spikes

    **Time Conversion:**
    - Spike times converted from timestep indices to seconds
    - Formula: time_seconds = timestep * time_bin_size * 0.001
    - Ensures accurate temporal representation

    **Empty Neurons:**
    - Neurons with no spikes appear as empty rows
    - All neurons displayed regardless of activity
    - Useful for identifying silent/dead neurons

    **Performance:**
    - Uses scatter plot with vertical line markers for efficient visualization
    - Direct numpy indexing for fast spike detection

    **Output Format:**
    - Saved as PDF for publication-ready vector graphics
    - Figure closed after saving to free memory
    - Tight layout applied for optimal spacing

    Examples
    --------
    >>> hidden_spikes = np.random.rand(100, 50) > 0.95  # 100 timesteps, 50 neurons
    >>> output_spikes = np.random.rand(100, 10) > 0.90  # 100 timesteps, 10 neurons
    >>> plot_network_activity([hidden_spikes, output_spikes], 
    ...                        ['Hidden', 'Output'], 
    ...                        './figures/activity')
    """
    nb_layers = len(layer_names)
    fig = plt.figure()
    for counter, name in enumerate(layer_names):
        spk_per_layer = spr_recs[counter]
        if not np.isin(spk_per_layer, (0, 1)).all():
            raise ValueError("Raster plot requires binary emitted spikes")
        num_neurons = spk_per_layer.shape[1]
        ax = fig.add_subplot(nb_layers, 1, counter+1)

        # Find all spike times and corresponding neuron IDs
        spike_times, neuron_ids = np.where(spk_per_layer == 1)
        # Physical diagnostic indices remain zero-based.

        # Convert spike times from timesteps to seconds
        spike_times_sec = spike_times * 0.001 * int(params['time_bin_size'])

        # Plot spikes as vertical tick marks using scatter
        ax.scatter(spike_times_sec, neuron_ids,
                   marker='|', s=8, c='k', linewidths=0.5)

        ax.set_xlim(0, params["max_time"] * 0.001)
        ax.set_ylim(-0.5, num_neurons + 0.5)
        ax.set_ylabel("Neuron ID")
        ax.set_title(f"{name} activity")
    ax.set_xlabel("Time [sec]")
    fig.align_ylabels()
    fig.tight_layout()
    fig.savefig(f"{figname}.pdf")
    plt.close(fig)
