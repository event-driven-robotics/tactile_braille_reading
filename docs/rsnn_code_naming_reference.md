# RSNN code naming reference — N1

Current source: the statically verified N1 production checkpoint `802c237bcb6ebb146d28eb0417038035d4bf228b`. Naming review E/F/D/C is complete; the [N1 validation protocol](rsnn_n1_validation_protocol.md) passed and the user accepted N1 on 2026-12-17. See [closure and evidence](rsnn_n1_closure.md). This guide describes actual identifiers at that checkpoint, not a new algorithm or a new reference. [Living naming inventory](rsnn_n1a_semantic_naming_audit.md) preserves the full decisions, commits and historical spellings.

## Dimensions and conventions

| Symbol | Meaning |
|---|---|
| B | Actual batch size, including a partial final batch |
| T | Simulation timesteps, zero-based index t |
| I | Expanded input width after input copies (not the base `nb_inputs`) |
| H | Hidden neuron count |
| C | Class/readout count |
| N | Neuron count of the layer under discussion |

Forward activity is batch-major `[B,T,features]`. Manual e-prop histories passed to `grads_batch` are time-major `[T,B,features]`; `one_hot_targets` is `[B,C]`. Mathematical weight orientation is postsynaptic by presynaptic. Conventional paper symbols (v, z, epsilon, psi, beta, kappa, etc.) remain valid in equations.

## Manual e-prop: current call contract

In `utils/train_snn.py`, use the current keyword names (type annotations omitted):

```python
grads_batch(
    expanded_input_history,
    readout_probability_history,
    one_hot_targets,
    nominal_threshold,
    hidden_pre_reset_membrane_history,
    hidden_spike_history,
    input_math_weights,
    recurrent_math_weights,
    readout_math_weights,
    params,
    grad_targets=None,
    refractory_mask=None,
    clamp_gate=None,
    realized_threshold=None,
)
```

The function accumulates gradients in place, returns None, and is executed without autograd. This is a deliberately breaking keyword migration: no aliases for the old nine argument names. The positional argument order and optional keyword contract were retained.

| Historical keyword | Current keyword | Meaning / shape |
|---|---|---|
| `x` | `expanded_input_history` | Same-forward expanded input [T,B,I] |
| `yo` | `readout_probability_history` | Class probabilities [T,B,C], not logits/spikes |
| `yt` | `one_hot_targets` | One-hot targets [B,C]; cast local is `one_hot_targets_cast` |
| `thr` | `nominal_threshold` | Positive scalar; normalized local is `nominal_threshold_float` |
| `v` | `hidden_pre_reset_membrane_history` | Optionally clamped, pre-reset membrane [T,B,H] |
| `z` | `hidden_spike_history` | Emitted, refractory-masked spikes [T,B,H] |
| `w_in` | `input_math_weights` | Forward mathematical matrix [H,I] |
| `w_rec` | `recurrent_math_weights` | Pre-connectivity-mask mathematical matrix [H,H] |
| `w_out` | `readout_math_weights` | Mathematical readout/feedback matrix [C,H] |

`grad_targets` remains the optional ordered tuple of floating master parameters; the local `gradient_targets` resolves that tuple or the mathematical arguments if omitted. `refractory_mask` and `clamp_gate` are same-forward boolean histories [T,B,H]; True in the former suppresses the surrogate, True in the latter passes the local clamp derivative. `realized_threshold` is the [T] scalar-per-step history. Clamp gates the entire recurrence, including the direct term. Configured clamp/noise requires the appropriate same-forward evidence. Frozen families still contribute to forward/feedback but have no corresponding gradient/eligibility allocation.

### Internal recurrence

| Historical local | Current local | Meaning |
|---|---|---|
| `pre` | `state_derivative_traces` | Hidden input/recurrent local membrane derivatives: [B,width] factorized or [B,H,width] receiver-specific |
| `filtered` | `filtered_eligibility_traces` | Bellec-only output-leak-filtered eligibility [B,H,width] per trainable hidden family |
| `bar_z` | `filtered_hidden_spikes` | Readout eligibility [B,H] for both modes when readout is trainable |
| `q` | `presynaptic_activity` | Current expanded input or previous emitted hidden spikes [B,width] |
| `local` | `local_state_derivative` | [B,1,width] broadcast view or [B,H,width] |
| `err` | `class_error` | Per-step probability minus one-hot target [B,C], not monitoring NLL gradient |
| `learning` | `hidden_learning_signal` | Symmetric feedback [B,H] using readout mathematical weights |
| `post` | `surrogate_weighted_learning_signal` | Frenkel surrogate times hidden learning signal [B,H] |
| `targets`, `active` | `gradient_targets`, `trainable_families` | Ordered master gradient destinations and corresponding boolean flags |
| `self_weight` | `autaptic_math_weights` | Mathematical recurrent diagonal [H] when autapses are enabled |
| `z_prev`, `z_t` | `previous_hidden_spikes`, `current_hidden_spikes` | [B,H], previous initialized to zero |
| `ref`, `theta` | `refractory_mask_t`, `realized_threshold_t` | Current mask [B,H] and scalar threshold |
| `soft`, `factorized` | `soft_reset`, `use_factorized_traces` | Shared factorization only for soft reset, no clamp and no autapses |
| `local_coefficient` | `local_jacobian_factor` | Scalar or [B,H,1], shared across active hidden families |
| `K`, `start` | `supervision_steps`, `supervision_start` | Last supervised step count or None; first supervised index |
| `i`, `width` | `family_index`, `presynaptic_width` | Input/recurrent family 0/1 and I/H width |
| `lr_in`, `lr_rec`, `lr_out` | `input_grad_multiplier`, `recurrent_grad_multiplier`, `readout_grad_multiplier` | Manual gradient scales from `eprop_lr_layer`, not Adamax base learning rate |

`psi`, `psi_prev`, `jacobian`, `beta`, `kappa`, `T/B/I/H/t` and `dtype` are retained. The private derivative helper now uses `nominal_threshold`, distinct from the realized center. Both modes update eligibility from timestep zero; only gradient contributions inside the supervision window are accumulated. One optimizer update follows a batch, not each timestep.

## Shared forward and training

`run_snn` in `utils/snn.py` creates `expanded_inputs`, `input_projection` [B,T,H] and `readout_projection` [B,T,C] (formerly h1/h2). Its three mathematical weight locals match the names above; a quantized proxy or the unquantized master alias is reused through the private `_eprop_weight_sink`. `_eprop_input_sink` passes the same expanded tensor. The native training local is `same_forward_expanded_inputs`; both handoffs are single-use, with explicit release before the optimizer. No new persistent cache.

The unchanged positional return is `(readout_activity, auxiliary_histories)`: the first tensor is BPTT emitted readout spikes or e-prop probabilities [B,T,C]. The auxiliary list is ordered as follows:

| Index | Current binding in run_snn | Shape |
|---|---|---|
| 0 | `hidden_pre_reset_membrane_history` | [B,T,H] |
| 1 | `hidden_spike_history` | [B,T,H] |
| 2 | `readout_membrane_history` | [B,T,C] |
| 3 | `hidden_synaptic_history` (extended only) | [B,T,H] |
| 4 | `readout_drive_history` (extended only) | [B,T,C] |

The last entry is BPTT synaptic drive (filtered when configured) or the e-prop unfiltered readout projection. The nonspiking e-prop integrator uses `readout_membrane_state` [B,C] and the pre-stack list `readout_membrane_steps`. Do not describe probabilities as emitted spikes.

In `train`, `classification_loss` and `regularization_loss` contribute to BPTT `training_loss`; e-prop `training_loss` is the monitoring loss. `batch_loss` is the distinct detached reporting value. `class_log_probabilities` describes the aggregated classification scores after log-softmax. These are not the time-local manual `class_error`. `compute_winning_neuron(spk_rec_readout, params)` retains its historical public signature but accepts generic activity/scores and returns aggregated scores and discrete predictions.

## Spiking neuron dynamics

The same local vocabulary applies to both spiking-layer compute_activity methods:

| Current binding | Meaning |
|---|---|
| `post_reset_membrane`, `next_post_reset_membrane` | Carried and next carried state [B,N] |
| `synaptic_state`, `synaptic_drive` | Filter state and current drive [B,N] |
| `unclamped_membrane_drive`, `membrane_drive` | Raw finite-check value and drive spanning optional clamp |
| `threshold_relative_membrane` | Pre-reset drive minus realized threshold |
| `spikes`, `detached_reset_spikes` | Threshold candidate then emitted masked spikes; detached reset input |
| `pre_reset_membrane_history`, `spike_history`, `synaptic_history` | Lists before stacking, [B,T,N] tensors after stacking; optional synaptic history |
| `recurrent_connectivity_mask` | Structural recurrent mask (diagonal excluded when autapses off) |
| `total_input_projection` | Current feedforward input plus previous emitted-spike recurrent projection |

`recurrent_weights` spans pre-mask and active mathematical weights in the recurrent method. Public attributes `threshold_rec`, `refractory_rec`, `clamp_rec`, `ref_per`, `ref_per_tensor`, `weight_variance` and the misspelled refractory method names remain unchanged; see [model conventions](rsnn_model_conventions.md). `weight_variance` is historical terminology for threshold-noise standard deviation, not weight variance. Constructor input is a percentage of the nominal threshold; stored value is absolute.

## Peripheral names and compatibility

- Evaluation uses `classification_activity` before/after window selection. Trace replay uses `readout_activity` and `readout_activity_batches`. The six-list public trace tuple retains its ordering; trace replay does not compute accuracy.
- Classification metrics distinguish `true_class_score`, `max_other_class_score`, `total_other_class_score`, `expected_correctness_per_sample`, `mean_hidden_spike_count`, `zero_score_row`, `score_log_probabilities`, `score_probabilities`, `sample_metric_matrix` and `target_class_ids`. Existing metric dictionary keys and column order remain.
- Data rasterization distinguishes `source_taxel_id` (source base), `taxel_id` (zero-based), `selected_taxel_index`, `time_bin_index`, `feature_index`, `num_steps`, `taxel_to_local_index`, `event_rows` and `raster`. Feature maps use `copy_index`, `base_feature_index`, `stream` and `taxel_id`. Persisted mapping fields and order remain unchanged.
- `synaptic_time_constant_s` is in seconds; the rasterizer's duration/dt remain in milliseconds. Connectivity locals `master_weights` and `quantized_weights` distinguish unmasked representation from the active product.
- Preserve artifact keys such as `rec_ff_weights`, `rec_rec_weights`, `out_weights`, diagnostic keys `readout_projection` and `readout_weights`, config keys, RNG role strings and checkpoint schemas. They are not local identifier names. The E27/E28 gradient-function keyword migration is the explicitly approved exception.

## Historical records

P1–P5 protocols, source anchors, recorded measurements, equations and pinned harnesses describe their original revisions. Old local names in those records are intentional and should be interpreted using this crosswalk, not changed retrospectively. Frozen R1 and accepted P5 pins remain unchanged. The N1 inventory preserves original proposals and historical verification records alongside final decisions. No documentation edit is evidence of numerical acceptance.
