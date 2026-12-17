# Future research — streaming (online-in-time) e-prop

**Opened 2026-12-16 at the user's request.** Research opportunity only: no implementation, scientific reference change, or experimental campaign authorized by this document. R1 remains e49821cb75b5a862a5d229a7efc80fb40e5a36eb; P5 is now [closed and accepted](rsnn_performance_p5_closure.md) as of 2026-12-17; accepted P5 production bf71ca9397a97c00e30552bf85658324b04344da is the immediate eager predecessor. [P5.0 memory evidence](rsnn_performance_p5_memory_protocol.md), [R1 model conventions](rsnn_model_conventions.md), [R1 contract](rsnn_performance_p4_reference.md).

## Motivation

The user independently identified the opportunity to retain only the current value of each dynamic state rather than every timestep. R1 e-prop already uses recursive eligibility traces, but its implementation runs the entire forward pass first, stores histories, then calls grads_batch for a second sequential pass. This does not realize the full online memory potential of the algorithms.

P5.0 confirms the distinction: H12/B128/T3700 on CUDA, Bellec and Frenkel each peak at 205.515 MiB in forward, versus 135.614 and 135.268 MiB in manual gradients. Named forward tensor storage is about 113.83 MiB. H50/B128/T64 exposes eligibility differences: whole peaks 21.485 vs 19.273 MiB; additional gradient peak 7.712 vs 4.709 MiB. Frenkel's filtered hidden-weight eligibility is absent, as intended. No measured streaming implementation exists yet.

E-prop is not necessarily more computationally or memory intensive than BPTT overall: W2 R1 e-prop is faster and uses less peak memory than both BPTT modes at H12. Nevertheless, receiver-specific eligibility scales quadratically with hidden width and can be costly at large H, particularly Bellec. The proposed change addresses avoidable common temporal-history storage, not the intrinsic synapse-indexed eligibility cost.

## Exact algorithmic opportunity in this repository

The scientific baseline remains R1 and accepted eager P5. The prospective state names below now follow the [N1 code naming reference](rsnn_code_naming_reference.md), whose exact numerical validation and regression were accepted on 2026-12-17 ([closure](rsnn_n1_closure.md)). This is a terminology update to the design, not an implementation or change to the recurrence.

R1's manual e-prop uses per-timestep `class_error` = current probability minus one-hot target, with fixed mathematical weights within the batch (current N1 names). It does NOT use the derivative of the separately reported NLL of summed readout probabilities as its manual learning signal. Because targets are known at batch start and the current probability is causal, its manual gradient contribution is available immediately at each timestep in the supervision window. This is specific to the accepted R1 learning rule; other loss functions may require future information.

A candidate streaming loop, with exactly the same per-step operations, could:

1. Keep `input_math_weights`, `recurrent_math_weights` and `readout_math_weights` fixed throughout the batch (quantized proxies or unquantized master aliases). Initialize membrane states, `previous_hidden_spikes`, refractory counters, `state_derivative_traces`, `filtered_eligibility_traces` (Bellec), `filtered_hidden_spikes` (trainable readout), and master-shaped gradient accumulators to their existing initial values.
2. At t, form the same `input_projection` and delayed recurrent contribution (`total_input_projection`); leak `post_reset_membrane`, integrate, retain the raw `unclamped_membrane_drive`, clamp, draw the same threshold, apply refractory gate, emit `spikes` and reset to `next_post_reset_membrane`. Retain the current pre-reset membrane, realized threshold, clamp gate and refractory mask long enough to evaluate `psi`.
3. Compute current `readout_projection` and nonspiking `readout_membrane_state`; apply the same probability softmax along classes. Accumulate scoring statistics in the prescribed supervision window.
4. Update `filtered_hidden_spikes = kappa * filtered_hidden_spikes + current_hidden_spikes` when readout is trainable; update `state_derivative_traces` from the current expanded input or `previous_hidden_spikes` (`presynaptic_activity`). In receiver-specific mode, apply `local_jacobian_factor` and the same-forward clamp gate. With autapses enabled, include `autaptic_math_weights` times `psi_prev`. For Bellec, update `filtered_eligibility_traces` with output leak and `psi * local_state_derivative` (broadcasting as in the eager implementation); Frenkel uses instantaneous eligibility and needs no filtered hidden-weight eligibility.
5. For t >= `supervision_start` (zero for full supervision, T minus `supervision_steps` otherwise), form `class_error` and `hidden_learning_signal` using `readout_math_weights`. Frenkel uses `surrogate_weighted_learning_signal`; Bellec uses the filtered eligibility. Accumulate the original einsum contributions to `gradient_targets` using the input, recurrent and readout gradient multipliers. Keep earlier eligibility updates even when supervision is delayed. Frozen weight families have no gradient/eligibility allocation but still affect forward and feedback.
6. Retain the current emitted hidden spikes as `previous_hidden_spikes` and the surrogate as `psi_prev` when required for the next step. Discard transient current-step tensors when no longer needed. At batch end zero inactive diagonal recurrent gradients as in R1, complete all mandatory integrity/sample checks, compute the original monitoring metrics, and perform exactly one Adamax step.

This is online **state and eligibility computation**, not online weight updates. Updating weights at each timestep would change subsequent dynamics, gradients, optimizer moments, quantization and training semantics; explicitly excluded from a semantics-preserving comparison. R1 sums gradients over time and batch, without new normalization.

## Memory model

Let B=batch, T=timesteps, I=expanded inputs, H=hidden, C=classes. Ordinary R1 forward histories and projections have storage O(BT(I+H+C)). Some data input storage remains even with a streaming simulation if the loader supplies the full dense batch. To remove that term as well requires separately validated chunked input/projection or streaming loader design. Current dynamic neuron/readout state costs O(B(H+C)), plus current input, projection and refractory/gate state; persistent gradients are O(HI+H²+CH). Eligibility remains:

| Mode | Hidden presynaptic state | Additional filtered hidden state |
|---|---|---|
| Frenkel, soft reset, no clamp/autapses | B(I+H) | 0 |
| Bellec, same factorized conditions | B(I+H) | BH(I+H) |
| Frenkel, hard reset/clamp/autapses | BH(I+H) | 0 |
| Bellec, hard reset/clamp/autapses | BH(I+H) | BH(I+H) |

Multiply by element size (4 FP32, 8 FP64); omit frozen families. Both also need B*H filtered output-spike state when output is trainable. At B128/I24/H450 FP32 receiver-specific, hidden pre alone is ~104.15 MiB; Bellec adds another ~104.15 MiB. One full H450/T3700/B128 FP32 history would be ~813 MiB. These are illustrative logical sizes, not measured peaks or additive allocator estimates. Shorter T does not reduce eligibility state size; soft-reset factorization is a different supported configuration, not an optimization that may silently replace hard reset.

## Exact-first hazards and possible staged design

- R1 forms batched all-time projections with einsum. Per-step projections may use different kernels or floating-point reduction order, even when algebraically equivalent. R1 also computes softmax over a stacked readout history and reduces summed scores using existing tensor reductions. A running sum can change floating-point rounding, ties, monitored loss, selection and stopping. Do not silently substitute either. Start with retained precomputed input projection and possibly a minimal output probability history for exact R1 scoring, remove larger hidden histories first, measure. More aggressive chunking, fused softmax or running-score reductions require separate prospective equivalence policy if exactness fails.
- Preserve exact threshold draw order, same-forward threshold/clamp/refractory semantics, delayed feedback, spike/reset detachment, local autaptic Jacobian, quantization, trainability, dtype, device and all mandatory nonfinite checks. Aggregate integrity evidence without dropping any original check or allowing optimizer update after failed checks. Determine whether error-detection boundaries change.
- Preserve actual online expected accuracy, legacy tie behavior and evaluation RNG; fixed-weight evaluation and selection separate. Batch objective reporting and diagnostic trace schemas must not change. Requested full trajectories still require their storage, or a separately validated host/offload/stream-to-disk strategy. Keep an explicit reference/full-trace path for diagnostic runs, never silently omit requested histories. Record backend/recording policy.
- Avoid mixing this with BPTT: temporal autograd still needs its backward dependencies (checkpoint/recomputation is a distinct investigation). No mixed precision, changed optimizer, early stopping or HPO redesign.
- A single fused Python timestep loop could reduce repeated passes/allocations but does not guarantee faster execution; it may sacrifice batched projection efficiency or add more per-step GPU launches. Measure both wall time and peak allocated/reserved memory, across T and H independently.

## Proposed future validation (not authorized to execute)

First derive a tiny scalar streaming oracle against the approved finite-sum local e-prop reference, with both learning modes and one/multiple updates, hard/soft reset, clamp, refractory, sampled threshold, autapses, frozen families, quantization, delayed supervision, uneven batches and FP32/64. Compare every timestep's state, surrogate, eligibility/gradient accumulator and per-batch final scores, loss, optimizer moments, masters, selection, RNG and diagnostic provenance. Use independent pinned R1 processes and fault injection for nonfinite/incomplete inputs. No post-hoc tolerance changes.

Then use a small H12/T64 synthetic pair and the audited W2 H12/T3700 case to discriminate sequence-length memory effects, plus short H50 to distinguish eligibility scaling. Start with a minimally instrumented and a phase-resolved run; paired repeat timing only for promising variants. Increase H or T separately if useful and feasible. No H450 campaign, real held-out data or remote jobs by default. Preserve all raw evidence and report limitations.

**Disposition:** separate future research opportunity after P5 closure; see [post-P5 work-package review](rsnn_post_p5_work_packages.md). Own design approval, implementation and validation gate; no implementation or experiments authorized. Do not conflate an online learning-policy change with exact-preserving streaming state computation.
