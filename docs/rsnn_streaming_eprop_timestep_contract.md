# Streaming e-prop — per-timestep state contract (design S0)

2026-12-17. Read-only derivation from CI01-integrated main `bb3f1d4dc67944a10761acd9b858e237a98a2367`. No production implementation, new numerical reference, training or benchmark executed. Recheck all anchors and consumers against unified main after the separate research follow-up integration. This is a source-derived contract, not yet an independent executable oracle or proof of bitwise equivalence.

Source anchors (at audit pin):
- `utils/neuron_models.py:66–79, 829–864, 956–1086`: threshold sampling, counter lifecycle, recurrent forward.
- `utils/snn.py:160–252`: same-forward weights/expanded inputs, projections, readout membrane/softmax, integrity, handoffs.
- `utils/train_snn.py:234–263, 875–1006, 1307–1450`: surrogate, native training transaction, manual recurrence.
- `utils/classification_metrics.py:13–100`, `utils/rsnn_integrity.py:143–159`: supervision, metrics, temporal reductions and probabilities.
- [N1 naming crosswalk](rsnn_code_naming_reference.md), [streaming research](rsnn_streaming_eprop_research.md), [open-point register](rsnn_post_integration_design_backlog.md).

## 1. Scope and notation

B = actual batch size (not capacity), T = number of steps, I = expanded input width, H = hidden width, C = output classes. Use b for sample, j for receiving hidden neuron, i for presynaptic index, c for output class, t = 0,...,T-1. Forward tensors are batch-major; the existing manual history interface is time-major. Supported manual training is exponential membrane decay without synaptic dynamics. FP32 or FP64; no precision policy change.

Fixed within a batch: expanded input x_t [B,I], mathematical matrices W_in [H,I], W_rec [H,H], W_out [C,H], targets Y [B,C], beta=beta_mem_rec, kappa=beta_mem, readout_bias, positive nominal threshold theta0, refractory duration, optional lower bound L, mode, gamma, supervision start, autapse/soft-reset flags, three trainability flags and three manual gradient multipliers. x_t is a step input, not a recurrent state; dense backing storage may remain. Mathematical matrices are same-forward quantized proxies or unquantized masters; recurrent forward uses active matrix A=W_rec (autapses) or W_rec*(1-eye(H)) (otherwise). The diagonal for the local autaptic Jacobian is from W_rec, not from a requantized master. A frozen matrix still participates in forward/feedback as applicable.

## 2. Batch initialization and ownership

Validate batch, masters/configuration and shapes; zero optimizer grads. Resolve supervision before stepping: None or historical 0 means start=0, otherwise start=T-K for last K valid steps (reject conflicts). Quantize each family once for the batch, preserve original dtype/device, expand inputs once and retain original batched input projection for initial exact gate. Initialize carried post-reset membrane m[-1], emitted hidden spikes z[-1], readout membrane u[-1], eligibility states and previous surrogate (when needed) to zero; reset the entire integer refractory-counter capacity when enabled, not just active B rows. Readout state does not emit spikes. Create only trainable gradient/eligibility families (frozen gradients None). Existing grads_batch adds to a preexisting enabled gradient if supplied; native train starts with optimizer.zero_grad(). A future streaming native adapter must not silently change the standalone function's accumulation contract.

No mutation of masters or Adamax moments during the sequence. Use the existing private CPU threshold-noise stream and RNG scope. Current code performs whole forward before manual gradients; streaming must avoid making partially accumulated gradients visible to an optimizer or diagnostic after a failed forward. Evaluate private gradient accumulators and publish only after forward completeness checks; preserve prior failure/RNG semantics explicitly rather than assuming rollback.

## 3. Shared forward step

For batch vectors, with the original operation order preserved:

    input_projection_t = x_t @ W_in.T   # conceptual; initially slice original all-time einsum
    total_input_projection = input_projection_t + z_prev @ A.T
    raw_drive = beta * m_prev + total_input_projection
    clamp_gate_t = raw_drive >= L       # only if clamp configured
    v_t = clamp_min(raw_drive, L)       # otherwise raw_drive
    theta_t = same-forward realized threshold
    refractory_mask_t = counters_prev > 0
    z_t = (v_t - theta_t > 0) AND NOT refractory_mask_t
    counters_t = decrement positive counters, then set emitted-spike entries to ref_per
    m_t = v_t - z_t * theta_t          # soft reset, detached emitted spikes
    m_t = v_t * (1 - z_t)              # hard reset alternative
    readout_projection_t = z_t @ W_out.T
    u_t = kappa * u_prev + readout_projection_t + readout_bias
    p_t = softmax_classes(u_t)

All neuron states above are [B,H] except u_t/p_t/readout_projection_t [B,C], theta_t scalar, and integer counters have configured capacity. Refractoriness suppresses spikes, not membrane integration. Equality at spike threshold does not emit a spike; equality at clamp boundary passes the local clamp derivative. Sample exactly one shared CPU scalar per hidden-layer timestep when noise enabled and nonzero; no draw when absent/zero/disabled, no truncation for negative thresholds. Forward uses original scalar; the current manual surrogate consumes the same threshold recorded/cast to the history dtype/device. Preserve this distinction and draw ordering. No new output threshold draw. Retain the current raw/pre-reset membrane, theta, clamp gate and pre-update refractory mask until all checks and eligibility consumers have used them.

Readout projection/softmax are currently whole-sequence kernels, so the step expressions are mathematical, not proof of identical floating-point results. Preserve original operation order, layout, dtype and kernel behavior or test changes separately.

## 4. Shared local eligibility state

For trainable hidden family f (input width D=I or recurrent width D=H), define q_f[t]=x_t or z_prev respectively. E_f[t] is the local state derivative (not already multiplied by spike surrogate). In receiver-specific mode:

    J[b,j,t] = beta                        # soft reset, no autapses
    J[b,j,t] = beta*(1-z_prev[b,j])         # hard reset, no autapses
    if autapses:
        J += W_rec[j,j] * psi_prev[b,j]
    E_f[b,j,i,t] = J[b,j,t] * E_f[b,j,i,t-1] + q_f[b,i,t]
    if clamp configured:
        E_f[b,j,i,t] *= clamp_gate[b,j,t]

The clamp gate multiplies the ENTIRE recurrence, including the direct term. Reset spikes are detached. Off-diagonal recurrent spike pathways are not propagated through this local Jacobian; this is not BPTT. Under soft reset with no clamp and no autapses, J is shared and the factorized trace E_f[b,i,t] = beta*E_f[b,i,t-1]+q_f[b,i,t] is sufficient. Code uses factorization only when clamp_gate is absent. Otherwise [B,H,D] is required even if a particular batch happens never to clamp. The recurrent contribution uses z[t-1], not z[t].

The shared triangular support s[b,j,t]=max(0,1-abs((v[b,j,t]-theta_t)/theta0)). The numerator centers on the recorded realized threshold, denominator stays nominal; mask psi to zero when refractory_mask_t is True.

- Bellec: psi=(0.3/theta0)*s.
- Frenkel: psi=gamma*s (repository triangular surrogate, not a claim that the published LUT is identical).

Both update the readout trace R[b,j,t]=kappa*R[b,j,t-1]+z[b,j,t] if readout trainable. Both update local E (and Bellec filter) from step zero even before supervision. Only autaptic hidden traces need psi_prev after the current step.

## 5. Bellec-specific contract

Maintain F_f[b,j,i,t], the output-leak-filtered hidden eligibility, for each trainable input/recurrent family:

    F_f[t] = kappa * F_f[t-1] + psi_t[...,None] * E_f[t]

If E is factorized, broadcast the [B,1,D] view, NOT the F state: F is still [B,H,D]. Even with current psi=0, previous F may persist and contribute later. A current clamp can zero E without zeroing F, and refractory masking does not clear the filter. This is important for delayed supervision.

For t >= supervision_start:

    error[b,c] = p[b,c,t] - Y[b,c]
    learning[b,j] = sum_c(error[b,c] * W_out[c,j])
    G_in[j,i]  += multiplier_in  * sum_b(learning[b,j] * F_in[b,j,i,t])
    G_rec[j,i] += multiplier_rec * sum_b(learning[b,j] * F_rec[b,j,i,t])
    G_out[c,j] += multiplier_out * sum_b(error[b,c] * R[b,j,t])

Skip each frozen family. Keep the existing einsum and multiplication/addition order (input then recurrent then readout). No new averaging over T or B. Learning signal uses same-forward W_out even when readout frozen.

## 6. Frenkel-specific contract

No F_f state. For t >= supervision_start, same error and symmetric feedback as Bellec, but first form P[b,j]=psi[b,j,t]*learning[b,j], then:

    G_in[j,i]  += multiplier_in  * sum_b(P[b,j] * E_in[b,j,i,t])
    G_rec[j,i] += multiplier_rec * sum_b(P[b,j] * E_rec[b,j,i,t])
    G_out[c,j] += multiplier_out * sum_b(error[b,c] * R[b,j,t])

For factorized E, einsum uses [B,D] directly, not materialized [B,H,D]. Preserve P-before-contraction order; algebraic regrouping could change rounding. Refractory psi=0 suppresses instantaneous hidden contribution at that timestep; E still updates, and R still decays. No filtered hidden eligibility is required across timesteps. Readout filtering remains required when readout is trainable.

## 7. Carry versus discard register

| Item | Shape | Lifetime / condition |
|---|---|---|
| post_reset_membrane | B,H | Carry, both |
| previous_hidden_spikes | B,H | Carry, both (also recurrent forward even if hidden weights frozen) |
| ref_per_tensor | capacity,H | Carry when enabled; preserve inactive capacity reset |
| readout_membrane_state | B,C | Carry, both |
| state_derivative_traces per active hidden family | B,D or B,H,D | Carry, both |
| filtered_eligibility_traces per active hidden family | B,H,D | Carry, Bellec only |
| filtered_hidden_spikes | B,H | Carry, both if readout trainable |
| psi_prev | B,H | Carry only if autapses and at least one hidden family trainable |
| gradient accumulators | H,I / H,H / C,H | Carry active families through batch; not an optimizer step |
| weights/targets/config | fixed | Batch-scoped; no re-quantization, no stale handoff |
| noise RNG/counters/step index | fixed or scalar | Carry logically; preserve stream and full coverage |
| raw drive, v_t, theta_t, clamp gate, refractory mask, psi_t, q_t, error, learning, P | step shapes | Discard after last current-step use, unless explicit recording/check requires retention |
| p_t | B,C | Initially store supervised probability history for original temporal_sum (whole-sequence softmax gate unresolved); discard only after separate score equivalence |
| hidden spike counts | B,H | Optional aggregate substitute for full binary history, S07 pending; not equivalent to full trajectory |
| integrity status | proposed flags/coverage | Preserve all original checks and error semantics; aggregation design pending |
| requested full history/trace/debug outputs | existing shape | Retain via explicit full-history path until validated alternative |

At H12/B128/FP32/I24, receiver-specific E across both hidden families = B*H*(I+H)*4 bytes = 0.21094 MiB; F adds same for Bellec. At H450 it is about 104.15 MiB per set. Factorized E is B*(I+H)*4 bytes, but Bellec F remains receiver-specific. These are persistent logical tensor sizes only. Temporary allocation, dense inputs/projections, optimizer/master weights, output history, masks and requested traces are additional.

## 8. Batch finalization and semantic barriers

Complete T steps; validate original shape/count/dtype and finite conditions (including raw/pre-clamp, threshold-relative, reset, drive, projection, readout and all required histories or equivalent evidence). Preserve configured/actual batch sizes and layer counter evidence. If recurrent trainable and no autapses, zero gradient diagonal after temporal accumulation; do not zero active autaptic diagonal. Compute scores with existing supervised temporal_sum and monitoring NLL; this loss is NOT the manual class_error derivative. Preserve online expected correctness, metrics, debug data and evaluation behavior. Run check_update_inputs and optimizer state checks before exactly one Adamax step, then existing master/optimizer post-checks. Release same-forward mathematical weight and expanded-input references per accepted P5 policy. No partial optimizer step after failure.

Native train also uses full hidden spike history in ClassificationMetrics.update and debug statistics; check_activity requires 3 or 5 aligned histories and is invoked in run_snn and train. Public forward/trace interface must remain compatible. New telemetry/sample consumers in the integration branch are not covered by this audit. Decide transaction and error-visibility policy, RNG scope and complete integrity aggregation before a streaming adapter.

## 9. Next gates (not executed)

1. Independent scalar/finite-sum oracle fixtures: demonstrate one/two steps with hard/soft, clamp equality/below, refractory, autapses, delayed supervision, frozen families, separate Bellec/Frenkel amplitudes and filter persistence. Check gradients against independent equations, not only against refactored code.
2. S1 extract init/step/finalize against unchanged histories. Preserve exact ordering, einsums, accumulator semantics and failure visibility; no forward change.
3. S2 forward state transition, then isolated S04 projection/S05 softmax comparisons before interleaving. Keep original reductions; preserve all diagnostics and fault checks.
4. Reinspect unified source after PR #16. No code change, experiment or new reference pin authorized by this document.

S0 state-contract portion complete at source-review level. Independent oracle and all numerical/resource validation remain pending.
