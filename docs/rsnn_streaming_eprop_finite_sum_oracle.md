# Streaming e-prop — independent finite-sum oracle (S0c)

Accepted by user 2026-12-18, design only. Source pin d6ced7220c430dd820279c274907b3f8477a802f, tree 80de4894615eeb79c3aafaf5c5675d5f7d0c8dd4; post-merge Health Check 50289229581 succeeded. Relative to c0c45011041e00ff526b86e2d8b80b312f9fb9a1 only two design documents were added. No reference promotion, experiment, test execution or production change. Preserve frozen R1 e49821cb75b5a862a5d229a7efc80fb40e5a36eb and accepted P5 bf71ca9397a97c00e30552bf85658324b04344da.

Related: [timestep contract](rsnn_streaming_eprop_timestep_contract.md), [design backlog](rsnn_post_integration_design_backlog.md), [streaming research](rsnn_streaming_eprop_research.md), [CI02](rsnn_ci02_clamp_contract.md), [R1 contract](rsnn_performance_p4_reference.md). Source anchors at pin: utils/train_snn.py:237–266,1343–1488; utils/neuron_models.py:918–1102; utils/snn.py:109–254. Independent tests: scripts/tests/test_corrected_eprop.py (blob 989689d9e8207e370bc84a967c82910304d92dfb), test_rsnn_autapses.py, test_noisy_neuron_dynamics.py, test_rsnn_integrity.py, test_rsnn_ci02_clamp.py.

## Scope and scalar forward

Use zero-based indices t=0,...,T-1, sample b, receiver j, presynaptic i, class c; actual batch B, expanded input I, hidden H, classes C. Suppress b where obvious. All dynamic states at -1 zero. W_in[H,I], W_rec[H,H], W_out[C,H] are fixed same-forward mathematical matrices, not necessarily masters. A = W_rec if autapses enabled, otherwise W_rec with diagonal masked. Supported manual modes: exponential leak without synaptic dynamics.

For each sample and receiver:
- raw drive a[j,t] = beta*m[j,t-1] + sum_i W_in[j,i]*x[i,t] + sum_k A[j,k]*z[k,t-1].
- v[j,t] = max(a[j,t],L) if clamped, else a[j,t]; g[j,t] = 1[a[j,t]>=L] or 1 if absent. Gate from UNCLAMPED drive; inclusive equality convention. Mathematical all-ones gate does not imply a supplied gate is equivalent to absent gate for factorization.
- r[j,t] = 1[counter[j,t-1]>0]; z[j,t] = 1[v[j,t]>theta[t]]*(1-r[j,t]); set counter to refractory duration on emission, otherwise decrement to minimum zero. Integrate during refractory. Reset whole capacity at batch start when enabled.
- soft reset m[j,t] = v[j,t]-z[j,t]*theta[t]; hard reset m[j,t] = v[j,t]*(1-z[j,t]); reset spikes detached in sensitivities.
- u[c,t] = kappa*u[c,t-1] + sum_j W_out[c,j]*z[j,t] + d, scalar readout bias d. Independent finite sum u[c,t] = sum_(s=0)^t kappa^(t-s)*(sum_j W_out[c,j]*z[j,s]+d). p[c,t] = softmax_c(u[:,t]).
- Realized threshold is shared per timestep; use same recorded value and conversion semantics in manual surrogate. Do not redraw. No noise draw when disabled/absent/zero. No output threshold draw. Scalar real arithmetic is not proof of floating-point equality to native batched projections or softmax.

## Independent local derivative

For family f=in,rec define q_f[b,i,t] = x[b,i,t] or z[b,i,t-1] respectively. Triangular support h[b,j,t] = max(0,1-|v[b,j,t]-theta[t]|/theta0), nominal theta0>0. Bellec psi_B = (0.3/theta0)*h*(1-r); Frenkel psi_F = gamma*h*(1-r), repository triangular variant, not a claim about the published LUT. For each mode separately define
    D[b,j,t-1] = 1 (soft) or 1-z[b,j,t-1] (hard)
    J[b,j,t] = beta*D[b,j,t-1] + autapses*W_rec[j,j]*psi[b,j,t-1].
Previous psi and z are zero initially. Detached reset and optional local autaptic pathway yield this Jacobian; off-diagonal recurrent pathways are not propagated (not BPTT). With autapses the state derivative differs between modes through psi_prev. Frozen recurrent weights still supply J.

Define causal propagation coefficient
    P[b,j](t,s) = g[b,j,s] * product_(r=s+1)^t (g[b,j,r]*J[b,j,r])
with empty product one. The independent oracle is
    E_f[b,j,i,t] = sum_(s=0)^t q_f[b,i,s]*P[b,j](t,s).
Proof: at t=0 E=g*q; splitting the sum at s=t and factoring the final g*J from all earlier terms gives E_t=g_t*(J_t*E_(t-1)+q_t), the production recurrence. A zero gate eliminates all earlier local contributions and the current direct input; later steps cannot resurrect them. This is a causal product/sum oracle, not another implementation of the recurrence.

Only soft reset, no clamp history and no autapses give shared E_f[b,i,t]=sum_(s=0)^t beta^(t-s)*q_f[b,i,s]. Production stores [B,D] only then, otherwise [B,H,D], D=I or H. Keep branch even if particular data happen to permit factorization. Bellec F remains receiver-specific.

## Mode-specific finite sums and complete gradients

Bellec instantaneous eligibility e_B=psi_B*E_B. Independent filter:
    F_f[b,j,i,t] = sum_(u=0)^t kappa^(t-u)*psi_B[b,j,u]*E_B_f[b,j,i,u]
                 = sum_(u=0)^t sum_(s=0)^u kappa^(t-u)*psi_B[b,j,u]*q_f[b,i,s]*P_B[b,j](u,s).
Clamp or refractory can zero the instantaneous contribution without clearing the previously filtered eligibility.

Frenkel instantaneous eligibility:
    e_F_f[b,j,i,t] = psi_F[b,j,t]*sum_(s=0)^t q_f[b,i,s]*P_F[b,j](t,s).
No hidden filter; refractory suppresses current hidden gradient but not local E update.

Both modes:
    R[b,j,t] = sum_(s=0)^t kappa^(t-s)*z[b,j,s].
    delta[b,c,t] = p[b,c,t]-Y[b,c].
    ell[b,j,t] = sum_c W_out[c,j]*delta[b,c,t].
Supervision start t0=0 for normalized None/0, else T-K; preserve resolve_supervision validation/precedence. All traces start at timestep zero. Multipliers M_f are manual gradient scales, not optimizer LR.
    G_B_f[j,i] = M_f*sum_(t=t0)^(T-1) sum_b sum_(u=0)^t sum_(s=0)^u
                 ell[b,j,t]*kappa^(t-u)*psi_B[b,j,u]*q_f[b,i,s]*P_B[b,j](u,s).
    G_F_f[j,i] = M_f*sum_(t=t0)^(T-1) sum_b sum_(s=0)^t
                 ell[b,j,t]*psi_F[b,j,t]*q_f[b,i,s]*P_F[b,j](t,s).
    G_out[c,j] = M_out*sum_(t=t0)^(T-1) sum_b sum_(s=0)^t
                 delta[b,c,t]*kappa^(t-s)*z[b,j,s].
No extra B/T averaging. Frozen readout still supplies feedback. These are not gradients of monitoring NLL on summed probabilities. Frozen targets have grad None; enabled targets add to existing gradient or initialize zero; inactive recurrent diagonal cleared after chronological accumulation (including prior gradient), active diagonal preserved. Quantized math weights feed gradients to floating masters. One Adamax step after complete accepted native batch, not per timestep. Preserve standalone validation/error order, including all-frozen early return.

## Worked direct-history fixture (analytical, not executed)

B=H=I=1,C=2,T=4,theta0=2,beta=.5,kappa=.25,gamma=2,soft reset,no autapses,K=1,all multipliers=1. These are prescribed histories for grads_batch, NOT a physically simulated trajectory. Recorded theta=(2,0,0,2), v=(3,0,0,1), gate=(1,0,1,1), refractory=(0,1,0,0), z=(1,0,0,0), q_in=(2,3,1,0).

| Quantity | t0 | t1 | t2 | t3 |
|---|---:|---:|---:|---:|
| triangular support | .5 | 1 | 1 | .5 |
| E_in | 2 | 0 | 1 | .5 |
| psi_B | .075 | 0 | .15 | .075 |
| psi_F | 1 | 0 | 2 | 1 |
| psi_B*E_in | .15 | 0 | .15 | .0375 |
| F_in | .15 | .0375 | .159375 | .07734375 |
| psi_F*E_in | 2 | 0 | 2 | .5 |
| R | 1 | .25 | .0625 | .015625 |

At final t=3 only, p=(.5,.5), Y=(0,1), W_out=(1,-1) column, delta=(.5,-.5), ell=1. Final input gradients .07734375 (Bellec), .5 (Frenkel); recurrent gradient zero (inactive diagonal); readout gradients (.0078125,-.0078125) in both. Earlier probabilities cannot affect the final gradient. Fixture distinguishes beta/kappa, nominal vs realized threshold, clamp including direct input, filtered survival and delayed supervision. Refractory and clamp coincide at t=1: this fixture alone cannot isolate their effects; existing independent tests and a focused orthogonal mutation/fixture should distinguish refractory-only and clamp-only effects if needed. Decimal values are mathematical, not asserted bit patterns.

## Existing coverage and targeted extensions

Retain test_corrected_eprop.scalar_forward and finite_sum_oracle: latter enumerates origin s, filter time u, supervised t and local product, not production recurrence. Existing mixed-history matrix covers CPU/CUDA, FP32/64, both modes, resets, clamp, sampled thresholds (including nonpositive), quantization, supervision. Existing tests cover eight freeze combinations, repeated accumulation from zero, equality gate, delayed-history survival, training without graph/frozen optimizer. test_rsnn_autapses reuses finite-sum oracle for active diagonal, mixed signs, 1/2-bit quantization, frozen recurrent feedback and hand-derived diagonal gradient. test_noisy_neuron_dynamics independently checks scalar forward/counter/reset/noise (its global BPTT tangent is NOT the local e-prop oracle); test_rsnn_integrity covers native faults; test_rsnn_ci02_clamp independently checks inclusive primitive backward. Do not duplicate these matrices.

| ID | Proposed addition (future approval) |
|---|---|
| O01–O04 | Expose E, psi*E, Bellec F, R, per-step contributions and gradient prefixes via explicit causal sums/products; final oracle remains authoritative. Compare first divergent timestep. No candidate helper in oracle. Prefixes before final masking distinguish inactive diagonal; existing oracle skips inactive diagonal for final gradients. |
| O05–O06 | Targeted direct-history fixture above (theta0 != 1, beta != kappa); distinguish independent clamp-only/refractory-only effects with existing or targeted fixtures. |
| O07 | Nonzero initial gradients, including inactive diagonal; distinguish addition from overwrite, freeze None, final diagonal clearing. |
| O08 | Add nonzero readout bias to scalar forward for S2; inspect readout membrane as well as probabilities. |
| O09 | Partial-failure/gradient visibility, S0d/S3. |
| O10 | Exact candidate-vs-eager per-step and batch boundaries, S1 onward. |

Scope of coverage assessment: inspected named oracle/test bodies and relevant source, not a proof of absence across all tests. User handover ended after “Derive and assess:”; scope inferred from preceding requirements and S0 contract and approved with limitations.

## Separate validation gates

A: independent mathematical correctness using existing prospective finite-sum tolerances FP32 rtol=3e-5,atol=3e-6; FP64 rtol=1e-10,atol=1e-12. Preserve existing scalar-forward exact/tolerance distinctions. Different arithmetic order is deliberate. B: exact candidate vs pinned integrated eager path in qualified environment, same dtype/device, original operation order (multiplier placement, contractions, chronological accumulation, gate/surrogate order, final masking). Mathematical tolerances do NOT relax exact production gate. No post-hoc tolerances, no changed optimizer, dependencies, RNG or scientific references.

S0c accepted design; no executable extension, test run or scientific acceptance of a candidate. Next S0d complete consumer/failure-path audit. S1 remains separately authorized only: extract eligibility init/step/finalize using unchanged full forward histories, not interleaved streaming.
