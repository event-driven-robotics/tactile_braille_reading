# RSNN post-integration design backlog — 2026-12-17

**Design only.** P3–P5, N1 and CI01 merged. Source audit pin: `bb3f1d4dc67944a10761acd9b858e237a98a2367`. Frozen R1 and accepted P5 remain unchanged. The research follow-up integration is proceeding separately (PR #16, originating from PR #13). Do not modify its branch or main during this parallel review. Reinspect the unified baseline and new telemetry/sample consumers after that integration; this document is not a new scientific reference, implementation authorization, or evidence of measured acceleration.

Related: [streaming research](rsnn_streaming_eprop_research.md), [post-P5 work packages](rsnn_post_p5_work_packages.md), [performance plan](rsnn_performance_plan.md), [N1 crosswalk](rsnn_code_naming_reference.md), [CI01 protocol](rsnn_ci_pytorch_compatibility.md).

## Current evidence and deferred decisions

- CI01 PR #15 merged at the audit pin. PR Health Check [50092534802](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50092534802): 1164 passed, 412 CUDA-unavailable skips, zero failures. Diagnostic [50092534931](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50092534931): PyTorch 2.13.0+cu130 clamp gradient [0,1,1] and 2.16.0+cu132 [0,0,1] at below/equal/above-bound inputs in FP32 and FP64 on CPU. [Post-merge Health Check 50094152598](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50094152598) completed successfully. CI release pin is not a full dependency lock or a CUDA test.
- CI02 deferred: compare clamp_min to where(drive < lower_bound, lower_bound, drive), which retains the input at equality and propagates NaN in the forward pass. Check exact finite output and boundary derivatives, signed zero, nonfinite failures, gradient paths, FP32/64 CPU/CUDA, full regressions and resource cost. The alternative where(drive >= lower_bound, drive, lower_bound) can hide NaN. No code change or version upgrade authorized.
- P6 is runtime-first: static inventory of pure tensor neuron steps, bounded loop, manual eligibility step, BPTT forward/backward. Examine scalar/host checks, dynamic indexing, lists, hooks, RNG, shape guards, partial batches, quantization and custom autograd. Distinguish compile from CUDA Graphs and specialized kernels. No silent eager fallback; record graph breaks, recompiles, cold cost, amortization (compile_seconds / seconds_saved_per_batch), synchronized steady state, peak allocated/reserved memory. Launch overhead remains a hypothesis, not a measured attribution. P7 conditional; P8/P9 separate scale and integration gates. HPO/early stopping deferred.
- Streaming is memory-first; use causal computation with a single Adamax step per batch, not online weight updates. Initial design retains batched input projection and supervised probability history as necessary. Readout projection and softmax kernel shape changes are explicit exact-first gates, not assumed equal.
- No new benchmarks, training, dependencies or production changes in this design phase. The unified baseline must pass its own tests before implementation is considered.

## Streaming open-point register

| ID | Topic | Current disposition / next question |
|---|---|---|
| S01 | Eligibility recurrence | Causal, see timestep contract; independent scalar oracle still required. |
| S02 | Gradient accumulation | Preserve chronological per-family in-place accumulation, scales and final diagonal zeroing. Audit partial-failure visibility. |
| S03 | Hidden state | Derive functional step; preserve mask, noise, reset, refractory and clamp semantics. |
| S04 | Readout projection | Batched einsum currently uses entire spike history. Per-step/chunked reduction may round differently; isolate comparison. |
| S05 | Probabilities | Current softmax on [B,T,C] along class axis; compare timestep/chunked shapes explicitly. |
| S06 | Scores | Keep original supervised temporal_sum initially; running probability sums may change rounding, ties, losses and selection. |
| S07 | Spike counts | For binary spikes and T <= 2^24, native FP32 per-neuron counts are exactly representable. Compare count-based metric consumer; preserve debug reductions and full export paths. |
| S08 | Integrity | Current forward and train checks expect full histories. Define equivalent shape/coverage/dtype/nonfinite checks without hidden host sync or optimizer update on failed batch. Decide whether failed-forward partial gradients/RNG must be rolled back or kept private. |
| S09 | Diagnostics | Audit all full history consumers, trace/debug/telemetry/sample exporters and new integration features. Explicit full-history reference path or separately validated bounded recording. |
| S10 | Input expansion/projection | Dense inputs and expanded inputs can remain time-dependent. Preserve same-forward mathematical weights and expanded input; chunking/offload/loader changes separately validated. |

Logical FP32 tensor sizes at B128/T3700/I24/C6: two hidden histories H12 = 43.36 MiB, H50 = 180.66 MiB, H450 = 1625.98 MiB. Current membrane + spikes = 0.012, 0.049, 0.439 MiB respectively. These are tensor storage illustrations, not allocator peaks or total savings. Receiver-specific hidden traces require B*H*(I+H) elements per trace set; Bellec also stores a filtered set. Factorization only under approved soft reset, no clamp, no autapses; not a substitute for other configurations.

## Staging and prospective gates

| Stage | Design deliverable | Implementation gate (future, separate approval) |
|---|---|---|
| S0 | Timestep contract and independent finite-sum oracle | Compare step state, traces and gradient contributions with accepted eager reference; include mode-specific surrogate. |
| S1 | Eligibility init/step/finalize interface | Exact arithmetic and accumulation with existing forward histories, no altered projection/softmax. |
| S2 | Functional hidden/readout state transition | Exact forward and same-realization masks/noise, explicit state lifetime and diagnostic path. |
| S3 | Bounded/interleaved execution | Resolve S04/S05 independently, preserve scoring and complete checks; no optimizer before batch accepted. |
| S4 | Sufficient-statistic monitoring | Verify S06/S07/S09, output scores, losses, expected/discrete metrics and exports. |
| S5 | Input/projection memory | Independently assess chunk sizes, dense inputs and exact kernel behavior. |
| S6 | Full candidate | Complete exact scientific matrix and regression, then bounded resource measurement. |

Candidate validation budget to propose, not execute: tiny independent scalar oracle; CPU/CUDA FP32/64 native one/multiple batch updates for both manual modes including factorized/receiver-specific, hard/soft, clamp boundary, refractory/noise, autapses, frozen families, quantization, delayed supervision, partial batches and malformed/nonfinite fault injection. Record full states, gradients, masters, proxies, optimizer moments, scores/loss, RNG, diagnostics and failure behavior. Then, only if accepted, H12/T64 and H12/T3700, short H50, varying T and H independently; no H450 real-data campaign by default. Exact-first; numerical policy changes must be approved prospectively. Full regression on unified baseline and candidate; no post-hoc tolerances. No performance claim until measured.

## Remaining read-only work

- [x] Initial feasibility, memory model, S01–S10 inventory, preliminary CI02 and P6 review.
- [x] [Detailed Bellec/Frenkel timestep state contract](rsnn_streaming_eprop_timestep_contract.md) (static source derivation; no executable oracle or validation yet).
- [ ] Independent scalar/finite-sum derivation and worked oracle fixtures (no execution yet).
- [ ] Detailed P6 graph-break/source inventory and prospective test budget.
- [ ] Reconcile after research follow-up integration; audit new consumers and freeze a unified comparison checkpoint.
- [ ] Decide S1 versus P6 implementation order, approve specific validation budget.
