# RSNN post-integration design backlog — reconciled 2026-12-18

**Design only.** P3–P5, N1, CI01, research integration (PR16) and CI02 (PR17) merged. Original source audit pin: `bb3f1d4dc67944a10761acd9b858e237a98a2367`; reconciled source pin: `c0c45011041e00ff526b86e2d8b80b312f9fb9a1` (tree `0d65034bbdfb228e3c54df53a1ee8b0acb0125df`). The original read-only design branch and commit `8e7dcfb3ac82b49f7c073bcbee76b850a784dc94` are preserved. Frozen R1 and accepted P5 remain unchanged. This document is not a new scientific reference, implementation authorization, or evidence of measured acceleration.

Related: [streaming research](rsnn_streaming_eprop_research.md), [post-P5 work packages](rsnn_post_p5_work_packages.md), [performance plan](rsnn_performance_plan.md), [N1 crosswalk](rsnn_code_naming_reference.md), [CI01 protocol](rsnn_ci_pytorch_compatibility.md).

## Current evidence and deferred decisions

- CI01 PR #15 merged at the audit pin. PR Health Check [50092534802](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50092534802): 1164 passed, 412 CUDA-unavailable skips, zero failures. Diagnostic [50092534931](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50092534931): PyTorch 2.13.0+cu130 clamp gradient [0,1,1] and 2.16.0+cu132 [0,0,1] at below/equal/above-bound inputs in FP32 and FP64 on CPU. [Post-merge Health Check 50094152598](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50094152598) completed successfully. CI release pin is not a full dependency lock or a CUDA test.
- PR16 research integration and PR17 CI02 accepted. CI02 retains the native clamp forward and explicit inclusive backward via `_MembraneClampMin` at the two membrane clamp sites. Manual e-prop still gates its entire recurrence using the same-forward pre-clamp boolean history. Conditional forward alternatives and the native no-grad bypass were not retained. The final qualified regression passed 2,103/2,103 tests and 6,309/6,309 phases. Both PR and post-merge CI passed. See [CI02 contract](rsnn_ci02_clamp_contract.md) and [RI closure](rsnn_research_integration_closure.md) for precise evidence and limitations. PyTorch 2.16 targeted CPU compatibility is established; CUDA cross-version compatibility remains deferred because of the experimental runtime initialization failure. CI01 and the qualified 2.13.0+cu130 environment remain unchanged. No general acceleration or newer framework qualification claim.
- P6 is runtime-first: static inventory of pure tensor neuron steps, bounded loop, manual eligibility step, BPTT forward/backward. Examine scalar/host checks, dynamic indexing, lists, hooks, RNG, shape guards, partial batches, quantization and custom autograd. Distinguish compile from CUDA Graphs and specialized kernels. No silent eager fallback; record graph breaks, recompiles, cold cost, amortization (compile_seconds / seconds_saved_per_batch), synchronized steady state, peak allocated/reserved memory. Launch overhead remains a hypothesis, not a measured attribution. P7 conditional; P8/P9 separate scale and integration gates. HPO/early stopping deferred.
- Streaming is memory-first; use causal computation with a single Adamax step per batch, not online weight updates. Initial design retains batched input projection and supervised probability history as necessary. Readout projection and softmax kernel shape changes are explicit exact-first gates, not assumed equal.
- No new benchmarks, training, dependencies or production changes in this design phase. Unified main has passed the accepted CI02 full qualified regression and post-merge CI; do not repeat it solely for these documents. Any future numerical candidate needs an independently approved reference pin, exact-first budget and validation gates. The Frenkel no-grad dispatch lead, deferred CUDA compatibility and reporting warnings remain in the [post-P5 backlog](rsnn_post_p5_work_packages.md).

## Streaming open-point register

| ID | Topic | Current disposition / next question |
|---|---|---|
| S01 | Eligibility recurrence | Causal, see timestep contract; independent scalar oracle still required. |
| S02 | Gradient accumulation | Preserve chronological per-family in-place accumulation, scales and final diagonal zeroing. Audit partial-failure visibility. |
| S03 | Hidden state | Derive functional step; preserve mask, noise, reset, refractory, native clamp forward and accepted explicit inclusive backward, same-forward pre-clamp gate and raw-drive integrity. |
| S04 | Readout projection | Batched einsum currently uses entire spike history. Per-step/chunked reduction may round differently; isolate comparison. |
| S05 | Probabilities | Current softmax on [B,T,C] along class axis; compare timestep/chunked shapes explicitly. |
| S06 | Scores | Keep original supervised temporal_sum initially; running probability sums may change rounding, ties, losses and selection. |
| S07 | Spike counts | For binary spikes and T <= 2^24, native FP32 per-neuron counts are exactly representable. Current `temporal_sum` promotes beyond that limit; preserve dtype, exact per-neuron counts and subsequent FP64 neuron mean, sample weighting, debug reductions and full export paths. Compare count-based metric consumer independently. |
| S08 | Integrity | Current forward and train checks expect full histories. Define equivalent shape/coverage/dtype/nonfinite checks without hidden host sync or optimizer update on failed batch. Decide whether failed-forward partial gradients/RNG must be rolled back or kept private. |
| S09 | Diagnostics | Named integrated consumers statically audited in the [timestep contract](rsnn_streaming_eprop_timestep_contract.md): metrics, debug, weight/gradient telemetry, sample journals, callbacks, selection and trace capture. Keep eager evaluation/public forward/full-history paths unchanged initially; complete caller/fault-path audit and validate any training metric adapter separately. |
| S10 | Input expansion/projection | Dense inputs and expanded inputs can remain time-dependent. Preserve same-forward mathematical weights and expanded input, batch-scoped handoff lifetimes and cleanup; chunking/offload/loader changes separately validated. |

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

Candidate validation budget to propose, not execute: tiny independent scalar oracle; CPU/CUDA FP32/64 native one/multiple batch updates for both manual modes including factorized/receiver-specific, hard/soft, clamp boundary, refractory/noise, autapses, frozen families, quantization, delayed supervision, partial batches and malformed/nonfinite fault injection. Record full states, gradients, masters, proxies, optimizer moments, scores/loss, RNG, diagnostics and failure behavior. Then, only if accepted, H12/T64 and H12/T3700, short H50, varying T and H independently; no H450 real-data campaign by default. Exact-first; numerical policy changes must be approved prospectively. Preserve the accepted unified-baseline regression evidence; propose a candidate full regression after exact focused gates (repeat baseline only if justified by a changed environment or specific evidence need). No post-hoc tolerances. No performance claim until measured.

## Remaining read-only work

- [x] Initial feasibility, memory model, S01–S10 inventory, preliminary CI02 and P6 review; CI02 subsequently accepted and integrated.
- [x] [Detailed Bellec/Frenkel timestep state contract](rsnn_streaming_eprop_timestep_contract.md) (static source derivation; no executable oracle or validation yet).
- [ ] Independent scalar/finite-sum derivation and worked oracle fixtures (no execution yet).
- [ ] Detailed P6 graph-break/source inventory and prospective test budget.
- [x] Static reconciliation after PR16/17 against `c0c45011041e00ff526b86e2d8b80b312f9fb9a1`: manual recurrence, surrogate, forward and integrity helper definitions unchanged; named integrated consumers audited in timestep contract.
- [ ] Complete caller/failure-path and observation compatibility inventory; freeze the comparison checkpoint for a future approved implementation campaign (do not promote R1/P5 pins).
- [ ] Decide S1 versus P6 implementation order, approve specific validation budget.

## Recommended next design boundary (not authorized for implementation)

Finish S0 independent scalar/finite-sum derivation and fixtures first. S1 would extract eligibility init/step/finalize against unchanged whole-sequence forward histories, using the existing manual training transaction. Only after a separately approved exact gate consider S2/S3 interleaving. Initial streaming target is private native manual training; public `run_snn`, evaluation (including its existing probability recomputation and tie RNG), trace capture, BPTT, validation sample journal behavior and checkpoint schema stay eager/unchanged. Training debug/full-history requests initially retain the existing path. The observation audit is not exhaustive and does not prove error visibility, allocation savings or floating-point equality. P6 remains an independent runtime-first design; no compile implementation or benchmark is approved. Early stopping and HPO continue in their separate workstreams, not as dependencies of these documents.
