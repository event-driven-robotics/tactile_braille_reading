# Post-P5 work-package review — 2026-12-17

P5 is [accepted and closed](rsnn_performance_p5_closure.md). R1 remains the immutable scientific authority e49821cb75b5a862a5d229a7efc80fb40e5a36eb; accepted eager P5 production bf71ca9397a97c00e30552bf85658324b04344da is the immediate performance predecessor for future candidates. Do not move either pin. This is a static review and proposed sequence, not implementation or experiment authorization.

## Recommended sequence

| Priority | Package | Reason | Next deliverable / gate |
|---|---|---|---|
| 1 | N1 semantic naming/readability (accepted) | Improve reviewability before changing execution architecture; prevent scientific distinctions being obscured | [Current code naming reference](rsnn_code_naming_reference.md) · [Inventory](rsnn_n1a_semantic_naming_audit.md) · [Final validation](rsnn_n1_validation_protocol.md); numerical acceptance complete; [closure](rsnn_n1_closure.md) |
| 2 | P6 compilation and launch reduction design | CUDA BPTT improved but backward remains expensive in R1 profiles; H12 CUDA e-prop still slower than CPU | Static candidate boundaries, graph-break/synchronization hypotheses, capability/fallback and exact-first budget proposal; no P6 code or experiments yet |
| Parallel design option | Streaming e-prop | Common time-history storage is large; opportunity distinct from launch overhead | Revisit existing design with accepted P5 handoffs; decide exact-first staged history removal versus P6 order based on memory or runtime priority |
| Later | P7 specialized kernels | Higher maintenance and numerical-order risks | Only if evidence from P6/streaming warrants |
| Later | P8/P9 scale/validation/HPO/integration | Need representative deployment and broader scientific evidence | Separate budgets and explicit merge gate; A16/A24 early stopping/HPO remain deferred |

N1 is a proposed label for the separate maintainability task; it is not a new numbered optimization stage. The user previously requested a post-optimization investigation. The review below is preliminary, not a complete caller inventory or authorization to change production.

## N1 scope and initial source observations (historical P5 anchors)

The table below is the original pre-N1 audit. Its old identifiers and locations refer to accepted P5, not current source. N1 implementation and static verification are complete; use the [current identifier crosswalk](rsnn_code_naming_reference.md) for actual names and signatures. Final exact validation and regression passed; N1 accepted on 2026-12-17.

Use accepted P5 pin as audit target. Begin with utils/neuron_models.py, utils/snn.py, utils/train_snn.py, utils/validate_snn.py, classification_metrics.py, then inspect data/CLI/checkpoint/trace/telemetry consumers and tests where necessary. Avoid blanket style churn, historic notebook changes, or opportunistic mathematical refactoring.

| Priority | Existing identifier / source anchor at P5 | Semantic distinction / illustrative candidate | Risk |
|---|---|---|---|
| High | utils/snn.py:190–258, h1, h2 | input_projection, readout_projection; not hidden spikes or membrane | Low if strictly local |
| High | utils/neuron_models.py:545–640 and recurrent counterpart, mem, new_mem, mem_rec, out, rst | previous post-reset membrane, next post-reset membrane, pre-reset membrane history, emitted spikes, detached reset spikes; distinguish raw pre-clamp drive | Local names lower risk; public histories/attributes higher |
| High | utils/train_snn.py:1307–1438, x, yo, yt, v, z, thr | time-major expanded inputs, per-step readout probabilities, target one-hot, pre-reset hidden membrane, emitted hidden spikes, nominal threshold | Public function signature/keyword callers; document first, do not rename blindly |
| High | same, pre, filtered, bar_z, psi, err, learning, post, q | presynaptic/local state trace (not always factorized), Bellec filtered eligibility, filtered emitted spikes, surrogate derivative, per-step class error, hidden learning signal, Frenkel gated learning signal, current presynaptic contribution | Local; preserve family order, factorized and receiver-specific shapes and arithmetic |
| High | utils/snn.py:193–195, rec_ff_weights, rec_rec_weights, out_ff_weights; utils/train_snn.py:1307, w_in/w_rec/w_out, grad_targets | mathematical quantized proxy vs floating master gradient targets vs masked active connectivity; pre-mask recurrent diagonal needed for autapses | Do not call all weights 'effective' or change sink/alias lifetime |
| Medium | utils/snn.py:43, compute_winning_neuron(spk_rec_readout, params) | inspect actual caller and spike-only vs general score contract; docstring needs audit | Public API; no signature/behavior change without separate decision |
| Medium | utils/neuron_models.py:433/443, 814/824, reset/update_refractory_perdiod_counter | spelling and duration vs timestep counter | Public methods and monkeypatch/test callers; preserve name or plan explicit alias/migration |
| Medium | alpha/beta/kappa, dt, ref_per, weight_variance | coefficients can mean linear decrement vs exponential factor; threshold noise percentage not weight variance; distinguish seconds and integer timesteps | Existing config/constructor keys; clarify docs first |
| Medium | data indices, feature/class maps, metrics, artifact fields | explicit axes, zero-based indices, unit and split identity, actual output spikes vs probabilities vs summed scores | Schema/API compatibility; do not rename persisted fields casually |

These are verified source anchors, illustrative suggestions only. Maintain meaningful conventional mathematical notation (B,T,I,H,C, psi, beta etc.) where defined locally; avoid excessive verbosity. In particular do not conflate pre-reset membrane with unclamped drive, per-step class error with monitoring NLL gradient, raw quantized recurrent matrix with masked active connectivity, or all e-prop traces with factorized presynaptic traces.

### Proposed audit deliverable

For each candidate record source location, scope (local/private/public/config/serialized), current name, precise definition with axes/shape/dtype/units or state lifetime, mode dependence, proposed name or keep decision, callers/tests/artifact consumers, priority and migration risk. Define glossary aligned with [R1 contract](rsnn_performance_p4_reference.md) and [model conventions](rsnn_model_conventions.md). Map B,T,I,H,C; batch-major forward [B,T,F] versus time-major e-prop [T,B,F]; input-copy width and pre/post/reset states. Distinguish algorithm names, mathematical versus master gradients, boolean masks and integer counters, expected versus discrete accuracy and monitoring objective. Flag actual inconsistencies separately as possible correctness/documentation defects, not rename fixes.

Stage N1a read-only inventory (no CPU/GPU experiment). Stage N1b only after review: small, isolated private/local identifier and docstring commits; preserve operations, ordering, signatures, return positions, config/checkpoint/NPZ/JSON/trace keys, logs/errors, RNG, tensor lifetimes and provenance. No broad regex replacements. Any public API/schema migration needs explicit separate approval and compatibility plan. After an approved change, propose scoped exact captures against accepted P5 (and R1 when needed), both CPU/CUDA and all four modes when shared paths affected, plus existing full regression once per accepted batch of changes. No timing campaign for pure naming; no test expectation changes to mask a scientific discrepancy. Exact provenance and historical harnesses remain immutable; new validation harness may be needed if introspection depends on names. Stop at review gates.

## P6 design considerations (not authorized for implementation or execution)

Use earlier instrumented P4 results for hypotheses, not current phase attribution. Candidate boundaries: pure tensor LIF/recurrent step or bounded loop, BPTT forward/backward graph, e-prop local recurrence; keep Python I/O, metric/trace capture, fault checks and RNG semantics explicit. Review potential graph breaks (data-dependent Python branching, scalar/host checks, dynamic indexing, lists, hooks, RNG, optimizer and capture). No removal or weakening of integrity checks to make compilation succeed. Avoid conflating compile, CUDA graphs and custom kernels. Exact rounding can change with fusion/reduction; compare against immediate P5 and frozen R1 before any performance claim. Preserve FP32/64, quantization/STE, all learning modes, reset/clamp/noise/autapses, frozen families, variable/partial batch and recording options. Explicit backend/fallback status; never count eager fallback as compiled acceleration. Prospective budget should separate compile/cold time, graph breaks/recompiles, steady-state synchronized native time, peak allocated/reserved and amortization; use small synthetic gate then a discriminating realistic subset only if exact, no H450/full campaigns automatically. No specific compiler or backend selected; no dependency changes.

## Streaming e-prop design considerations

[Existing proposal](rsnn_streaming_eprop_research.md) remains the scientific basis. P5.0 found H12 common forward history peak dominates; P5 cumulative two-copy memory improves but single-copy whole peak remains ~205 MiB. Streaming could remove time-scaling hidden histories, while dense batch input/projection and receiver-specific eligibility still cost memory (Bellec filtered state additional). Exact-first stage should retain batched input projection and scoring reductions where required, compute causal eligibility/current state without per-timestep weight updates, preserve same-forward quantized weights and input-copy lifetime, supervision, RNG and diagnostics. Do not infer measured benefit from logical size model or assume a running sum is bitwise identical. Full history requests require explicit compatible path. BPTT temporal autograd separate. No implementation authorized.

## Decision

Recommend N1 static inventory first, then decide P6 versus streaming priority. For a runtime-first goal P6 is the logical next design review; for a memory/capacity-first goal streaming has a stronger direct memory rationale. Do not combine naming, compilation and algorithmic changes. No new experiment, production rename, P6 code, reference change or merge in this closure.


## N1a static naming audit — 2026-12-17

[N1a audit](rsnn_n1a_semantic_naming_audit.md) documents the prioritized semantic inventory, glossary, caller/schema compatibility boundaries and one-identifier-at-a-time e-prop-first proposal. First candidate E01: pre -> state_derivative_traces inside grads_batch only. No production code, experiments, historical evidence or P6 implementation changed. Review each rename and agree validation budget separately.


## N1 acceptance and integration gate — 2026-12-17

[N1 closure](rsnn_n1_closure.md) records the user-approved exact CPU/CUDA replay and 1935-test regression. Integrate documentation and prepare PR to main; final merge separately approved after CI. Start P6 or streaming design from integrated main only after separate authorization. No additional experiments or implementation authorized.


## CI02 follow-up backlog — 2026-12-18

The user accepted the complete bounded CI02 evidence on 2026-12-18. See [CI02 living contract and evidence](rsnn_ci02_clamp_contract.md). Retain the explicit inclusive custom autograd clamp, without native no-grad bypass. Integration via PR remains subject to CI and explicit merge approval. R1/P5/N1/RI historical references and CI01 pin remain unchanged. The following are deferred research items, not implementation or experiment authorization:

| Item | Status | Evidence and next gate |
|---|---|---|
| CI02h CUDA cross-version / environment modernization | Blocked, deferred | On HomeStation WSL2, direct CUDA 13.2.86 runtime device-count call independently aborts with `free(): invalid pointer`; qualified 2.13.0+cu130 GPU operation and driver controls passed. Guarded torch 2.16.0 CPU assessment passed 216 primitive cases and 308 tests. Preserve both environments; no more HomeStation troubleshooting within CI02. On native Linux workstation or separate environment modernization, first establish isolated CUDA initialization and dependency provenance, then review the original CPU/CUDA cross-version gate and its pinned preflight before any run. No automatic qualification or CI01 version change. |
| Frenkel no-grad clamp dispatch optimization | Deferred research lead, not accepted speedup | Limited matched CUDA screen: Frenkel -12.735% median paired runtime change (3/3 faster), Bellec +6.788% (0/3 faster, noisy), equal allocator peaks. Overall prospective retention gate failed; bypass rejected. Preserve evidence and test-only runner; no algorithm-specific dispatch or additional timings without a new approved hypothesis and exact-first budget. Review only if relevant to P6 or another optimization package. |
| Campaign reporting maintenance | Deferred | Final regression 20 warnings (6 invalid escape deprecations, 12 Pandas float_precision deprecations, 2 DataFrame fragmentation warnings). Separate maintenance review only; no CI02 correction. |

Neither deferred research item changes priorities or authorizes P6, streaming, HPO, dependency upgrades, experiments or merge. Preserve all earlier sections as historical context.
