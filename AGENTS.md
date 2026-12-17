# AGENTS.md — RSNN performance research

## Scope and authority
This branch investigates acceleration of the existing RSNN without loss of supported functionality or scientific validity. Read [the performance roadmap and tracker](docs/rsnn_performance_plan.md), [Developer Guide](docs/DEVELOPER_GUIDE.md), and [metric diagnostics plan](docs/rsnn_metric_diagnostics_plan.md) before working. The performance tracker is the branch-specific source of truth; historical plans are context, not authority to change other workstreams. Follow the user's latest explicit decisions.

Current authorization (2026-12-17): **P3/P4/P5 closed and accepted; R1 frozen at e49821cb75b5a862a5d229a7efc80fb40e5a36eb; accepted P5 production bf71ca9397a97c00e30552bf85658324b04344da.** [P5 closure and evidence register](docs/rsnn_performance_p5_closure.md): exact 72 matched pairs, 1935 verified regression records, CUDA BPTT practical runtime benefit and two-copy Bellec/Frenkel memory benefit; all caveats retained. [Post-P5 review](docs/rsnn_post_p5_work_packages.md): [N1a static naming audit](docs/rsnn_n1a_semantic_naming_audit.md) documented; e-prop-first one-identifier-at-a-time sequence proposed. No production rename in N1a, additional experiments, P6 implementation, streaming implementation, remote jobs, dependency changes, merge or held-out use authorized. Preserve all prior evidence and other jobs. A16/A24 deferred.

**N1 status update (2026-12-17):** the approved E/F/D/C naming work is implemented and statically verified at 802c237. The [current code naming reference](docs/rsnn_code_naming_reference.md) and [living inventory](docs/rsnn_n1a_semantic_naming_audit.md) document final identifiers and the deliberately breaking E27/E28 gradient-function keyword migration. The bounded [N1 final validation](docs/rsnn_n1_validation_protocol.md) is pending evidence review; no numerical acceptance, reference promotion, new optimization, further experiment or merge is authorized. The earlier N1a statements above and below are historical. Keep P1–P5 evidence and revision-specific code names intact. Do not modify the active validation checkout while its source-integrity checks are running.

## Legacy is not ground truth
- Preserve the original main revision, raw data, run artifacts and observed outputs. Refer to it as L0 (legacy), never as verified correctness.
- Derive expected behavior independently from mathematical definitions, intended hardware constraints, learning algorithm references and explicit user decisions. Do not use current outputs alone to write expected-value tests.
- For every proposed change, compute and record legacy behavior and performance on the relevant cases before modifying them; compare with independent expectations and the immediate approved predecessor. Reuse an existing measurement only when revision, configuration, workload, environment and measurement protocol match, and cite its evidence.
- Investigate mismatches, including test errors and undocumented semantics. Record reproducible examples, mathematical reasoning, affected parameter combinations, severity and downstream implications. Never adjust tolerances, regenerate fixtures or change expectations simply to pass a test.
- If legacy is incorrect, propose a separate correctness fix, with before/after evidence and impact analysis. Implement only previously approved policies within authorized P3; seek approval for new scientific decisions, review each correction before acceptance, and obtain explicit approval before reference promotion. Do not disguise fixes or scientific changes as optimizations.
- Freeze a versioned approved reference Rn only after correctness review, regression evidence and user approval recorded in the tracker. If later evidence invalidates Rn, suspend affected speed claims, retain historical evidence, correct and approve Rn+1; rerun affected comparisons.

## Indexing invariant (D18)
All canonical internal taxel, channel, feature, class, neuron, timestep and trial IDs are zero-based, including numeric diagnostic labels. External address spaces are explicit mappings, not array indices. Historical one-based formats require a declared, provenance-backed conversion at import only; never infer or silently shift IDs, or rewrite original artifacts. Human menu numbering is not a data index. Validate integer IDs and bounds before conversion or indexing. Preserve explicit physical-to-local feature mappings through selection, input copies and export. Implement during the scoped data correction, with acceptance evidence.

## Recording provenance invariant (D24)
Acquisition/source metadata is record-only. Model-facing samples remain encoded tactile features and class targets. Do not feed provenance, robot state, displacement, source/trial identifiers, repetition or perturbation into model inputs, targets, conditioning, sample weighting, losses, eligibility, gradients, or optimizer updates. Do not implicitly alter membership, order or RNG using provenance. Any future group-aware split design requires separate explicit scientific approval; provenance is retained for audit, not learning.

## Delayed supervision (D23)
E-prop eligibility and forward histories start at timestep zero; task error and gradient contributions and classification use the same final supervision window. BPTT defaults to full-trial loss and full temporal backpropagation; do not implicitly apply e-prop supervision configuration to BPTT. Preserve explicit existing BPTT late-loss capability separately. Implemented in D12–D17/D23 candidate; local validation passed, user acceptance pending.

## Correction acceptance checklist
Use [the P3 correction register](docs/rsnn_performance_p3_correction_register.md) alongside the detailed P2 evidence and approved decisions. Every finding must receive an explicit disposition, independent regression evidence where applicable, and user review before R1. In particular A28/D18 zero-based indexing and A29/D20 schema compatibility are mandatory acceptance gates; do not silently reuse legacy input maps/checkpoints on corrected data.

## Precision standard (D25)
FP32 is the intended default training and inference precision for the corrected framework. Retain explicit FP64 scientific verification and compatibility. Preserve historical FP64 L0 evidence; establish matched FP32 L0 and corrected FP32 baselines before optimization. No silent checkpoint dtype conversion or TF32/autocast/quantizer arithmetic change. Reject native FP16 training under D27; mixed precision and FP16 inference require separate validation. D25/D27 candidate implements defaults and mandatory fail-closed checks; user-run validation pending.

## Final persistence and monitoring contracts (D26–D31)
Distinguish master, quantized and active connectivity plus structural mask. Reject incomplete/nonfinite evaluations; check all masters including frozen and relevant gradients/state/activity. Versioned safe tensor/config inference and warm start, strict ordered feature/class identity, explicit overrides/conversion/trusted legacy import; defer full training continuation until after R1. Correct reporting without changing objectives. Predictions and recorded activity must share a forward realization; e-prop probabilities are not emitted spikes. See the approved scope in docs/rsnn_performance_p2f_monitoring_results.md. Hardware protocol changes remain separate.

## Preserve capability, not accidental implementation
Inventory the training, HPO and controlled-runner parsers, defaults, aliases, parameter interactions, data encodings, training modes, numerical precision, artifact schemas and monitoring. Preserve all supported combinations and explicitly documented rejection behavior; distinguish parser-advertised from actually functional capabilities. Do not silently drop features, change semantics, shorten sequences, truncate gradients, remove monitoring, change RNG or reduce precision to claim speedup. Any scientific or interface change requires separate approval. Prefer the existing framework; optional optimized paths must explicitly report backend, fallbacks and unsupported combinations. Keep the approved reference available.

## Work and evidence discipline
1. Select one tracker item. State the hypothesis, expected behavior, affected code, comparison matrix, acceptance criteria, risk and estimated experiment cost before implementation.
2. Measure unchanged legacy and approved predecessor with matched inputs, initial weights, split/order/seeds, objective, precision, telemetry, device and conditions. Use deterministic independent oracles plus realistic workloads; compare all relevant traces, gradients, optimizer updates and artifacts, not just final accuracy.
3. Isolate one optimization per reviewable commit. Keep correctness fixes separate. Use synthetic unit tests, integration tests, CPU suite and relevant CUDA tests. Report commands and failures honestly; passing CI is not GPU validation.
4. Compare timing including warm-up, compilation, synchronized GPU execution and total wall time. Report repeated runs, dispersion, peak memory, profiler overhead, GPU contention and end-to-end benefit; distinguish performance-only from changed numerical policies. No unsupported speedup claims.
5. Update the tracker with commit, evidence paths/checksums, test results, discrepancies, status and approval. Do not mark Done or promote a reference without explicit approval. Keep evidence immutable; no test-set access for model selection, performance tuning or acceptance decisions. Use validation or synthetic data; any final test evaluation is separately approved and never used to tune.
6. Stop at each approval gate. If uncertain, document the ambiguity rather than inventing intent. Never merge into main or another branch without instruction.

## Practical constraints
Use separate output directories and immutable manifests; record exact Git SHA, dirty status, data checksum/split indices, full parameters, software/device versions, RNG and precision settings, and timing methodology. Preserve existing logging/telemetry contracts and checkpoint compatibility or document an explicitly approved migration. Do not commit raw datasets, large profiler captures, credentials or workstation results unless specifically approved. No destructive git commands. Use the existing test commands in the Developer Guide. Maintain a concise decision log and next action in the tracker.


## Autapses and LIF order (D32/D33)
D32/D33 approved 2026-12-16; see docs/rsnn_model_conventions.md. Default topology remains no autapses. Enabled mode uses delayed self-feedback and the effective diagonal in the local e-prop state Jacobian; no shared factorization in enabled mode. Persist actual topology and reject incompatible restores/exports. D33 keeps leak(previous post-reset state) + current contribution, clamp, threshold/refractory, reset. No leak-order hyperparameter. D32 accepted with caveats; D33 documented and unchanged. Preserve local evidence and await explicit P4 reference approval before R1.


## P4 initial resource budget (2026-12-16)
Use the pinned W0–W2 runner and preserve all attempts. Full regression once; no redundant historical probes when source/scope match. W1 targeted matrix, W2 three measured pilot repeats after diagnostic and warmup, selectively extend when useful. No silent reduction of batch/steps, data substitution, weakened correctness checks or pooling dissimilar sessions. Historical P4 budget; initial W0–W2 accepted and R1 frozen. No real held-out access, larger-scale experiments, workstation jobs or optimization without separate approval. Review evidence before expanding scope.


## Cumulative P5 assessment — approved 2026-12-16

Follow the [fixed cumulative protocol](docs/rsnn_performance_p5_cumulative_protocol.md). 28 exact short pairs, 10 exact real capture pairs before clean measurements, 24 timing pairs, two clean two-copy CUDA e-prop memory pairs. 144 training executions / 264 updates, conditional W0 only. R1 frozen; no automatic extensions or acceptance. Local results pending.


## Formal cumulative P5 closure — 2026-12-17

User accepted the cumulative assessment with all documented caveats. [Evidence register](docs/rsnn_performance_p5_closure.md) and [post-P5 review](docs/rsnn_post_p5_work_packages.md). 144 executions, 264 updates, 72 exact matched pairs, 1935 verified regression records; scoped CUDA BPTT and two-copy CUDA e-prop memory improvements. No additional experiments or P6 implementation; R1 and P5 pins unchanged. Historical status descriptions above are retained as chronological records.


## N1a static naming audit — 2026-12-17

[N1a audit](docs/rsnn_n1a_semantic_naming_audit.md) documents the prioritized semantic inventory, glossary, caller/schema compatibility boundaries and one-identifier-at-a-time e-prop-first proposal. First candidate E01: pre -> state_derivative_traces inside grads_batch only. No production code, experiments, historical evidence or P6 implementation changed. Review each rename and agree validation budget separately.
