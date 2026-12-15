# P3 correction and disposition register

2026-12-15 | Immutable L0: 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7.
P2 closed in revised scope; D01–D31 approved. P3 authorized by user, D09 accepted with documented numerical caveats; D18–D22/D24 data correction candidate implemented pending validation. This register controls implementation and acceptance, not R1 promotion. No R1 approved. Keep detailed evidence in the linked reports; later findings append here. Each entry must receive a documented disposition, implementation commit where applicable, matched L0 and corrected evidence, independent regression tests, and explicit review before R1. Do not equate "measured" or "policy approved" with "fixed".

## Mandatory scientific corrections and contracts

| Finding | Approved decision(s) | Required correction / acceptance gate |
|---|---|---|
| A01 | D05,D06,D08 | Copy/selected/checkpoint layers preserve threshold-noise and other model semantics; explicit nominal/noisy evaluation; trusted legacy migration. Verify fixed injected draws and roundtrip. |
| A02 | D03,D07 | Zero noise consumes no random draws; matched forward and gradient results, document changed RNG trajectories. |
| A03 | D11,D12 | Gate both entire local eligibility recursions using actual pre-clamp derivative, equality passes; both input/recurrent weights and both modes. |
| A04,A27 | D09 | Implemented a1b4ea2, validation passed and user accepted 2026-12-15 with documented numerical caveats. Saturating signed linear leak, no oscillations; zero derivative inside and at dead-zone boundary. Validate forward, BPTT, matched-input CPU/CUDA comparison. |
| A05 | D22 | Unified half-open floor grid, ceil length, explicit final partial observation bin and fixed dt; reject negative/nonfinite, count late cropping/collisions. Both encodings and boundary-adjacent representable values. |
| A06,A23 | D05,D07 | RNG-neutral copy; separate initialization, shuffling, training/evaluation noise and tie RNG; serialize relevant states, test cadence invariance and replay. |
| A08 | D16 | Preserve sum over batch/time and layer multipliers for e-prop. Do not equate monitored NLL to manual gradient objective; normalization separate. |
| A09 | D08 | Versioned safe tensor/config checkpoint; explicit trusted legacy opt-in, no automatic unsafe fallback. Actual inference and resume tests. |
| A10 | D14 | Skip frozen gradient computation/accumulation; retain fixed weights in forward and feedback. Test all nonempty trainability combinations. |
| A11 | D01,D02 | Gaussian std percentage of nominal threshold; scalar per layer/timestep shared over samples/neurons, independent draws across time/layers. |
| A12 | D17 | Surrogate centered on sampled threshold, nominal positive width/amplitude (.3/nominal for Bellec, gamma for Frenkel); finite behavior at zero, tiny and negative sampled thresholds; refractory gate. |
| A15 | D23 | E-prop full causal history, task error/gradient and classification final K; loader does not overwrite; separate BPTT full-trial default and explicit existing late-loss compatibility; full diagnostic traces. |
| A17 | D18,D19,D20 | Strict schema, length, integer IDs, class/selection and range validation, explicit feature order, resolve all-taxel selection consistently, no silent fallback/negative wrap. |
| A18 | D21,D24 | Dataset/preprocessing/ordered membership identities, source and trial provenance. Provenance record-only, never model input/target/weight/optimizer signal or implicit split change. Separate approval required for group-aware splits. |
| A25 | D13 | E-prop no unnecessary autograd; preserve BPTT graph, compare gradients, optimizer, histories and memory in actual training. |
| A28 | D18 | **Zero-based indexing end to end.** Remove undocumented subtraction for canonical zero-based FA/SA; explicit import conversion only for declared historical one-based data. Reject invalid IDs before casting/indexing. Preserve physical-to-feature mapping across ordered selection and input copies, checkpoint/export and numeric diagnostic labels. |
| A29 | D20 | Explicit versioned encoder schema compatibility, modern FA/SA and ON/OFF rows plus historical nested sigma-delta; canonical empty (0,2) streams. Other encoding families not silently claimed supported. |
| Dynamics extensions | D04,D10,D11,D15 | Sampled threshold soft reset, refractory suppresses next R emissions but integrates, preserve agreed operation order and detached emitted reset. Distinguish Bellec filtered eligibility, neuron-factorized Frenkel and extended reset/clamp-aware Frenkel; no chip-exact claim. |

## A28/D18 dedicated acceptance checklist (all unchecked; P3)
- [ ] Independent marker events for physical taxels 0 and last, both streams, full/reordered/subset selection; correct exact feature coordinates for each supported schema.
- [ ] Current raw encoder outputs pass canonical loader with no index shift; declared historical one-based import converts exactly once; ambiguous/invalid base rejected. Existing one-based synthetic tests explicitly label their format, not used as canonical convention.
- [ ] Input copies and actual network projections agree with independent physical map; class IDs, neuron indices and timestep/trial IDs zero-based.
- [ ] Compare actual file train/validation inputs against P2e legacy and index-only oracle at 3700ms/1ms; every one of 1080 inspected samples changes, recover 11134 occupied taxel-zero bins, 1773408 changed coordinates, retained physical coordinates agree after inverse shift. Compare same exact dataset hash/split/order; no claim that these counts apply to other data/configs.
- [ ] No implicit +1 in numeric channel/neuron diagnostic labels, no silent negative indexing. Audit downstream consumers and explicit hardware address map/inverse; human menu numbering is not a data index.
- [ ] Persist preprocessing schema/version, channel base, ordered feature and class maps with checkpoints/artifacts. Reject mismatched maps or require explicit migration. Legacy models trained on shifted inputs must not silently run on corrected input mapping. Keep original artifacts immutable.
- [ ] Measure relevant matched legacy/corrected validation training separately before R1; prior HPO results labeled legacy preprocessing, not automatically discarded or deemed equivalent.

Evidence: [initial data cases](rsnn_performance_p2e_initial_results.md), [feature/index and actual dataset audit](rsnn_performance_p2e_index_results.md), [actual binned-input impact](rsnn_performance_p2e_impact_results.md), [delayed supervision](rsnn_performance_p2e_delayed_output_review.md). Actual encoded file SHA256 cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02. Both streams IDs 0..11. Legacy drops ID0, shifts remaining IDs and leaves final slot empty; index-only candidate recovers 11134 bins in G–L seed42 train/validation. Floor produces zero additional changes at this specific resolution. Historical run attribution requires matching file/config/revision. No accuracy impact measured.

## Remaining finding dispositions to investigate/review

| Finding | Owner stage | Required decision/evidence (not yet approved implementation) |
|---|---|---|
| A07 | P2f | Distinguish floating master, quantized codebook Q, physically active M*Q; diagonal structural zeros even binary. Actual export/telemetry and downstream consumer checks. |
| A13 | P2f | Inference saved config/CLI conflicts, class/feature identity, batch capacity, dtype/device, warm start vs exact continuation. |
| A14 | P2f/P2g | Epoch batch-mean vs sample-weighted reporting and debug axes/quantized projection; do not silently change objective. |
| A16 | Deferred: separate work package | HPO test completeness gating; user explicitly excluded from this branch's implementation and acceptance gate. Preserve finding and coordinate integration. |
| A19 | P2f | Nonfinite/failing evaluation batch must not silently report subset accuracy; test all metric modes and finite checks. |
| A20 | P2f/P3, D25 | FP32 standard approved; retain explicit FP64, matched FP32 L0 and corrected baseline; actual FP16 failures recorded. Review rejection/mixed precision, accumulation and conversion policies; no silent dtype or arithmetic changes. |
| A21 | P3/P4 | Update stale docs/defaults/capability labels and tests to approved semantics; no unrelated behavioral changes. |
| A22 | P5+ | Avoid redundant histories/softmax/allocations only after R1, preserve all outputs and gradients; profile first. |
| A24 | Deferred: separate work package | Legacy early stop semantics; user explicitly excluded from this branch's implementation and acceptance gate. Preserve finding and coordinate integration. |
| A26 | P2f | Predictions and exported activity must identify same noise realization or explicitly distinguish; refractory and e-prop output metadata; full diagnostic recording. |
| Hardware clock address7 overlap | P2f/review | Explicit protocol mapping vs array indices; do not assume address-only decoder or change external convention without specification. |

Crosswalk evidence: [original finding register](rsnn_performance_p1_audit.md), [roadmap](rsnn_performance_plan.md), P2b noise replay and profiles, P2c W1/W23, P2d W1/paper/train/copy RNG reports. For each item carry unresolved combinations to P3/P4 review; no exhaustive correctness claim. Additional discovered defects must append to this register rather than disappear in experiment notes.


## D25 precision acceptance additions (2026-12-15)

[Verified learning precision evidence](rsnn_performance_p2f_learning_precision_results.md), commit 22cfcd8. User approved FP32 standard. All FP32/64 W1 arms finite; all eight FP16 arms fail first update. Legacy linear BPTT CPU FP32/64 trajectories diverge (one hidden spike and 62 quantized codes by update3); D09 correction and matched precision retest required. Exponential BPTT and both e-prop modes preserve hidden spikes and all 8-bit codes for three updates, not general equivalence.
- [ ] Resolve FP32 default consistently across CLI, NNI, controlled runners, data, layers, training/inference and documentation. Explicit FP64 remains available. Do not silently cast legacy checkpoints.
- [ ] Re-run D09 and relevant mathematical/gradient oracles in FP32, compare with FP64; specify tolerances prospectively, do not demand bitwise equivalence across dtype.
- [ ] Establish matched FP32 L0 and corrected FP32 realistic profiles; keep FP64 legacy measurements. Separate precision change from optimization speed claims.
- [ ] Review FP16 rejection/mixed-precision support, wide accumulation, nonfinite master checks, TF32 and quantizer working precision explicitly. D27 now approves rejection of native FP16 training and finite validation; exact implementation and performance checks remain P3/P5 tasks.


## P2f monitoring and persistence evidence additions (2026-12-15)

[P2f monitoring results and approved decisions D26–D31](rsnn_performance_p2f_monitoring_results.md), commit 3e0282d; [checkpoint results](rsnn_performance_p2f_checkpoint_results.md), commit 6cefe82. All new acceptance tasks below remain unchecked; D26–D31 approved 2026-12-15, not authorization for P3.
- [ ] A07: confirm deployment receives active masked matrix and explicit connectivity, distinguish master/codebook/active telemetry and denominator; diagonal-only change leaves active connectivity exact.
- [ ] A19: all metric modes reject injected missing batch and NaN activity; finite checks detect quantization-masked NaN masters incl frozen, invalid gradients/state, and reject partial artifacts as valid accuracy. Distinguish legitimately undefined diagnostic values. FP16 native training failure policy explicit.
- [ ] A13/A28: strict ordered feature/class identity, config coherence and finite weights, reconstruct batch-size-dependent runtime state, explicit precision conversion and trusted import only; inference/warm start and optional continuation distinguished.
- [ ] A14: actual training-log baseline and corrected partial-batch reporting; time-axis count then sample mean, pre-update quantized output projection, explicitly aggregate batch-dependent regularizers without changing learning objective.
- [ ] A26: all12 expected-eval/trace pairs matched in measured setup because RNG is restored; not proof of general separate-pass consistency. Obtain discriminating legacy non-forking/intervening RNG baseline before correction. Same-realization predictions/scores/full trace and tie policy; distinguish probabilities from spikes. Actual legacy circuit exporter emits 384 fictitious output events per e-prop sample in 64x6 test, reject probability export and retain valid hidden spike export. Preserve refractory history when applicable; no imaginary readout spikes or hardware clock-address redesign.

User approval 2026-12-15: D26–D31 approved in full as presented, P2f closed and P2g authorized. A07/D26, A19/A20/D27, A09/A13/A28/D28, D29, A14/D30 and A26/D31 acceptance requirements remain mandatory, not implemented. Full continuation deferred until after R1. A14/A26 outstanding discriminating baseline measurements carry to P2g. No P3 authorization.


## P2 closure and P3 D09 entry (2026-12-15)

User authorized P3 if remaining evidence ready; explicitly deferred HPO A16 and early stopping A24 to another work package. [Final P2g results](rsnn_performance_p2g_final_results.md), commit 1e5239c; actual A14 logs and A26 noisy mismatch now measured. No additional HPO/early stop policy or implementation required here. All other acceptance requirements remain, especially A28/D18 zero-based indexing, A29/D20 and D22. No R1 or performance optimization authorization.

D09 isolated implementation a1b4ea2 (both RSNN neuron classes, finite nonnegative linear decrement, sign times ReLU of magnitude minus decrement). Regression 0fe00a2, matched corrected phase runner f0ca186, precision runner 02fd9b9. All validation pending user-run WSL. No scientific correction accepted yet. D09 baseline references P2c scalar/tangent, P2f.1b W1 learning precision, P2g full phase evidence. No legacy artifact migration by this commit; do not silently treat old linear models as equivalent, D28 still required. Next after D09 review: coordinated A28/D18, A17/D19, A29/D20 and D22 data contracts, explicit import and feature-map identities. Keep all original historical measurements and test harnesses immutable. 


### D09 validation results (2026-12-15)

[Detailed results and caveats](rsnn_performance_p3_d09_results.md), commit 94a1b38. Uploaded ZIP directly inspected, integrity and member checksums recorded. Dedicated 20/20 tests and full 228/228 suite pass. All six JSON reports COMPLETE, 24 finite W1 updates and 24 finite phase updates; exact repeat/prefix control within arms. Direct comparison with uploaded P2f/P2g archives: exponential unchanged across all recorded scientific fields, all 12 W1 optimizer updates and full-duration phase scientific hashes/RNG. Linear changes expected. W1 corrected FP32/64 all spikes identical but residual derivative boundary sensitivity (hidden post-reset states straddling decrement; CPU1/1/1, CUDA0/2/1 gates differ), final code mismatch12 on both devices, max gradient rel L2 .134894/.134873. Same-dtype FP32 CPU/CUDA exact discrete spikes and codes, max relative grad2.24827e-7; FP64 max8.702681e-4 vs L0 .806732514, final code mismatches2 vs62. Not cross-precision equivalence or universal numerical parity; no tolerance band or smoothing proposed. Linear full batch median L0->D09 CPU14.890602->18.341286s, CUDA14.869177->15.307930s; GPU peak306.354->403.887MiB. Exponential timing control also varies, no statistical performance claim; optimize after R1. Recommend D09 acceptance, not yet user-approved. D28 checkpoint semantics/version gate remains. Next after acceptance D18–D22/D24; no new production edits, no R1. A16/A24 deferred unchanged.


### D09 acceptance and data contract implementation (2026-12-15)

User explicitly accepted D09 with documented numerical caveats and authorized D18–D22/D24. D09 report d54f689; implementation and measured evidence unchanged. [Data contract candidate and executable validation protocol](rsnn_performance_p3_data_contract.md), commit 92b6279. Loader 7f21c19/e3b82f2/c1167a4; provenance helper 8cc5c89; producer updates 6f0b3d5/5d6a405/cab11c4/5c88205/174bcc8; CLI and NNI integration 7500db1/1d4eefa; builder 6de2fd6; metadata/monitor 154417b/a37d793. Versioned zero-based rows, explicit provenance-backed historical base, exact audited file hash exception, nested ON/OFF mapping/DataFrame/list support, half-open floor/ceil time grid, strict selection/stream validation, canonical empty row shapes, feature/copy/class identity, ordered source membership and per-repetition record-only manifests. Original files not overwritten. Checkpoint import temporarily fails closed pending D28 (no silent migration); D23 unchanged, HPO and early stopping redesign excluded. Tests ef3c17f/bd2a16e/60771c3, fixture declarations 8abdf5f/cdb6a70. Probe e33b2de/19c985c/5f4c1b0 verifies exact P2e coordinates and P2g membership/tensor hashes, matched same-D09 FP32 linear BPTT one epoch per data arm on CPU/CUDA with validation only. Previous P2e and P2g archives directly re-opened to verify expected identities. No new tests executed here, no acceptance boxes closed for data package, no R1. See protocol for commands and remaining constraints. Next after local validation and user acceptance: D01–D04/D10–D11.


### Data candidate results and regression gate (2026-12-15)

[Real-data validation report](rsnn_performance_p3_data_results.md), commit e1c8de5. Archive inspected directly, both JSON COMPLETE at e44f7ad, no errors. Exact 1080/1080 affected records, 11134 recovered occupied bins, 1773408 changed coordinates, no extra floor changes at 1ms, identical archived ordered membership and label/legacy tensor hashes, corrected tensor hashes match CPU/CUDA. All four D09 one-epoch arms finite, seven updates each, matched initial masters and within-device starting/ending RNG fingerprints. Online expected accuracy .163294 -> .172222; online silence .829762 -> .510714; validation chance .166667 and all output silent in all arms, no efficacy/convergence claim. CPU wall122.245->113.479s; CUDA117.685->120.127s, descriptive only. Dedicated pytest log missing file, zero tests ran; full suite 228 passed without HEAD evidence, cannot certify candidate's new tests. Remote test file exists at measured HEAD and branch, blob c51e5de194153c8f4bf7df178a21531fc2436152. Cause of local absence unverified. Rerun regression with checkout identity, no expensive training rerun if unchanged. No production changes, no acceptance of full data package, D09 accepted, D28 gate remains, HPO/early stop deferred.


### Data regression retry passed (2026-12-15)

[Updated data validation report](rsnn_performance_p3_data_results.md), commit 64f1d08. Retry ZIP integrity and member hashes verified; HEAD 5b02ace, test blob c51e5de, no short-status output. Commit comparison with real-data measured HEAD e44f7ad confirms exactly three documentation-only commits; production/test/harness unchanged. All 100 dedicated tests (95 new + 5 existing) pass in 6.42s; all 323 full-suite tests pass in 9.87s, no failures or skips reported. 36 marker/copy/projection and 18 independent boundary cases pass; current NNI producer schema/provenance, invalid records, split/identity and historical imports pass. Original missing-file cause unknown, regression blocker resolved. Real-data evidence remains applicable without rerun. Recommend acceptance of implemented D18–D22/D24 scope, pending explicit user acceptance. Historical standalone end-to-end execution, notebooks and external hardware protocol not certified; D28/D31 gates and prior silence/learning caveats retained. Next D01–D04/D10–D11 after acceptance. No production edit, no R1, HPO/early stopping deferred.
