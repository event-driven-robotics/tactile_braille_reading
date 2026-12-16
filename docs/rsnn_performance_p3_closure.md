# P3 closure — scientific corrections and evidence index

**Closed and accepted: 2026-12-16.** User explicitly accepted D26/D30/D31 and D32 with all documented caveats, confirmed D33, and authorized P4 specification. All D01–D33 accepted for their tested scope. This is not R1 promotion, exhaustive Cartesian-product certification, a speedup claim, or a hardware certification.

- Immutable historical L0: `608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7`.
- Final validated P3 source / proposed R1 candidate: `e49821cb75b5a862a5d229a7efc80fb40e5a36eb` (clean measured tree).
- Detailed decisions: [correction register](rsnn_performance_p3_correction_register.md). [Model conventions](rsnn_model_conventions.md) explains the equations, autaptic local Jacobian and LIF order. [P4 reference proposal](rsnn_performance_p4_reference.md) is the next approval gate.

## What changed and where to find the evidence

Counts are successful tests in the relevant package's reported suite (some dedicated suites also include earlier tests); do not sum dedicated counts or treat earlier suite totals as final counts. All final decisions carry the qualifications in their individual reports.

| Decisions | Accepted change | Measured revision | Dedicated / cumulative full | Detailed evidence |
|---|---|---|---:|---|
| D09 | Signed saturating linear leak; exact boundary derivative rule | 2e2a891 | 20 / 228 | [D09](rsnn_performance_p3_d09_results.md) |
| D18–D22, D24 | Zero-based physical maps, schema and grid validation, split and dataset provenance | e44f7ad real; 5b02ace tests | 100 / 323 | [Data](rsnn_performance_p3_data_results.md) |
| D01–D04, D10–D11 | Threshold noise, realized-threshold reset, refractory and clamp dynamics | 6b3f1ee | 162 / 465 | [Dynamics](rsnn_performance_p3_noise_results.md) |
| D05–D07 | RNG-neutral independent copies and separate replayable streams | 874d1e4 | 68 / 533 | [RNG](rsnn_performance_p3_rng_results.md) |
| D12–D17, D23 | Local e-prop mathematics, frozen targets, no unnecessary graph, supervision | c2b9195 | 336 / 853 | [E-prop](rsnn_performance_p3_eprop_results.md) |
| D25, D27 | FP32 standard, explicit FP64, fail-closed numerical boundaries | 179a183 | 312 / 1165 | [Integrity](rsnn_performance_p3_integrity_protocol.md) |
| D08, D28–D29 | Restricted checkpoint and exact scientific identity; fresh warm start, not continuation | 0fb04b1 | 89 / 1254 (8 integration) | [Persistence](rsnn_performance_p3_checkpoint_protocol.md) |
| D26, D30–D31 | Master/codebook/active separation, sample-weighted reports, same-forward typed traces | fe6265f | 107 / 1361 | [Monitoring](rsnn_performance_p3_monitoring_protocol.md) |
| D32 | Optional one-step-delayed autapses, default off; local Jacobian and topology provenance | e49821c | 275 / 1636 | [Conventions and autapse results](rsnn_model_conventions.md) |
| D33 | Retain leak(previous state) + current contribution, clamp, threshold/refractory, reset | e49821c | No new equation change | [Conventions](rsnn_model_conventions.md) |

## Final validation and limitations

Monitoring retry: 107/107 dedicated (16.46 s), 1361/1361 full (65.43 s), eight exact matched comparisons and eight production configurations, clean fe6265f, CPU and CUDA COMPLETE, exit 0. First attempt: 107 dedicated passed, 1356 passed / 5 failed full; four outdated schema assertions and one connection-count assertion corrected without changing runtime equations. Both original attempts retained.

Autapses: 275/275 dedicated (13.77 s), 1636/1636 full (69.73 s), eight exact default-off matched comparisons, sixteen enabled production configurations across CLI/NNI and CPU/CUDA, clean e49821c, CPU/CUDA COMPLETE, exit 0. PyTorch 2.13.0+cu130. All four CUDA e-prop best-model configurations selected rep2. 24 connectivity exports and 32 metric archives inspected previously. Enabled vs disabled changed activities and selected masters in all eight matched configurations and gradient/optimizer records in all 16 updates, despite equal reported loss/accuracy in these small synthetic fixtures. Default off preserves the validated behavior under the matched conditions; predecessor modules share the current forward path, not two independent checkouts. Enabled e-prop uses receiver-specific local eligibility, potentially much more expensive than factorized mode; neither global BPTT equivalence nor real Braille benefit is established. Production BPTT smoke uses unfiltered inputs; filtered forward/checkpoint cases are covered by dedicated tests.

Other inherited caveats: D09 threshold/linear dead-zone/quantization-boundary sensitivity across dtype or backend; no cross-device or cross-precision bitwise promise. Real data correction audited 1080 train/validation records, 11134 recovered occupied bins and 1773408 changed coordinates at 1 ms; one-epoch evaluation was silent/chance, not a convergence study. Exact interrupted continuation, cross-dataset checkpoint transfer, arbitrary historical pickle migration, full notebook/hardware interoperability, clock/address overlap and mixed precision remain outside certification. Per-file atomic publication is not a multi-file transaction or power-loss guarantee. Legacy A16 HPO and A24 early stopping explicitly deferred; A22 optimization deferred until R1. Historical traces cannot retroactively establish same-forward alignment. The earlier real-data, numerical and measurement limitations remain in their individual reports.

## Immutable local evidence catalog

SHA-256 values below are from earlier inspected archives and recorded reports, not a fresh read of the experimenter's filesystem. Older archive locations are not asserted; locate by exact basename and checksum within the experimenter's retained evidence. Paths of the last packages are recorded relative to the repository. Keep raw folders, original ZIPs, sidecar checksums, failed attempts, logs and generated synthetic artifacts. Do not delete, overwrite, recompress originals, or add large results to Git. A local checkout is not itself an independent backup; an additional verified copy is recommended.

| Original ZIP | SHA-256 |
|---|---|
| rsnn_p3_d09.zip | 6d4974104b24ff972d4f4513e237a4f04630acc213dfcc8c51e9b233168580bf |
| rsnn_p3_data.zip | 5b6cdcea401001b1e54d1bd1d1edc593a15b5fa6ab38fb2594eb4b2d14f9f7cb |
| rsnn_p3_data_tests_retry.zip | e280c68feaae7e5f0800ddf13a7ae39fb226ede50f5cf9fae2ad5fbc5579681e |
| rsnn_p3_noise.zip | 980c465fdc08c819b4810ce93d57d0e2028aab8a7d0e0b4510a7dc045f23c216 |
| rsnn_p3_rng.zip | 51c34cf0383fe8a8cd8770b22ce14416a9ea87ca2af9aa8b1c61e915cbec2882 |
| rsnn_p3_eprop.zip | 9489e876196ae3e44ba701a02dfb2cf0d94c46d70031f62402b0a5371fc1bdc1 |
| rsnn_p3_integrity.zip | 4c8bb64e9ee9dc5450b5e0727b6f93f4fab88bb464eb25de08b271eaeaa16248 |
| rsnn_p3_checkpoint_bfz6KO.zip | 5cb23868bf5030a117e38cef62bb144a2e3e5e2bc5eaf361656e713bbace505c |
| run_20261216_101723_GSfSRx.zip (failed monitoring) | 3dbc61d1e4cb6b076f1f01dbfc0d1a5806d89517ae3c9550f1b3c07cc37190d4 |
| run_20261216_102218_TrITJD.zip (successful monitoring) | 5eb05847801aee6067f36e23497d4902e27a63de80b245fd9a9ff56380ce4c63 |
| run_20261216_110522_sVo94s.zip (autapses) | f5ac83638ba8c809ece4c5555dcc3c66e3e0112b5bac73b73996258041dc3afa |

Recorded local paths:
- `results/rsnn_performance/p3/checkpoint/rsnn_p3_checkpoint_bfz6KO/rsnn_p3_checkpoint_bfz6KO.zip` (copied destination prescribed earlier; verify locally).
- `results/rsnn_performance/p3/monitoring/run_20261216_101723_GSfSRx.zip` and `run_20261216_102218_TrITJD.zip` beside their raw directories.
- `results/rsnn_performance/p3/autapses/run_20261216_110522_sVo94s.zip` beside its raw directory.

Use `sha256sum` and `unzip -t` for local verification; never recreate a missing historical artifact and label it original. Any missing evidence is a preservation issue, not permission to retroactively substitute runs. No new runtime or dataset work performed during closure; remote documentation only.

## Next gate

P4 is open, reference specification proposed. No approved R1 tag or reference promotion yet; P5–P7 optimization blocked. A newly discovered defect must be recorded, scoped and reviewed before affected reference comparisons resume.
