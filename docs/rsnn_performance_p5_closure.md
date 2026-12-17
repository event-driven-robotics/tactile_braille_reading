# P5 closure — cumulative eager optimization against frozen R1

**Accepted and formally closed 2026-12-17 by explicit user decision.** Retain P5.0–P5e.2 with all individual caveats and the cumulative results below. No further P5 timing campaign, experiment, production modification, R1 promotion, merge or P6 implementation authorized. See [R1 contract](rsnn_performance_p4_reference.md), [fixed cumulative protocol](rsnn_performance_p5_cumulative_protocol.md), [P5 plan](rsnn_performance_p5_plan.md) and [next work-package review](rsnn_post_p5_work_packages.md).

## Immutable source and evidence register

| Item | Identity |
|---|---|
| Frozen scientific reference R1 | e49821cb75b5a862a5d229a7efc80fb40e5a36eb |
| R1 tree | b25cd1f9736ec97173d946cb5895620a82ec8897 |
| Accepted cumulative P5 production | bf71ca9397a97c00e30552bf85658324b04344da |
| P5 tree | 2877970821225828ec70ab9bc70b5eb27bf14902 |
| Measured clean checkout / cumulative harness | 9b0048e104a738a6184716ce7104ecf42941d654 |
| Earlier P5e.2 full regression checkout | 2cb6202e720f30a97d1a5e7adab68d6848402de4 |
| Lock SHA256 | 0c43b860559367062b1bf283cdc3d70541df21291ed042046283220af41da28c |
| Cumulative probe SHA256 | 3b90d8ac22eaae09a0e901f294d64393e34b7c35addf9be859a3f2c386f0bd83 |
| Cumulative shell runner SHA256 | 7ebeb99677b1e5ead6210c20ed0c9214168288f26098dbce1b2b0fce8c7652ed |

Permanent local evidence: results/rsnn_performance/p5/cumulative/run_20261216_183849_07Hthk/ and adjacent run_20261216_183849_07Hthk.zip and SHA256 sidecar. Archive SHA256 **1a8ce7e95c08ba718228380a33315deac9dfaf5bbbe97ec951643e5607f31fa8**. 509 ZIP entries; CRC passed, exit status 0. comparison.json SHA256 c97c7fbc8f6ad168c2f74cf1f12959b8676825d7f7d8a79aeb1f498ef692c5de; full.xml SHA256 c16ebdbe9a6f93f771d32fcefe9e97d0991edbc8c9b0abc853e5102432b1efc6. Report, summary CSV, five figures and raw records already present. Do not overwrite or regenerate original evidence. Local original/backup presence and CI are not independently verified; uploaded ZIP was reopened at closure.

W0 reused the original approved P5e.2 final archive (SHA256 f231fde0e761d6251808f3437cdfec9f89dca35aaa06877cb9f3c558f6098db4) after runner provenance/CRC/JUnit validation. Independently parsed the included full.xml: 1935 distinct test cases, zero failure/error/skip nodes. The original historical ZIP was not independently reopened at this closure. No new regression execution.

## Scientific gates

| Evidence | Accepted count |
|---|---:|
| Verified exported tracked blobs R1/P5 | 98 / 118 |
| Worker manifests, production/helper hashes and stable environments independently checked | 92/92 |
| W1 exact captured pairs (14 cases per device) | 28/28 |
| W2a/W2b exact captured pairs before clean measurements | 10/10 |
| W2a exact final warmup pairs | 8/8 |
| W2a exact final measured timing pairs | 24/24 |
| W2b exact final clean memory pairs | 2/2 |
| Total matched pairs | 72/72 |
| Native training executions / updates | 144/144 / 264/264 |

Independently reopened raw worker records, compared config/input/label identities and exact scientific fields for all 72 pairs, full captured fields for 38 captured pairs, and each clean/warmup final scientific record against its own captured control. Source and stable environment start/end equal; export end verification passed in runner. No cross-device exactness claim. The P4 helper does not independently materialize every internal eligibility array; existing mathematical oracle tests retain their original scope and tolerances. Clean arms do not capture every intermediate. No convergence or exhaustive configuration claim.

Trusted source SHA256 cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02; ordered training membership cbd30562ad7b465519c940297b8983b3e881b692fcdc7860ef75e20cbce77b8b; validation membership 778d5195d405503aafea20cdaee1f31a4a0b42dac9ab188e36094f7ba9f93073; input c694385e41d76137363fc38493c77f82a25377c6cdd0220d8a9fd80a4e26c642; labels 356a6f95de16c1c908c6c2f9f4be5c5e41976243c20d685b37c8dd8404869f27; preprocessing identifier 31e1dddeec17f77e1a35a1d90c8096081f88e7d6e52431fa9d3214d53084edea. Held-out rasterized/evaluated false.

## Accepted cumulative runtime results

Canonical W2a B128/T3700/I24/H12/C6, one copy, FP32 8-bit, seed42, hard reset, no clamp/filtering/noise/autapses. WSL2, Intel i7-1360P, RTX A500 Laptop GPU, torch 2.13.0+cu130, NumPy 2.4.6, two CPU threads, highest matmul precision, CUDA matmul TF32 false. Three contemporaneous counterbalanced pairs, independent fresh processes; separate session warmup (not in-process steady state). Native training includes loading/transfer/checks/optimizer, excludes setup. GPU utilization snapshots do not establish exclusive occupancy.

| Device / mode | R1 median s | P5 median s | Median paired runtime reduction % | Faster pairs | R1/P5 relative range % | Disposition |
|---|---:|---:|---:|---|---|---|
| CPU linear BPTT | 16.1810 | 16.6483 | -1.970 | 1/3 | 4.67 / 2.32 | No clear benefit |
| CPU exponential BPTT | 15.5643 | 15.3757 | 1.211 | 2/3 | 0.31 / 8.80 | No clear benefit |
| CPU Bellec | 3.4453 | 3.3546 | 0.695 | 2/3 | 4.03 / 16.96 | Inconclusive |
| CPU Frenkel | 3.4726 | 3.4082 | 1.854 | 2/3 | 18.63 / 5.85 | Inconclusive |
| CUDA linear BPTT | 15.9677 | 14.9211 | 8.395 | 3/3 | 2.60 / 6.62 | Practical improvement |
| CUDA exponential BPTT | 15.1513 | 14.0912 | 6.997 | 3/3 | 6.05 / 8.58 | Practical improvement |
| CUDA Bellec | 8.1492 | 7.5674 | 7.139 | 3/3 | 23.08 / 5.10 | Promising but inconclusive |
| CUDA Frenkel | 8.0797 | 7.9129 | -0.568 | 1/3 | 27.09 / 59.34 | Inconclusive |

Reduction is median of paired percent reductions, not reduction of separate medians. Practical threshold >=5% and >=2/3 faster with <=10% ranges; no statistical significance inference from n=3. None has median paired deterioration >5%, but no general non-regression claim for variable arms. CPU e-prop remains about 2.3x faster than CUDA at H12; this does not isolate launch overhead or predict larger H.

## Accepted cumulative memory results

| Single-copy CUDA mode | R1 allocated peak MiB | P5 allocated peak MiB | R1 / P5 reserved MiB |
|---|---:|---:|---|
| Linear BPTT | 390.648 | 390.328 | 450 / 464 |
| Exponential BPTT | 293.116 | 292.796 | 352 / 366 |
| Bellec | 205.515 | 205.195 | 284 / 258 |
| Frenkel | 205.515 | 205.195 | 284 / 258 |

All single-copy allocated peaks decrease 335872 bytes (0.3203125 MiB), below 5% practical threshold. Maximum of three clean peaks per revision. CPU process HWM decreases descriptively 0.90–1.89%; process memory includes setup/interpreter, excludes aggregate workers and is not tensor storage.

W2b: CUDA Bellec and Frenkel each use two consecutive B64 batches, same audited first128 training rows, T3700/H12, 24 original / 48 expanded input features, FP32 8-bit. One captured and one clean pair per algorithm. Identical observed clean results for both algorithms:

| Metric | R1 | P5 |
|---|---:|---:|
| Peak allocated bytes | 246779392 | 194618880 |
| Peak allocated MiB | 235.347 | 185.603 |
| Peak reserved MiB | 290 | 222 |
| End allocated bytes | 11397632 | 11397632 |

Allocated reduction **52160512 bytes / 49.744140625 MiB / 21.136494%**; both pass 5% memory screen. P5 Frenkel reproduces earlier P5e.2 clean peak exactly. This is one observed pair per algorithm, not a replicated statistical estimate. Reserved reduction 23.45% describes caching, not live tensor size. No two-copy CPU/BPTT or timing claim. No H50/H450, other realistic copy counts, full-dataset or convergence claims; no phase attribution from clean peaks.

## Individual retention and closure

Retain P5a refractory dense update, P5b probability reuse, P5c Jacobian reuse (simplification), P5d history reduction (measured local hidden memory saving; original whole-training no-clear-benefit and CPU timing caveats), P5e.1 quantized weight reuse (redundant computation elimination, no independent timing/memory benefit or non-regression claim), P5e.2 input expansion reuse/release (observed 19.276% incremental Frenkel two-copy peak reduction; no general timing claim). See [P5 plan and evidence links](rsnn_performance_p5_plan.md), [P5a/b audit](rsnn_performance_p5ab_evidence_audit.md), [P5c](rsnn_performance_p5c_protocol.md), [P5d](rsnn_performance_p5d_protocol.md), [P5e.1](rsnn_performance_p5e1_protocol.md), [P5e.2](rsnn_performance_p5e2_protocol.md). Do not sum incremental percentages or attribute all cumulative savings to one patch.

**Disposition:** P5 closed. Preserve immutable R1 and accepted P5 production pin for future comparisons. No automatic experimental extension, additional timing, new reference, merge or P6 implementation. Naming/readability review is separate; subsequent changes need their own approval and exact validation. No training or new tests run during closure.
