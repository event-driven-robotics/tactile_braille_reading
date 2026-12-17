# P5a/P5b independent evidence re-audit — 2026-12-16

## Disposition

- P3/P4 and P5.0 retain their previously approved scope. R1 remains immutable at `e49821cb75b5a862a5d229a7efc80fb40e5a36eb`. The P3 closure, P4 baseline and P5.0 phase-memory reports were re-read; their raw archives are not accessible in this re-audit. Do not describe those earlier reports as newly independently verified.
- **P5a acceptance upheld.** User previously accepted the refractory update; the independently audited evidence satisfies the original exact-first, CUDA benefit, CPU control and full regression gates.
- **P5b: user-approved retention as a simplification; scientific/regression validation complete.** The original performance screen returned NO_CLEAR_BENEFIT. Both CPU controls returned INCONCLUSIVE_EXTEND_TARGETED; the original CPU timing variability gate is NOT passed. The user authorized retention despite absent demonstrated benefit and approved the fixed-budget extension and independent full suite. Recommend final closure as a simplification, explicitly acknowledging unresolved CPU performance uncertainty, not as a performance-qualified optimization. No further short repeat campaign recommended. Do not claim a CPU non-regression proof. Review this caveat before treating P5b as the final accepted predecessor for P5c. P5c was previously authorized subject to predecessor review; no new production change during this audit.

## Immutable source and evidence registry

| Item | SHA |
|---|---|
| R1 | e49821cb75b5a862a5d229a7efc80fb40e5a36eb |
| P5a accepted source | 3a5c0600925f71ec98d19383847b262dbe5e82f9 |
| P5b production source | 6c10b5ca429bbc4906f4d33bda6adfb219fe2e59 |
| P5b measured screening checkout | 9b14f7924caa476cfe967f296f9c0b2ad3ebb0c1 |
| P5b initial CPU checkout | 1503f8c73cef895c7bb99fe71f79f1a0dbdbb5b8 |
| P5b extended CPU/full W0 checkout | 7a15ecea48aa993322709339ba1b7b9f8c05a0f1 |

All six original ZIPs independently opened and CRC-checked. Recomputed SHA-256 values match earlier recorded values; duplicate P5a final confirmation upload is byte-identical and not counted as another experiment. Preserve the raw folders, original ZIPs, sidecars and all inconclusive attempts.

| Original ZIP | SHA-256 | Disposition |
|---|---|---|
| run_20261216_122213_BaiSrM.zip | 3b9a0d75d4a5e4e14ea0092f9e9b98f8a8f597372f6db6c3925b9f11f5a94b86 | PROMISING |
| run_20261216_123515_LUoTWh.zip | 05930e4d9ae6e264b67504f37a32e802d87ea65d65de20610fd66a87129a6fa1 | INCONCLUSIVE_EXTEND_TARGETED |
| run_20261216_124028_saJK2J.zip | f2c1f88aa9002d6efe2af0750ff679dfb73af17fd7be07d42b26130a3931dafb | CONFIRMATION_READY_FOR_REVIEW |
| run_20261216_132916_NfYop1.zip | 485bd2b6360ad299023bb9e34e46d5713b43ea566a66a28e91c7c36e90f4ae54 | NO_CLEAR_BENEFIT |
| run_20261216_133931_hZkHFB.zip | 71b7f8ed967a48b644a2a3d17dab0821787a2a067c5243e236f787841718b882 | INCONCLUSIVE_EXTEND_TARGETED |
| run_20261216_134421_Xsi4MQ.zip | a8296a2eefaebfe4b8d8c8229527f71bc7a6860462abbe52f67699f673fe8673 | INCONCLUSIVE_EXTEND_TARGETED |

Local directories are under `results/rsnn_performance/p5/p5a_refractory/` and `results/rsnn_performance/p5/p5b_probability/`, respectively. Continued presence and independent backup on the workstation have not been verified remotely. P3/P4/P5.0 original identities remain in [P3 closure](rsnn_performance_p3_closure.md), [P4 results](rsnn_performance_p4_results.md) and [P5.0 evidence](rsnn_performance_p5_memory_protocol.md).

## Independent checks

- Recomputed all six archive digests, CRCs, parsed report and raw JSON records; all reported exit statuses 0. Start/end Git commit and clean status records match; P5a complete source manifests match. P5b final benchmark, pytest and JUnit verification exit statuses are all 0.
- Confirmations link to exact screen comparison.json bytes. The last P5b prior-evidence manifest matches the actual earlier screen comparison.json, targeted.xml and initial CPU comparison.json. Data identities (excluding preparation time), stable environment (excluding dynamic GPU status), measurement helper digest and lock SHA match across sessions; input/label, ordered split membership and preprocessing hashes match the accepted P4 registry. All held-out rasterization/evaluation flags false. This checks recorded provenance, not raw dataset re-rasterization.
- Git compare: R1 to P5a is 52 commits ahead/0 behind; only production file changed is neuron_models.py (two refractory replacements); P5a to P5b is 5 ahead/0 behind, production changes only snn.py and train_snn.py. Direct source review confirms local variable/docstring renames, same-forward probability reuse, and no eligibility/optimizer/validation computation or public signature change. From P5b production pin to pre-audit branch head there are only documentation, new probe and new test changes. R1 unchanged. P5b workers report verification of 98 R1, 105 P5a and 105 candidate Git blobs per attempt; the P5a harness records 98 reference blobs. The P5b worker environment's production SHA field identifies neuron_models.py, not train_snn.py; pinned archive extraction and branch diff are additional source evidence, not independent per-worker training-file attestation. Record all changed production module digests in future controllers.
- Independently compared canonical JSON config, input/label digests, final science and captured histories across all W1 raw arms. 176 W1 raw arms, 528 native optimizer updates, 102 exact pair comparisons (46 P5a including 12 repeated confirmation cases; 56 P5b). P5a has 34 unique case/device comparisons. P5b uses the 14 standard P4 cases/device (28 case/device combinations, each compared with R1 and P5a); the three extra P5a refractory configurations/device are not repeated in P5b W1. Full regression includes the 76 P5a tests. No claim of exhaustive Cartesian coverage.
- W2: 132 raw arms (44 P5a, 88 P5b), all matched diagnostic captures exact within sessions; every warmup/measured final scientific record equals its diagnostic. All W2 final scientific records also match across sessions within the five identical device/config groups. No claim that intermediate histories of uninstrumented timing arms were captured. 660 native updates across W1 and W2 combined, including repeats.
- Reconstructed and independently rehashed 19,560 tensor snapshots with stored values and recorded dtype/shape (13,460 FP32, 4,788 FP64, 768 bool, 544 int64): zero discrepancies. Long W2 histories and RNG snapshots stored as digest only cannot be independently regenerated without rerunning training; compare their recorded digests. This is an integrity/replay check, not an independent mathematical proof of all expected values.
- Recomputed raw W2 durations, memory maxima, all paired ratios, medians, faster-pair counts, relative ranges and noise flags. Every checked summary matched. Recounted XML test cases and totals: P5a targeted 76/76, full 1712/1712; P5b targeted 5/5, full 1717/1717. Zero failures/errors/skips. Full suite run times 57.043 and 59.046 s, respectively. No new execution of the training or pytest suite during this independent archive audit.

## Timings (separate matched sessions)

Relative range = (max-min)/median per arm. Reduction = 1 - median(candidate/predecessor), not ratio of independent medians. P5b report keys named r1 denote P5a for W2 only; source and row baseline identify the actual predecessor. CPU block sums comprise five fresh single-batch updates per revision, not one continuous training trajectory. Positive reduction is faster.

| Candidate / workload | Pairs | Baseline median s | Candidate median s | Paired reduction | Faster pairs | Baseline/candidate ranges | Noise |
|---|---:|---:|---:|---:|---:|---:|---|
| P5a CUDA BPTT exponential | 3 | 14.9388 | 12.8677 | 14.6548% | 3/3 | 5.65% / 1.94% | no |
| P5a CUDA Frenkel | 3 | 6.7481 | 6.3225 | 5.5394% | 3/3 | 1.26% / 7.60% | no |
| P5a CPU BPTT initial | 3 | 14.6311 | 15.7290 | 2.4274% | 2/3 | 11.72% / 10.002% | yes |
| P5a CPU BPTT extension | 5 | 15.1830 | 14.9858 | 1.5280% | 4/5 | 9.86% / 4.88% | no |
| P5b CUDA Bellec | 3 | 6.2121 | 6.2601 | 0.6555% | 2/3 | 6.98% / 8.29% | no |
| P5b CUDA Frenkel | 3 | 6.0226 | 5.7599 | 4.4052% | 2/3 | 6.81% / 9.63% | no |
| P5b CPU Frenkel initial | 5 | 1.8026 | 1.9153 | 1.1160% | 3/5 | 27.55% / 12.66% | yes |
| P5b CPU Frenkel extension (block totals) | 5 | 10.4613 | 10.6562 | 0.3412% | 3/5 | 21.02% / 13.89% | yes |

P5b block reductions: +11.11%, -7.40%, +8.55%, -2.88%, +0.34%. Within-block ranges, baseline: 22.82%, 11.20%, 16.95%, 27.59%, 4.03%; candidate: 13.36%, 19.29%, 17.73%, 38.28%, 5.01%. No observations discarded or sessions pooled. Both CPU medians of paired ratios are favorable but variable, and individual blocks regress. The results neither demonstrate a CPU speedup nor rule out a material CPU regression under stable conditions. Original variability gate remains inconclusive, not retrospectively relaxed. No causal claim about contention/clock/thermal behavior. Do not repeatedly extend until a favorable result appears; revisit only with a specific performance need and controlled conditions.

## Memory and semantics

P5a contemporaneous allocated/reserved peaks unchanged: CUDA BPTT exponential 315874304/369098752 bytes (301.241/352 MiB), Frenkel 224017920/297795584 (213.640/284 MiB). P5b both modes and revisions 215498240/289406976 bytes (205.515/276 MiB). Cross-session peak differences already occur on R1 (P4 vs P5.0), so do not attribute them to optimization. P5b removes duplicate softmax and potential 11366400 bytes (10.84 MiB) of probability history, but no measured whole-batch peak saving. The forward returns probabilities for e-prop, emitted spikes for BPTT; forward and training check_activity calls remain, including finite/dtype/shape checks. Removed softmax is a duplicate computation, not a bypass of an independent integrity validator. Evaluation/capture recomputations remain separate opportunities. P5b's targeted tests check probabilities and an AST reuse guard, not a new independent full gradient oracle; inherited P3 tests and native exact replay are the scientific guard.

## Scope, next gate and preservation

P3 all 33 decisions accepted in historical records, P4 frozen and P5.0 accepted within their documented scope. P5a upholds acceptance; P5b retention approved, scientific evidence complete, final timing caveat review recommended before next production edit. P5c uses P5b as immediate baseline only after that disposition; R1 always retained as independent scientific reference. Future comparison controllers should attest all modified source files and store explicit baseline role names, source/end environment, raw captures and repeat-block definitions. Keep exact-first tests, do not change precision, objective, optimizer, RNG, telemetry, artifact schemas or held-out use. P5c–e separately scoped, no streaming implementation or merge. Deferred semantic naming audit remains on roadmap.

Limitations: archive records are from the operator's machine; raw dataset, earlier P3/P4/P5.0 ZIPs, actual workstation backup, runtime execution and CI run results were not independently verified in this turn. GitHub lists no discoverable PR for research/rsnn-performance (PR #13 belongs to another branch); do not update an unrelated PR or create a new one without instruction. No production or measurement-harness edits during this audit.


## Subsequent P5b confirmation — 2026-12-16 15:32

Archive `results/rsnn_performance/p5/p5b_probability/run_20261216_153244_nWgamc.zip`; SHA256 `feb5151a05166558b44ec8c87ac3350ccbf7adb08d4610526d15b206195d4e5a`, ZIP integrity verified. Clean start/end checkout 5e6deb415dd2aa9fad4a4f63eae52cfa5232aaf8; independently exported P5b production pin 6c10b5c, P5a 3a5c060, R1 e49821c. Exit 0, COMPLETE / CONFIRMATION_READY_FOR_REVIEW. JUnit 1717/1717, no failures/errors/skips, 52.167 s. Independently compared the two raw diagnostic scientific and capture records exactly; 16 non-diagnostic records per role (one warmup, fifteen measured) match their own diagnostic final science and input hashes. CPU Frenkel, 3 paired blocks of 5 fresh single-update runs each. P5a/P5b block totals: 10.549974802/9.663480545, 10.183092562/9.210883369, 9.673959650/9.537924992 seconds; all 3 faster, paired median reduction 8.402809%, ranges 8.602644%/4.745237%, no material regression under the approved screen. Prior noisy CPU sessions remain inconclusive and must not be discarded or pooled with this session. Latest gate passed, not proof of universal speedup or a retrospective change to earlier dispositions; repeated confirmation was requested in this conversation. P5b retained as previously approved simplification; scientific/CPU/full regression gates now complete, P5c may proceed within prior authorization. No additional P5b repetitions recommended. Historical P5a rerun on later P5b checkout stopped at source guard after 76 targeted tests (run_20261216_152858_SxSPpw.zip, SHA256 63f593d37332a163052d4ded19a87baf3ea134dc45ad1a4478b76afbf4066027); not a scientific failure, no re-opening of accepted P5a. All evidence remains immutable; ongoing local backup not independently verified.
