# P3 D12–D17/D23: mathematical e-prop validation results

2026-12-15. Validation passed; recommend explicit user acceptance within documented scope. Sixteen previous decisions accepted. Uploaded rsnn_p3_eprop.zip directly inspected, ZIP integrity OK, SHA256 9489e876196ae3e44ba701a02dfb2cf0d94c46d70031f62402b0a5371fc1bdc1.
Member SHA256:
- rsnn_p3_eprop_tests.txt d3b8b9411c68de2ea9e90358f9ac0016c97873d37fc743c00059836feafe8e4e
- rsnn_p3_eprop_full_suite.txt b1b5382f7552429ae80d0824879964e54de54f81a33531a8ff4efeb393c59375
- rsnn_p3_eprop_cpu.json 64d581ad6b74f5d0c5b3288abfc9d6e0e84f578d871a99b6da7a969a21e73d4a
- rsnn_p3_eprop_cuda.json 581c38b1b30433855e47a84e02db48c5d0fbd6242c2d516005fd4db2fe82be9c

All reports HEAD c2b919540a4f41dcf4dbfadd4459457ee7bbf8f8; immediate predecessor 874d1e4a9e2e012ec907e2f30531da87c752a3e8. GitHub compare 29 ahead, 0 behind, changed paths within scoped production/test/harness/documentation files. Both JSON COMPLETE, errors empty. Harness SHA256 db33e51d800e1dc00356e65aa482838413612ab7e57777d4128f615a4f6089c9. Blob maps match each other and intended implementation; dedicated log matches neuron fc65731e3eae2190b50ca9d577744a7a7552f6f0, train c42cd10560d88b6546d927f921f09591732486af, metrics 287391174c675a5d280010dad11bae333a4c1168, data 67348abc385db7801b96c4b151d03fc97684b718, validate 24c28e365003d9779cccce9ab00740fd0cf9aba7, test c27c433d448017981313c39a447d2c9739c82c5a. No short-status entries. Python3.11.15, Torch2.13.0+cu130, NumPy2.4.6, WSL6.18.40.1, RTX A500 Laptop GPU driver596.86, TF32 false, highest matmul precision. GPU before/after snapshots only.

## Independent tests
Dedicated 336/336 passed in 15.82s (320 new +16 existing algorithm tests); full suite 853/853 in 32.32s, no skips/failures. Counted actual individual PASS records: 256 independent actual-forward and local causal-sum gradient tests, 32 frozen-target/accumulation, 12 actual manual training/optimizer, 6 invalid-window, 5 loader/CLI, 4 classifier and full trace, 2 clamp direct/equality, 2 early eligibility, 1 BPTT late temporal gradient. All previous 533 retained. No tolerance changes. Covers D12 entire local recurrence clamp, D13 no graph during production manual training, D14 no frozen gradients/updates, D15 conservative factorization and distinct Bellec/Frenkel, D16 summed batch/time and layer multipliers, D17 actual realized threshold with nominal support/amplitude and nonpositive draws, D23 late supervised contributions but full histories and same classification window. Oracle is local e-prop, not full recurrent BPTT or chip-equivalence proof.

## Paired predecessor/current updates
36 synthetic pairs/device plus 16 actual-data pairs/device including warmups: 104 pairs, 208 optimizer updates, 96 e-prop and 8 BPTT pairs. Rechecked actual stored hash equality against reported comparison flags, finiteness of loss/master/gradient/effective/optimizer records, global RNG unchanged and matched private noise states, identical initial masters, loss, forward output, all three trace hashes and refractory hash for every pair. No-clamp/no-noise controls (16 synthetic and 16 full-duration pairs) and 8 BPTT controls exact active gradients/master/quantized/optimizer state. All 24 single-frozen-matrix synthetic pairs retain frozen master and exclude it from optimizer in both revisions; predecessor still populates frozen gradient, corrected None, all active gradients/master/Q/optimizer exact. All 40 discriminating e-prop pairs (24 synthetic +16 full-duration) change both input/recurrent gradients and updated masters; active readout gradients/master/Q/optimizer exact throughout. All 96 predecessor e-prop arms have graph-attached gradients, 88 have requires_grad output (8 frozen readout cases do not); all 96 corrected e-prop arms have no graph-attached gradients, loss, output or histories. No full multi-epoch memory-growth claim from fresh-update pairs.

Synthetic W1 B4/T64/H12/I24/C6, quant8, FP32/64, matched RNG, multipliers .7/1.3/1.1. Max relative L2 over both modes/dtypes/devices:
| Case | Input | Recurrent | Output |
|---|---:|---:|---:|
| Unclamped, zero-noise controls |0|0|0|
| Clamp only |.492347968|.466447837|0|
| Positive noise only |.067670710|.067810660|0|
| Late clamp/noise |.445146325|.436541819|0|

Clamp-only 419 blocked pre-clamp positions per arm; late clamp/noise 393. Both input and recurrent gradients changed in all eight pairs of each discriminating case. All eight BPTT late controls exact (linear/exponential, both dtypes/devices). Frozen target cases confirm no learning change in active weights. D23 separately validated by independent early history and classification/loader tests; old and new batch benchmark intentionally use the same explicit window, not a comparison of differing windows.

## Real corrected-data evidence
Same audited source hash cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02. Both devices match previous accepted ordered membership, labels and corrected/legacy tensor identities, all non-timing data fields identical. 1080 train/validation records, 11134 recovered occupied bins, 1773408 changed coordinates, no extra floor changes at1ms. First128 canonical training records input SHA c694385e41d76137363fc38493c77f82a25377c6cdd0220d8a9fd80a4e26c642, labels356a6f95de16c1c908c6c2f9f4be5c5e41976243c20d685b37c8dd8404869f27. FP32 T3700/H12/I24/C6, 8bit. Both modes use soft reset/no clamp/no noise/full window control; extended hard reset/clamp-1/10% noise/final256 supervised steps. One warmup plus three measured adjacent pairs/device/setting, 32 pairs total. Within each device/setting/revision all repeated scientific hashes, gradient/master/Q/optimizer snapshots, recorded threshold and clamp identities exact. All extended cases have 121360 blocked positions out of 5683200 (2.1354%). Extended gradient relative L2 CPU Bellec input .048226525 recurrent .053414172; CUDA .048226492/.053414063; Frenkel CPU .063462609/.056778847, CUDA .063462597/.056779012. Readout unchanged. Max abs hidden master update difference approximately .1588832 in all extended cases, consistent with differing gradient signs on first Adamax update; no convergence or accuracy improvement claim. No real held-out rasterization/evaluation in probe.

## Performance
Median synchronized seconds, three measured pairs excluding warmup:
| Mode/config/device | Forward before | Forward after | Gradient before | Gradient after | Total before | Total after | Total change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bellec soft CPU |.422609|.384289|1.097147|.818403|1.496090|1.191682|-20.35%|
| Bellec extended CPU |.535560|.463468|.709067|.684971|1.244906|1.206563|-3.08%|
| Frenkel soft CPU |.414935|.377691|.552788|.412065|.968063|.790058|-18.39%|
| Frenkel extended CPU |.570690|.461935|.604138|.497097|1.168051|.950455|-18.63%|
| Bellec soft CUDA |2.692610|2.817212|3.948361|2.944847|6.641832|5.734890|-13.66%|
| Bellec extended CUDA |3.187099|3.054183|2.309445|1.658531|5.497585|4.713299|-14.27%|
| Frenkel soft CUDA |2.993167|2.697982|3.181800|2.410444|6.175586|5.109176|-17.27%|
| Frenkel extended CUDA |3.429081|3.067791|2.000379|1.332172|5.429982|4.248514|-21.76%|

Median total decreases all 8 settings; 23/24 individual measured pairs faster (CPU Bellec extended 1/3 slower). Not a statistically robust universal speedup; three measured pairs, one laptop, no continuous contention measurements. Timing medians computed independently for phases, need not sum to total median. Soft control is scientifically exact; extended changes scientifically required gradients. Compare only within configuration, not full vs late window. No optimization-stage approval.

GPU memory MiB, constant within all four repeats for each revision/configuration:
| Setting | Live allocated before | Live allocated corrected | Peak allocated before | Peak allocated corrected | Peak reduction | Peak reserved before/after |
|---|---:|---:|---:|---:|---:|---:|
| Bellec soft |1107.291|142.555|1107.561|175.396|84.16%|1144/244|
| Bellec extended |1089.156|147.975|1089.432|180.816|83.40%|1134/260|
| Frenkel soft |348.502|142.555|348.511|175.396|49.67%|384/244|
| Frenkel extended |269.828|147.975|269.875|180.816|33.00%|342/260|

Live means after optimizer with histories/gradients retained, before snapshot; peak since reset before timed update. No measurement of maximal supported batch, whole-training peak or actual hardware SRAM. Strong reduction consistent with no autograd retention, not individual ablation of D12–D17. Earlier P3 noise/RNG full-duration arms had different resets/window and are not interchangeable memory baselines.

## Disposition
Recommend accept D12–D17/D23 within documented scope. D15 factorization conservative soft/no configured clamp; extended mode not hardware-identical ReckOn, Bellec filtered traces retained. Linear/synaptic e-prop remains unsupported. Low-level forward context caller-managed; actual production manual train() no_grad. Monitoring loss remains separate from summed manual gradients, no optimizer or normalization change. Delayed supervision default full; explicit None/0 normalized, K valid 1..N; separate programmatic BPTT late loss remains full temporal gradient. D08/D28 checkpoint gate, D29 deferred continuation, D25/D27 precision/integrity, D26/D30/D31 connectivity/reporting/trace consumers and prior caveats remain. No production code change during review. No R1, HPO and early stopping deferred. Next D25/D27 only after explicit user acceptance.

## User acceptance (2026-12-15)

User explicitly accepted D12–D17 and D23 with documented caveats and authorized D25/D27. Twenty-three decisions accepted; all earlier caveats remain. No R1 promotion.
