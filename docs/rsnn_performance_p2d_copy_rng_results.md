# P2d checkpoint-copy RNG isolation (2026-12-11)

## Provenance
L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; measured HEAD 77b22f9c836c5c3693c30583f9666a5e0b270fcb; harness SHA256 03f16a10bc8809fc88d0ff711c5adbd8e927668dd2c09d8d639e4f7d5a8a0ee5.
Archive rsnn_p2d_copy_rng.zip SHA256 b59623446d4fc31c1f879020aca9a8a40778034107f0b044b0807aa6e261c2a0. Verified member hashes:
- rsnn_p2d_copy_rng_cpu.json: 8f318277e1cfc8abee8c8528f77791d3c19f5327032329c15805cf2815236ea9
- rsnn_p2d_copy_rng_cuda.json: 03e8bcbc64f57cbd707eef18cd0f4d49b576639daf0d4094af01b3d06c4d5791

The three reuploaded archives (W1, paper, train) match previously recorded archive and member SHA256 checksums exactly. Do not count as additional independent experiments. All reports COMPLETE, no errors. New experiment uses same seven-sample fixture as actual train report (input 0df3c68bb5ef69eb1fb4020a63dbb183f2cd7cf97d6b11b77f77a5aa25b580e9, matching labels/initial weights), seed42, two threads, FP64 quant8, B4/T64/H12, two epochs. Both modes all trainable, no_grad. Four cases/device, 32 updates total. Legacy vs temporary torch.random.fork_rng around unchanged copy_layers. Synthetic validation, no test access.

## Results
All 16 copy operations preserve source weight hashes. All eight isolated copies restore exact observed CPU and active CUDA RNG hashes after copy. During copy, CPU arm changes CPU RNG only; CUDA arm changes active CUDA RNG only. Legacy copies leave changed RNG state. Both modes execute two copies, one each epoch.

First two batches match across devices and arms. Batch input hash prefixes:
- CPU legacy: 6a2d1c6f03, c44c6c52c6, 4ca3ba404d, 5fd80d4473.
- CPU isolated, CUDA legacy and CUDA isolated: 6a2d1c6f03, c44c6c52c6, 66705417a8, 991cddffe3.

CPU legacy vs isolated: first two updates exact in gradient/master/optimizer hashes, last two differ with batch order. CUDA legacy vs isolated: all four updates exact in those hashes; CUDA RNG differs due to copy, but CPU RNG and batch order unchanged. Isolated CPU/CUDA input and target hashes, CPU RNG after every update, and hidden spike hashes match for all four updates in both modes. Within-device isolated copy is diagnostic, not final D05 implementation; still allocates/initializes weights inside fork and loses noise config as L0.

| Mode | Max abs gradient differences input/recurrent/output (all four matched isolated updates) | Max abs master differences (all four) |
|---|---|---|
| Bellec | 2.84217e-13 / 1.42109e-13 / 2.84217e-14 | 2.77556e-16 |
| Frenkel | 3.41061e-13 / 2.27374e-13 / 2.84217e-14 | 6.66134e-16 |

Epoch losses CPU/CUDA isolated agree within 3.56e-15, accuracy histories exact. Bellec isolated epoch2 loss CPU 14.267970338635315, CUDA 14.267970338635312; Frenkel 18.85299026554095 vs 18.852990265540953. Validation accuracy Bellec both epochs 2/7, Frenkel 2/7 then 3/7. No accuracy superiority inference from synthetic data.

Intervention establishes copy RNG consumption causes observed epoch-two CPU/CUDA shuffle divergence in this fixture (A06/A23). Restoring matched inputs reduces discrepancies to rounding scale; not evidence of universal bitwise CPU/CUDA training equivalence. Distinct from A27. Supports already approved D05/D07. No production edit, performance claim or policy promotion.

## P2d review gate
Planned measurement objectives complete at initial synthetic scope. Publication-equation and allocation checks completed; paper-forward conventions and chip HDL fidelity not fully verified, see paper crosswalk. D12–D16 proposed in train results remain pending. D17 normalization unresolved; a bounded candidate preserving the nominal surrogate width and amplitude while centering it on the realized Gaussian threshold would cover near-zero and negative draws without altering the noise distribution. This differs from sampled-relative width/amplitude and requires user approval plus independent boundary and trajectory tests before P3. No arbitrary floor introduced. Preserve approved D04/D11 dynamics and explicitly label extensions. P2d closure and P2e authorization require user approval. Larger e-prop profiles deferred to appropriate stage after review; no R1.