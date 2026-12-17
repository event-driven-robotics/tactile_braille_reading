# P2d actual training integration — graph parity, frozen gradients and epoch-order RNG

2026-12-11. L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; run HEAD c2f2c9023b81c93b786587cc02e76749d5c24604; harness SHA256 af88b71b15d5a0c18be2626f3a93abb749a299454245102c44aa042cd467046b. Archive rsnn_p2d_train.zip SHA256 6e22b06bb87266a99037c493b3ae1ca49ced86e001245c982f3637bff5568f93. Verified member hashes:
- rsnn_p2d_train_cpu.json faa2f7e00049a4ba02e723d48a989321742f44ad3bd554a5e03a4d81852c0de0
- rsnn_p2d_train_cuda.json aed5a0b39eecc702082e2ed55608005e15d638c395acae5574e6b3eb569a2ca9

Both COMPLETE, zero errors. Python 3.11.15, torch 2.13.0+cu130, RTX A500 Laptop GPU, seed42, two CPU threads, FP64 quant8, exponential retention, hard reset, clamp -1, refractory 3, 0% noise. Input hash 0df3c68bb5ef69eb1fb4020a63dbb183f2cd7cf97d6b11b77f77a5aa25b580e9, label/initial weights match across devices. Seven synthetic samples, two epochs, actual batch sizes 4,3,4,3 in all cases. T64/H12/I24/C6. Actual train() with validation-only selection and forbidden-test sentinel. 16 cases/device (both modes x none or each of three matrices frozen x graph/no_grad), 128 total optimizer updates, 64 matched update pairs. No real data/test evaluation or production changes.

## A25 graph parity
All 16 matched training pairs and all 64 matched updates agree exactly in recorded hashes/values: input order and targets, output/hidden/readout activity, manual gradients, master weights, Adamax state, loss/accuracy histories, selected weights and observed RNG. All gradients finite. No_grad context encloses entire train call. All three gradients require grad in graph arms unless output matrix is frozen (its own gradient then does not require grad); none require grad in no_grad arms. All graph-disabled traces are numerically identical to graph-enabled counterparts within device. This confirms W1 graph-removal neutrality in actual multi-batch/epoch training for tested cases, not all parameter combinations. No accepted speedup: one instrumented run per arm, different warmup and DataLoader/validation overhead. First CPU Bellec graph arm 2.26s vs .324s no_grad is especially confounded by cold start.

## A10 frozen gradients
All 24 frozen cases: frozen matrix excluded from optimizer, exact master hash unchanged at every step and final, yet receives nonzero accumulated gradients. No_grad prevents graph attachment but does not stop accumulation. CPU graph and no_grad frozen gradient L2 norms, first -> fourth update:
| Mode | Input frozen | Recurrent frozen | Output frozen |
|---|---:|---:|---:|
| Bellec | 928.123 -> 1891.204 | 392.920 -> 512.002 | 280.159 -> 688.983 |
| Frenkel | 1925.440 -> 4252.938 | 825.488 -> 1649.081 | 280.159 -> 1206.815 |
Norm need not monotonically grow because contributions can cancel. Output-frozen gradient has no graph even when global autograd enabled (hard emitted hidden spikes and frozen readout), unlike hidden frozen matrices. Selected copies in all cases have requires_grad=False for all three matrices, regardless of original trainability. This is compatible with detached inference snapshots but not sufficient to encode resume/freeze policy: track in P2f under D05/D08, no claim of incorrect inference behavior.

## CUDA live allocation
MiB, recorded after optimizer step, after train returns, and explicit cleanup outside train. Same process across arms; after-cleanup baseline 8.140 MiB across all, first CUDA case starts before allocator/library warmup. Peak below is cumulative through fourth optimizer step, excludes subsequent validation/selection. No_grad after-train live allocation 8.145 MiB in every arm.
| Mode | Frozen | Graph live step1 -> step4 | Graph after train | Graph/no_grad peak through step4 |
|---|---|---:|---:|---:|
| Bellec | none | 10.225 -> 9.823 | 9.773 | 10.277 / 8.544 |
| Bellec | input | 10.220 -> 13.710 | 13.630 | 13.727 / 8.539 |
| Bellec | recurrent | 10.189 -> 12.147 | 12.101 | 12.165 / 8.541 |
| Bellec | output | 9.316 -> 9.102 | 9.027 | 9.387 / 8.542 |
| Frenkel | none | 9.412 -> 9.198 | 9.148 | 9.483 / 8.544 |
| Frenkel | input | 9.407 -> 11.616 | 11.536 | 11.623 / 8.539 |
| Frenkel | recurrent | 9.376 -> 10.835 | 10.788 | 10.842 / 8.541 |
| Frenkel | output | 9.316 -> 9.102 | 9.027 | 9.387 / 8.542 |
Partial batch sizes alternate; compare like-size steps. Input/recurrent frozen graphs retain history across batches; output frozen does not show comparable progressive growth in this case. All explicit post-train gradient clears return live allocation to 8.140 MiB. No_grad removes observed graph-linked growth. Avoid larger graph-enabled frozen arms until correction. No claim that all-trainable L0 has unbounded training leak.

## A23/A06 epoch-two cross-device mismatch, not A27 recurrence amplification
Across all 16 corresponding CPU/CUDA cases, first two training batch input/target hashes match; hidden spike hashes match; membrane/probability hashes differ. First-epoch max gradient absolute differences <=4.55e-13, master differences <=6.67e-16; CPU RNG states match after both steps. Both epoch-two batches have different input and target hashes in every case; CPU RNG after steps 3/4 differs. E.g. Bellec all-trainable epoch losses CPU [16.0088035371,15.3241337997], CUDA [16.0088035371,14.2679703386]; Frenkel all-trainable CPU [16.1678563505,18.2547261553], CUDA [16.1678563505,18.8529902655]. These later cross-device differences are NOT matched-input numerical comparisons. Do not label large gradients as a new floating-point instability. Within device, graph/no_grad remain exact.

Source: train constructs shuffled DataLoader without separate generator, validates using expected-accuracy RNG isolation, then calls copy_layers() on new/equal best (including first epoch). Copy constructors initialize weights on model device; P2b A06 established device-specific RNG consumption. Strong candidate cause of epoch-two shuffle divergence, not yet isolated at integration level. Follow-up: same train fixture, both modes/all-trainable/no_grad, legacy copy vs temporary fork_rng around unchanged copy function, record before/inside/after CPU/CUDA RNG and copied weight hashes, compare batch hashes, targets and gradient/master values across devices and arms. This is a diagnostic intervention, not D05 production correction; does not fix copied noise or trainability metadata. If matching batches restored, inspect remaining numerical differences without asserting universal bitwise CPU/CUDA reproducibility.

## Proposed policy review
D12: apply pre-clamp derivative to entire local eligibility update in both modes (D11); keep hard/soft stopped reset and refractory gate, verify before/after. D13: disable autograd for e-prop forward/manual gradient/update path, retain numerical evidence and BPTT graph. D14: do not accumulate gradients for frozen matrices; still use fixed weights in forward and learning signal. D15: explicitly identify neuron-factorized Frenkel baseline (stopped soft reset, no differential clamp gates) versus extended reset/clamp-aware implementation; keep Bellec filtered eligibility, Frenkel unfiltered, preserve agreed dynamics, no claim chip exact. D16: retain existing sum over batch/time and layer multipliers for initial corrected reference, separate explicit normalization experiment if desired; monitoring loss is not manual gradient objective. D17 unresolved: realized-threshold surrogate, positive normalization and handling near-zero/nonpositive Gaussian draws. Preserve Gaussian sampling D01, no silent clipping; review bounded normalization (e.g. nominal width/amplitude centered at realized threshold vs sampled-relative with explicit positive width floor) as scientific choice. Near-zero positive theta also matters because Bellec amplitude .3/theta is unbounded. No arbitrary floor selected. Paper-forward/HDL fidelity scope remains for user review. All proposals pending, no P2d closure, P2e/P3 authorization or R1 approval.
