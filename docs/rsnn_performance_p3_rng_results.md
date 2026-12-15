# P3 D05–D07: scientific copying and RNG independence validation

2026-12-15. Validation passed; recommend explicit user acceptance within documented scope. Thirteen previous decisions accepted. Uploaded rsnn_p3_rng.zip directly read, SHA256 51c34cf0383fe8a8cd8770b22ce14416a9ea87ca2af9aa8b1c61e915cbec2882, ZIP integrity OK.
Member SHA256:
- rsnn_p3_rng_tests.txt 453e802d83d6b4e75b0661b194dccf18e0002a9ca0407c3b06fbd4d14753f364
- rsnn_p3_rng_full_suite.txt 74e3c7e72e4ae15a98c7aa955bbc34ea09b2e05d142bda5b6083069aef25894b
- rsnn_p3_rng_cpu.json 055886602a1397167ab58d8bdd919788765dd9326e8cb51434d1261a137c870f
- rsnn_p3_rng_cuda.json b76a7cd0f6e57419930adceb0dd9bb273b1db03e83a7dffd49c5a54ae4c8ecc0

All reports HEAD 874d1e4a9e2e012ec907e2f30531da87c752a3e8, predecessor f1cbb870b9f8327b1c81c9e3682ef6cb91338bf0; GitHub compare 26 ahead/0 behind, changed paths within documented scope (9 production files, new test and research harness, six documentation files). Both JSON COMPLETE, errors empty. Harness SHA256 fc66cb7198a74cd6349e78f2b8e219a5b33a82bd9cbbb0720292b96b3340be52. Identical recorded blob maps in both JSON, matching known implementation commits; test log also matches RNG utility 95ead1e72f949b1a43f0b0d822d2034ecdb7e7af, neuron 635df65deafd6dbbf78d7b309c045e358c5ba652, train c3416a8526fde58ed671d4d00752a466a54125fc, validate 97884d91633f4a078b56349949dedfa162e829eb, snn a7567fdcad4814ad5d0ca260e0beb68fb6d6dc90, test a782638a86ca397689324ed76464c1fa6a4035fc. No short-status entries. Python3.11.15, Torch2.13.0+cu130, numpy2.4.6; TF32 false, highest matmul precision.

## Independent regression
68/68 dedicated tests in 23.70s, full suite 533/533 in 25.87s; no skips/failures. Includes 24 scientific copy cases CPU/CUDA FP32/64, 2 generator state/initialization/manifest cases, 8 evaluation noise/tie cases, 32 actual builder/training cadence pairs (all four modes, both metrics, 0/20% noise, FP32 CPU/CUDA), 2 CLI/invalid state cases. All existing 465 tests retained. Actual training tests cover three epochs, two batches each, 384 optimizer steps total across 64 arms; stress extra copies, evaluation, traces, global random perturbation and telemetry/cadence changes. Exact per-pair hashes and state equality under tested conditions. No tolerance changes. Explicit disabled noise draws none and preserves configured std; configured eval replay and explicit alternative seed, independent tie stream, state restore and malformed state rejection verified. Not an independent e-prop gradient oracle.

## Copy benchmark
B128/H12/T64, frozen recurrent matrix, original absolute std [.2,.2], flags [true,false,true]. 21 copies per device/revision (1 warmup +20 measured), 84 copies total. All 42 predecessor copies advance RNG (CPU on CPU, CUDA on CUDA), lose configured noise and all trainability. All 42 corrected copies preserve both, with no global RNG change, independent equal master tensors (enforced probe assertions), no gradient history and reset state (regression). Same-seed original/copy forward replay differs for predecessor both devices, exact for corrected both devices.
| Device | Predecessor median ms | Corrected median ms | Ratio |
|---|---:|---:|---:|
| CPU |0.152191|0.024305|6.26x|
| CUDA |0.896864|0.281410|3.19x|
Sequential groups, small copy benchmark only, no full-training speedup claim.

## Actual training cadence comparison
Synthetic seven samples B4/T32/H12/I24/C6, positive20% noise, soft reset, three epochs, six updates/arm, strict metrics. 16 predecessor pairs and 16 corrected pairs across devices, modes and metrics, worker0; 384 optimizer updates. Recomputed all equality flags directly from stored scientific fields. Every predecessor pair differs in loss, accuracy, batch/trace hashes, gradient/update records, noise draws and final weights; selected weights differ 15/16 (CPU linear BPTT expected control exception). Across 96 matched update positions, predecessor input batch hash differs at 63 (31 CPU,32 CUDA), threshold draw sequences differ at 64 (32/device), all pairs' final masters differ. Both predecessor arms advance global RNG. Selected copies lose std and flags. Not causal isolation of each individual stress operation; joint cadence test.

All 16 corrected pairs exact in every stored scientific field, including private training generator state, noise, batch order, gradients, masters, selected model and losses/accuracy; both arms preserve global torch RNG, selected std [.2,.2], all trainable flags preserved. Four further native four-worker corrected pairs (exponential BPTT and Frenkel expected, both devices; 48 updates) exact across all stored fields and global state. Total actual diagnostic three-epoch updates 432. Additional independent test stress includes deliberate unrelated global draws and different initial global seeds. No real held-out evaluation or claim about arbitrary custom stochastic datasets/hooks, cross-device bitwise equality or long-run convergence.

## Full-duration matched-draw comparison
All audited source and P2e coordinate assertions passed again. 1080 train/validation records, 11134 recovered bins, 1773408 changed coordinates, no extra floor changes at1ms, exact accepted membership/tensor/label hashes on both devices. All full-batch arms first128 canonical train records, input SHA c694385e41d76137363fc38493c77f82a25377c6cdd0220d8a9fd80a4e26c642, labels356a6f95de16c1c908c6c2f9f4be5c5e41976243c20d685b37c8dd8404869f27. FP32 T3700, H12, 8bit, hard reset/10% noise. One warmup plus three measured adjacent pairs/device/mode:32 pairs/64 updates. Directly verified identical initial masters/global RNG before, all scientific snapshot fields exactly equal, corrected global state unchanged and private final CPU noise state equals predecessor final CPU RNG state for all32 pairs. Finiteness enforced by successful probe. Combined benchmark 496 optimizer updates (432+64), excluding tests.

Median synchronized seconds (three measured pairs, warmup excluded):
| Mode/device | Forward before | Forward after | Total before | Total after | Total change |
|---|---:|---:|---:|---:|---:|
| linear CPU |.960631|.937630|14.236942|14.275018|+.27%|
| exponential CPU |.858932|1.022862|15.636310|14.312266|-8.47%|
| Bellec CPU |.519105|.516883|1.659901|1.694331|+2.07%|
| Frenkel CPU |.540904|.503413|1.485667|1.446984|-2.60%|
| linear CUDA |6.901256|7.126610|13.898687|14.118044|+1.58%|
| exponential CUDA |6.295805|6.216317|13.005017|12.885153|-.92%|
| Bellec CUDA |3.112932|2.899124|7.328046|6.874884|-6.18%|
| Frenkel CUDA |2.947896|3.065052|6.618236|6.602710|-.23%|

Total median decreases in 5/8 arms; raw measured pair wins CPU linear1/3, exponential2/3, Bellec0/3, Frenkel3/3; CUDA linear2/3, exponential3/3, Bellec3/3, Frenkel1/3. GPU peak allocated bytes exactly unchanged in every pair: linear423505920, exponential321235968, Bellec1957009408, Frenkel1161121792. Modest variable runtime differences, no robust general speedup claim. Full-batch private generator deliberately starts at predecessor global state, not normal role-derived schedule; isolated update equivalence does not imply historical seeded multi-epoch identity.

## Disposition
Recommend accept D05–D07 within validated scope. Versioned fixed common-random-number evaluation replay and independently derived unconfigured split seeds are documented implementation choices, explicit split/controlled seeds preserved. Old trajectories deliberately change; do not compare old seed numbers as identical streams. Same-purpose/batch replay is not same-realization capture; D31 still mandatory. Low-level callers outside scope retain caller-managed global initialization/noise. RNG manifests provide final generator states, not full training recovery or selected-epoch continuation; D08/D28 checkpoint gate, D29 deferred exact continuation remain. Manual e-prop clamp, realized threshold, frozen gradient and delayed-output corrections D12–D17/D23 still required; no efficacy/convergence claim. No new production edit during review, no R1, HPO and early stopping remain deferred. Next D12–D17/D23 only after user acceptance.

## User acceptance (2026-12-15)

User explicitly accepted D05–D07 with documented caveats and authorized D12–D17/D23. Sixteen decisions accepted; all earlier caveats remain. No R1 promotion.
