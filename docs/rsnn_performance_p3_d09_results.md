# P3 D09 saturating linear decay — validation and review

2026-12-15. Isolated production correction a1b4ea27aee90bce6ad5301226692c1950d32f05; measured HEAD 2e2a8919f2eb69eaacf6068a1d2dab46c3cf1f92. L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7. User-uploaded archive rsnn_p3_d09.zip directly read, SHA256 6d4974104b24ff972d4f4513e237a4f04630acc213dfcc8c51e9b233168580bf, ZIP integrity OK.
Member SHA256 (prefix rsnn_p3_d09_):
- tests.txt ff1543a6fbdb1aa084864f041d4a96173f6cbcb479e249cf60375e8fbd3745b3
- full_suite.txt 8f1bf509e16f5438e5fcf73b905e587b03deeedc5ed7d9ba167746d5b8580523
- precision_cpu.json 6bc5ba5f73403f5ceb4c92cd3be7bddc332df4d35b5a1a7863b4a0a5fede20bc
- precision_cuda.json 0db769d3a5d2001d71d98abce1dfb7b75e5aff77857ec356b29346ffc95bd0f0
- phase_bptt_linear_cpu.json 2aea2ec0cdaf9ed812722b8535c95b4cc52be8955c405de285792f8ef3d6ae3d
- phase_bptt_linear_cuda.json 35d405165a414ece5a43b7a188a06efaf48d827179257c1a614285e2d1bd6323
- phase_bptt_exponential_cpu.json ae113b6a06b9c4ddbd6a54fde444038762d423de6c371728b26ab4d5acdd3fea
- phase_bptt_exponential_cuda.json 81264cc7656cd0acec7c75d00ba6ef72bff2700a9d5939f1a6ca14b6e4818fbb
Precision harness SHA256 e8129437ca7c5e55b90e20fd157fd946c49535ad69e8966f82e00ca3f3078158; phase harness 3bc7b0a9548b2f9f75c41725130eb2657b4a8738af8f752bb79f680da0f594df. All six JSON COMPLETE, errors empty. Compared directly with prior uploaded archives rsnn_p2f_learning_precision.zip (2c9f90891dc727b546755c7de0f337d20c5a3ecbe87a6349ac06db2a966f2c99) and rsnn_p2g_final.zip (dfa726d3eaa7e15cb377202e9f3d61254db863d0d255d38d4ace05d5acefc5c6), not only report tables.

## Scientific regression
Dedicated suite 20 passed in 10.16s (both CPU/CUDA, FP32/64; direct boundary values and derivatives, all 128 independent state/tangent subcases including exponential controls, recurrent/feedforward, synaptic/clamp/reset/refractory and repeated forward; negative/nonfinite decrement rejected in both constructors). Full suite 228 passed in 9.43s, no skips/failures reported. No tolerance changes. This validates D09 mathematical rule sign(v)*max(abs(v)-delta,0), derivative zero at/inside boundary and one strictly outside, under tested conditions. All 24 W1 precision updates finite. All 24 phase updates finite, four arms x six updates; warmup/3 full repeats and matched prefix pairs exact on all recorded scientific fields within arm. Exponential control all 12 W1 optimizer updates exact vs original L0 for loss, output, traces, gradient, master/Q, Adamax and RNG; full-duration exponential phase scientific hashes and RNG exact on each device. Linear phase same initial hashes/input/labels/ordered batch/source identity and RNG, changed loss 22.06952667236328 ->22.10649871826172 both devices, changed output/traces/gradients/master hashes as intended. No real held-out evaluation.

## Residual precision sensitivity — do not equate correctness with cross-dtype identity
W1 FP32 vs FP64, within each device, corrected linear max relative L2 gradient discrepancy across three matrices:
| update | CPU | CUDA |
|---|---:|---:|
| 1 |0.0007801947|0.000001818761|
| 2 |0.0000603281|0.0001715180|
| 3 |0.1348935893|0.1348726667|
Ratios, not percent. All hidden/output spikes identical across dtype in all six corrected linear comparisons. Max hidden voltage discrepancy update1 3.47131e-7 both, update2 3.97302e-7 both, update3 .01574796 CPU/.02362229 CUDA. FP32 vs FP64 effective code mismatches after updates 1/2/3 are 0/1/12 on both devices, final per-matrix 10/2/0. Legacy CPU 0/7/62 and one hidden spike mismatch by update3; legacy CUDA 0/0/0. Thus improvement in legacy CPU case but not universal improvement for all device/dtype comparisons. Exponential retains all codes and spikes and max gradient relative discrepancy 1.979634e-6.

Offline diagnostic using stored pre-reset hidden voltage times (1-emitted spike) reconstructs post-reset state feeding next timestep (exclude last state). Compare abs(post)>delta using respective dtype decrement, delta=.001/.06. Hidden gate mismatches FP32/64 per update CPU 1/1/1, CUDA 0/2/1, readout zero throughout. Example CPU update1 sample0,t10,neuron8 post FP64 .01666666666666658 vs FP32 .01666678488254547 straddle delta. Confirms boundary sensitivity of the approved nonsmooth derivative, distinct from legacy forward sign oscillation. Later quantized code differences also change trajectories; no exclusive causal attribution for every gradient difference. Do not introduce tolerance band, smoothing or change gradient rule without new approval.

Same-dtype CPU/CUDA cross-comparison derived from raw values: corrected FP32 max gradient relative L2 2.24827e-7 across three updates/all matrices (L0 4.16186e-7); all spike and code indices exact both legacy and corrected. Corrected FP64 max 8.702681e-4 (L0 .806732514), hidden/output spike hashes exact all three updates (L0 one hidden spike differs at third), Q code mismatches 0/2/2 (L0 0/7/62). This supports chosen FP32 standard and mitigation of A27 in fixture, not universal bitwise equality. Preserve this residual as D09 numerical caveat for P4, retain exact independent boundary tests. No new scientific change proposed.

## Realistic phase cost (median seconds; same ordered first128 training records, T3700)
| mode/device | L0 total | D09 total | D09 forward | D09 gradient | D09 optimizer |
|---|---:|---:|---:|---:|---:|
| linear CPU |14.890602|18.341286|1.295497|17.041754|.001733|
| linear CUDA |14.869177|15.307930|8.272833|6.953325|.001486|
| exponential CPU |15.049338|15.991992|1.209425|14.821989|.001050|
| exponential CUDA |14.312653|14.128370|7.449726|6.676598|.001522|

Linear descriptive CPU +23.17%, CUDA +2.95%; exponential unchanged scientific control CPU +6.26%, CUDA -1.29%. Not paired/interleaved across revisions; observed runtime variability and changed trajectories preclude attributing all cost to new operation. Corrected linear total ranges CPU17.689–19.451s, CUDA14.328–15.430s; exp CPU15.904–18.705, CUDA13.569–17.204. Linear CUDA peak allocated 306.354 ->403.887 MiB (+97.532 MiB, +31.83%), constant across respective three repeats; exp306.354 unchanged. Isolated update, not full epoch. New autograd operations have memory cost, optimize after R1 only. No speedup claimed or required for correctness.

## Disposition
Recommend accepting D09 scientific implementation, user acceptance pending. All planned D09 regression and matched diagnostic evidence delivered. Remaining cross-precision/cross-device sensitivity at mathematical kink and quantization boundary explicitly retained; no additional correction proposed on this evidence. D28 legacy linear checkpoint semantics/version migration remains mandatory. R1 not approved. Next package after user acceptance: D18–D22/D24 zero-based indexing, strict encoding schema/validation, temporal discretization, split/provenance and ordered feature identity; retain all acceptance requirements incl actual 1080 train/validation records and independently measured coordinate changes. No HPO or early stop changes. No other production edits in this review.
