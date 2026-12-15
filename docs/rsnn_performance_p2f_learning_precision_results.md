# P2f.1b learning-path precision results and FP32 standard

2026-12-15. User: "I think we should make FP32 our standard. 64 is too heavy anyway." D25 approved direction: FP32 standard for training/inference in the corrected framework; FP64 retained as explicit high-precision verification and compatibility option. Change defaults only in P3, not now. Pure FP16 training demonstrably unsafe; propose rejecting it until separately approved mixed-precision design is validated. Exact accumulation, TF32, high-bit quantizer arithmetic and precision conversion/migration policy remain for review. Do not silently cast historical checkpoints or use reduced precision to claim matched speedup.

## Verified evidence
Archive rsnn_p2f_learning_precision.zip SHA256 2c9f90891dc727b546755c7de0f337d20c5a3ecbe87a6349ac06db2a966f2c99; ZIP integrity OK. Members:
- rsnn_p2f_learning_precision_cpu.json a2d737e8ac29a8361049aa6a69b9881398e7da1f6f7556b0010bdfe67cd292aa
- rsnn_p2f_learning_precision_cuda.json 643a05897acbae2b4554a17b64956c989eb395dd5f1718ec88671e559581a597
Measured HEAD b9454f32a433e125621cbcef9506fb11cacab7aa, harness SHA256 03e6bb77cbd1c75e48b48f2f2134d9ab07be0314c3f5b2634808a6c869d50f5c. Both COMPLETE, no harness errors, 12 arms/device, W1 B4/T64/H12/I24/C6, seed42, 8-bit, hard reset, clamp-1, refractory3, 0% noise, Adamax lr .07944159; TF32 matmul false, torch 2.13.0+cu130, CUDA RTX A500 Laptop GPU. BPTT graph, e-prop no_grad diagnostic. Same FP64 generated fixture cast to each dtype. All 24 FP64 and 24 FP32 updates finite; all eight FP16 arms stopped on nonfinite after first update. Synthetic only, no held-out use.

## FP32 versus FP64
Within each device, max relative L2 gradient discrepancy across all three matrices and all three updates (ratio, not percent), maximum absolute loss discrepancy, and hidden spike mismatches across updates:
| Mode | CPU grad rel | CUDA grad rel | CPU max loss abs | CUDA max loss abs | CPU/CUDA hidden spike mismatches |
|---|---:|---:|---:|---:|---:|
| BPTT linear | .806732139 | 7.40348e-5 | .000291574 | 9.28245e-8 | 1 / 0 |
| BPTT exponential | 1.97963e-6 | 1.95548e-6 | 1.24615e-7 | 9.75882e-8 | 0 / 0 |
| Bellec | 2.31472e-7 | 2.16056e-7 | 1.85280e-6 | 8.19683e-7 | 0 / 0 |
| Frenkel | 1.86479e-7 | 2.18189e-7 | 1.85280e-6 | 4.63512e-7 | 0 / 0 |

All BPTT output spikes exact across dtype within device. E-prop output probabilities differ by <=1.535e-7, hidden spikes exact. For exponential BPTT and both e-prop modes, all post-update effective 8-bit code indices (round stored Q*127 for this codebook) identical across dtype within device in all three updates. Not bitwise equality of floating Q values; <=2.863e-8 differences from storage rounding. Max master discrepancy exponential BPTT 2.960e-6 CPU/1.798e-6 CUDA; Bellec 2.244e-6/2.452e-6; Frenkel 2.627e-7/3.703e-7. No general accuracy equivalence claim.

Legacy linear exception: CPU first update input/recurrent relative gradient discrepancies .02034345/.01489728 with identical spikes; second .02620278/.03019468, seven post-update code indices changed across matrices; third one hidden spike changes, 62 post-update code indices differ, max hidden voltage discrepancy .967191831 and max master abs .06021618. CUDA linear within-device code indices stay identical in all three updates; max hidden voltage difference .033333275. Earlier A27 evidence establishes discontinuous signed leak near zero as an amplification mechanism. These new trajectories are consistent with that issue, not a proof of exclusive causation for every later difference. Do not interpret finite FP32 as equivalent to FP64 on legacy linear; repeat precision comparison after D09 correction, including matched fixed-weight and multi-update cases. D09 priority reinforced.

## FP16
All gradients and optimizer state tensors recorded finite at failed first update; master nonfinite counts identical across devices: input/recurrent/output = 0/24/7 linear BPTT, 0/23/7 exponential BPTT, 0/26/6 Bellec and Frenkel. Recurrent diagonal zero gradients included. Consistent with epsilon underflow/zero denominator from P2f.1 primitive test; not safe to substitute FP16. Do not merely mask nonfinite quantized outputs. FP16 inference and mixed precision are separate unapproved numerical policies.

## Performance interpretation and acceptance
FP32 floating tensors use 4 bytes/value vs FP64 8. Actual GPU peak includes large library allocations; step3 BPTT peak 16.835 vs 16.721 MiB, e-prop 16.569 vs 16.478 MiB. Increment above pre-update allocation .441 vs .393 MiB BPTT, .176 vs .152 MiB e-prop. These small fixtures and unbalanced/cold-start timings do not establish end-to-end memory reduction or speedup; P2g matched realistic workload required. Historical FP64 L0 evidence remains valid for FP64; add explicit FP32 L0 baseline before changing defaults, and compare corrected FP32 to corrected FP32 for optimization. FP64 independent oracles retained. FP32 target not R1 approval. Record dtype and effective precision in artifacts, preserve quantization bit depth as separate setting. Validate default consistency across CLI, NNI, controlled runners, data, checkpoint and documentation. No automatic TF32/autocast or quantizer working-dtype change.

P2f.1 complete at initial scope. P2f.2 persistence/inference and P2f.3 monitoring/finite checks remain active; A07 and A19 policy review pending. No production edit.
