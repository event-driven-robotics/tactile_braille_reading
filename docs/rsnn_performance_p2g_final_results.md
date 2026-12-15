# P2g final phase and monitoring evidence; P2 closure

2026-12-15. User: "we can ignore HPO and early-stopping. we take of that in another work package. let's finish everything before that and after that (if ready) start implementing the scientific corrections." A16/A24 explicitly deferred to the other work package, no implementation or approval gate here; retain findings and coordinate integration later. All D01–D31 approved; P2 closed in revised scope, P3 authorized by this instruction conditional on evidence, satisfied below. R1 remains unapproved.

Archive rsnn_p2g_final.zip SHA256 dfa726d3eaa7e15cb377202e9f3d61254db863d0d255d38d4ace05d5acefc5c6, direct ZIP integrity check passed. All ten members COMPLETE, no errors, measured HEAD 3058a5c6d1d4e80ac488862d3062fe4c46b27467. Phase harness SHA256 f8eb293d68dfd6b2d7c6b023cf61969389174bb6d8df910e43c2851f995822ff; audit harness 948a5bd1cff54a6f67a3f6b79b5c5b5e1d1951c1d39de24f0a020f5a9a1543ca.
Member SHA256 (prefix rsnn_p2g_):
- phase_bptt_linear_cpu.json 47de8c5e4dd0d555c4dcd7a31c657bc309aaf9580720372a8a4f60b3c68ae420
- phase_bptt_linear_cuda.json 062f554da7146be9da4b961cf03609778ab5cfac352c151b34b2b7f6357c1e5e
- phase_bptt_exponential_cpu.json cef86976301a2fee751e1c1bec176440155a5d1f9e167c8ccd0f361e3d189aeb
- phase_bptt_exponential_cuda.json d8f1dd8414d86f1ddaebf6b4fb81536a7b198e0538598d082557aeda39eaef58
- phase_bellec_cpu.json f0f9b2f3f30dac5406941cbb0204a2c67a328b15e3f7d791163c70a762a4c798
- phase_bellec_cuda.json f12dcf6a673b42b9730411e496193d4018887e1832b9b9210d4726d7c6044416
- phase_frenkel_cpu.json 94d0ad82ee6efd0af5dfd0b973bf5d067d7e8098655c9f93c8147ab02aa00aea
- phase_frenkel_cuda.json f3544140376db8e76619a7b9fa7cbd6ae9687231730e8f840f9b74cae7e5d804
- audit_cpu.json b2b785882596d0a7fc9ff8595bf44178f3b129cf1c8bdc9972fa229f87a26a0d
- audit_cuda.json 88cbe077da582017ac3a9865ae5f799563809c42ba318e4df90119a452e143fa

## Full-duration phase timing (seconds, median of three fresh-state updates)
| Mode/device | Forward | Gradient incl loss | Optimizer | Total | Total range |
|---|---:|---:|---:|---:|---:|
| linear CPU |.93520|13.97763|.00095|14.89060|14.264–15.066|
| linear CUDA |8.06732|6.79953|.00173|14.86918|13.732–15.953|
| exponential CPU |.97440|14.00671|.00111|15.04934|14.829–15.502|
| exponential CUDA |7.70516|6.72268|.00158|14.31265|14.302–14.648|
| Bellec CPU |1.04893|2.25646|.00070|3.31754|2.475–3.430|
| Bellec CUDA |3.48993|3.60084|.00062|7.27198|7.049–8.083|
| Frenkel CPU |.57200|1.21325|.00039|1.77440|1.716–1.896|
| Frenkel CUDA |3.21485|3.65497|.00094|6.87046|6.514–7.200|

All 48 updates (8 arms x warmup + 3 full updates + 2 prefix updates) finite; each warmup/three repeat set exactly matches loss, output, traces, gradient/master hashes and RNG within arm. All eight matched unprofiled/profiled 256-step prefix pairs exact on same fields. Marginal phase medians need not sum to median total. Isolated update helper, no actual full epoch overhead. See previous P2g.1 for full training and validation. No accuracy or statistical speedup claim. CUDA prefix counts:
| Mode | cudaLaunchKernel | cudaStreamSynchronize | cudaMemcpyAsync | aten::nonzero | aten::index_put_ | aten::normal | aten::bmm |
|---|---:|---:|---:|---:|---:|---:|---:|
| linear |23193|1024|2563|1024|1536|512|772|
| exponential |21119|1024|2563|1024|1536|512|772|
| Bellec |16462|512|1024|512|768|256|1282|
| Frenkel |15180|512|1024|512|768|256|1282|

All cudaDeviceSynchronize count5. Aggregate kernel/launch/CPU times are not elapsed fractions or callsite proof. Large counts corroborate prior P2b profiles; prioritize fixed-shape threshold/refractory operations, graph removal (D13), and later temporal compilation/fusion; no optimization before R1. Prefix counts not extrapolated to full-duration exact counts.

## Actual A14/A26 runtime evidence
A14 actual first debug batch B4/T64: legacy mean hidden counts [0.109375,.046875,0,.125,.078125,.109375,.109375,.15625,0,.0625,.140625,.015625]; correct [1.75,.75,0,2,1.25,1.75,1.75,2.5,0,1,2.25,.25]. Exact factor16 for nonzero entries (T/B), same on both devices. Logged projection agrees with unquantized post-update master times pre-update spikes; maximum abs difference from pre-update quantized projection .2457420378923416 both. D30 baseline complete incl real P2g.1 loss aggregation discrepancy.

A26 actual seven synthetic samples, noise std .3, expected control vs legacy nonforking vs expected+intervening RNG. Both devices identical counts:
| Mode/policy | Output differing entries | Hidden spike differing entries | Prediction mismatches |
|---|---:|---:|---:|
| BPTT expected |0|0|0|
| BPTT legacy |72|232|1|
| BPTT intervening |83|221|1|
| Bellec/Frenkel expected (each) |0|0|0|
| Bellec/Frenkel legacy (each) |2568|225|1|
| Bellec/Frenkel intervening (each) |2580|222|2|

All six expected controls equal draws (256 BPTT,128 each e-prop), all 12 nonforking/intervening arms differ. A26 baseline confirmed, not real dataset mismatch rate; D31 single realization required. A16/A24 cases are present in archive but no further analysis/policy or implementation here per user. External hardware address protocol unresolved, not changed; D31 probability export prohibition still required.

## P3 entry
First isolated correction D09/A04/A27: saturating linear leak in both current RSNN layer classes only. Independent P2c scalar/tangent oracle, W1/W2/W3 evidence, FP32/64 learning precision and P2g full phase baselines already available. Mathematical rule sign(v)*max(abs(v)-delta,0), derivative 1 strictly outside dead zone, 0 at/inside including delta=0,v=0; reject invalid linear decrement negative/nonfinite. Preserve exponential decay, clamp/reset/refractory/noise ordering, no e-prop eligibility change (linear e-prop training remains unsupported). Regression in both layer types, FP32/64, CPU/CUDA, exact boundary values, repeat traces and independent gradients, exponential control. Matched real full-duration BPTT phase retest on corrected branch and W1 precision comparison before accepting D09; test scope approx prior full-batch cost plus short synthetic tests. Checkpoint semantics change for linear models: old artifacts not silently treated as equivalent, D28 migration outstanding. No performance claim. A28 zero-based/schema/time-grid correction next as coordinated data work; remains mandatory. All production changes staged one correction at a time; user review before accepting each and R1. No HPO/early stop edits, no merge.
