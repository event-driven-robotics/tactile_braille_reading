# P2g final legacy evidence protocol

2026-12-15. User approved D26–D31, closed P2f, authorized P2g. D01–D31 approved scientific/architectural policies, not implementation authorization. L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7 immutable. No production edits or R1, no real held-out feature processing/evaluation, no remote jobs. P3 separately gated.

## P2g.1 realistic epoch baseline

scripts/research/rsnn_realistic_profile.py (d1eb6ef). One device/mode per process to isolate allocator and graph retention; laptop WSL sequential only. Actual L0 train() with unmodified training/validation DataLoader (4 workers, pin_memory=True), native graph-enabled e-prop, expected accuracy, strict_training=True, metric_history, weight telemetry enabled, fixed-weight full-training evaluation disabled (interval0), validation each epoch, legacy best snapshot. No full CLI/NNI invocation (they enter held-out evaluation). Two epochs by default, both recorded (first includes cold-start overhead, second includes training history/allocator effects; not independent repeated benchmarks). No warm-up that changes measured weights or order. No automatic OOM fallback, no shorter timeline or smaller batch substituted if a configuration fails. No speedup claim.

Verified source identity: mechanoreceptor_encoded.pkl SHA256 cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02; require exact match. Trusted local pickle, declared G–L stratified split seed42 (840 train/240 validation, as P2e), inspect labels to reconstruct membership then subset prior to actual loader, capture actual legacy pre-split tensors in chunks16 using previously exercised capture_legacy. File deserialization reads local object but no held-out events rasterized or passed to model. No real test dataset handed to train; ForbiddenTest sentinel. Record ordered source row IDs, tensor hashes, class counts, require matching occupied bins 856719 train/241783 validation, all 12 physical taxels selected but L0 erroneous shifted FA/SA feature mapping retained. Not verified historical membership for other HPO runs. No source metadata fed into learning.

| Configuration | Value |
|---|---|
| dtype | FP32, default torch dtype FP32; TF32/FP32 matmul precision recorded |
| B/T/I/H/C | 128/3700/24/12/6; train batches 6x128+72, val 128+112 |
| duration/bin | 3700ms/1ms |
| modes | BPTT linear (controlled-runner anchor), BPTT exponential control, Bellec exponential, Frenkel exponential |
| quantization | 8-bit, original FP64 quantizer working arithmetic |
| decay | tau60ms; linear dt/tau or exponential exp(-dt/tau) |
| neuron config | hard reset, clamp-1, threshold1, ref3, gamma15, alpha0, zero-percent noise (L0 still samples) |
| optimizer | Adamax lr .07944159, betas .9/.995, fresh each run |
| regularizers | L1=.0015, L2=.01 BPTT only |
| seed |42 CPU-generated matched initial masters cast FP32, reset global RNG before training |
| monitoring | actual train metric history, telemetry, validation; no debug/trace artifacts or fixed-weight train pass |
| timing | native per-epoch optimization/validation/batch wall times, total synchronized wall clock including callbacks; per-epoch allocated/reserved peak GPU memory and CPU RSS/HWM, GPU before/after status, initial/final/master/Q hashes, RNG hashes |
 
Matched weights generated in CPU FP64 using separate generator and standard initialization scale; not claimed byte-identical to historical CLI seed42 device-specific initialization. Default dtype FP32 affects legacy scalar noise tensor dtype, explicit configuration choice, not silently equivalent to old FP64. Each device/algorithm has own trajectories; comparison not ranking algorithms or proving cross-device equivalence. CPU/GPU timing includes native DataLoader and metrics. Epoch callback samples memory, hashes small matrices and writes JSON; overhead outside recorded native epoch timing and inside total wall time. GPU before/after status not continuous contention trace. Two epochs single run per configuration descriptive, not repeated statistical speedup; later benchmark on matched corrected reference with repeated timings and profiles. If laptop cannot fit graph-enabled e-prop full workload, document failure and then separately review smaller explicit workload; do not silently implement D13 in legacy.

Initial run order BPTT linear CPU/CUDA, then remaining configurations sequentially as resources permit. Inspect results for errors and timing before further runs. P2g.2 separate synchronized phase/kernel profiler (matched inputs and explicitly documented instrumentation) and A14/A26 targeted synthetic runtime baselines. P2g.3 HPO/early stop policy review; no real held-out evaluation. All outstanding correction acceptance tasks remain unchecked.

## Remaining audit dispositions
A16 source: utils/nni_braille_reading_rsnn.py:1497–1550 evaluates test for each repetition and gates success on completeness/finite test accuracy; utils/nni_training_param_optimization_backbone.py aggregate_metrics validates test_accuracy before producing mean validation objective. Test not ranking criterion but test failure can invalidate a trial. Proposed validation-only HPO contract, test not accessed until separately approved final evaluation; demonstrate using synthetic aggregate and sentinel before policy review. A24 source train_snn.py:1199–1227 checks fixed-weight training accuracy only at exact configured epoch vs chance+percentage points, not improvement during the window; expected mode rejects legacy early stop. Coordinate with separate early-stop work, no redesign without approval. P2g targeted probes must capture actual behavior; do not infer fix from source alone.

A14 actual partial-batch training log and forward projection baseline and A26 non-forking/intervening RNG trace mismatch baseline required before relevant P3 correction. D26–D31 approved (including deferred full interrupted-training continuation); no hardware protocol approval. P2g exit: reviewed realistic FP32 baseline with recorded limitations/failures, targeted remaining evidence, final disposition and explicit P3 authorization. No production changes.
