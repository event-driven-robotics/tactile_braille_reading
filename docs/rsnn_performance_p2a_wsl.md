# P2a — initial WSL legacy measurements (2026-12-11)

## Provenance and scope

User executed the existing P2a harness on laptop WSL, in the existing Poetry repository checkout. Both reports have status COMPLETE, 15 cases, zero exceptions, clean git status, L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7 and measured HEAD a7c90996976e1718a99c3b9bfee368707b03cc83. Harness SHA256 1c82803601d11e935408c7bee332bd384c56555c9ec75221f08ad54929d7229a. Report file hashes (original uploaded bytes, retain originals locally):

| File | SHA256 |
|---|---|
| rsnn_p2a_cpu.json | 04500a581a1c73a3cd89f88191ac85b967bf80f8f8a7bd5a3dad595ad0bfbb88 |
| rsnn_p2a_cuda.json | f33a8be0776be41f10846f55ac907a1aabd650a7bb191f3de645ca15991120d2 |
| rsnn_p2_hardware.txt | 10bba3d29b1863148f61c8a327d9dcab80dea64e2f0fd9a6842a02cd5d7ae6e8 |
| rsnn_p2_environment.txt | b30e4c3fac102f175ba2cdc0a4ac4dc0f11258c46813fc9c9a56d463936ed7ca |

No raw reports committed; poetry.lock was included in the user's locally created ZIP but was not separately uploaded. Retain the local lock and freeze unchanged. Python 3.11.15, torch 2.13.0+cu130, NumPy 2.4.6, Triton 3.7.1, pytest 9.2.0; WSL2 kernel 6.18.40.1, glibc 2.43. Intel i7-1360P, 16 logical CPUs visible, 24 GiB WSL RAM, 7 GiB swap; RTX A500 Laptop GPU, 4096 MiB VRAM, 30 W cap, driver 596.86, reported CUDA driver compatibility 13.2, PyTorch build 13.0. No other GPU process in hardware snapshot after run (not evidence of no contention throughout). FP64, two CPU threads, seed 42, batch 4, T=64, I=24, H=12, C=6, 8-bit STE, one warmup, three measured updates per arm; BPTT uses linear leak, e-prop exponential leak. Deterministic algorithms disabled, TF32 matmul false, cuDNN TF32 true. Inputs and initial weights generated separately per device; CPU/CUDA hashes differ. No actual dataset, real test data or production changes.

## Correctness observations

All seven scalar feedforward fixtures yield identical observed trajectories on CPU and CUDA. Five match independently specified expectations (strict threshold/hard reset, noiseless soft reset, synaptic integration, refractory suppression with continued integration, forward clamp). Both linear-decay fixtures disagree only in membrane trace:
- Positive initial drive +0.125, decrement .25: expected [0.125,0,0,0], L0 [0.125,-0.125,0.125,-0.125].
- Negative initial drive -0.125: expected [-0.125,0,0,0], L0 [-0.125,0.125,-0.125,0.125].
- Spikes remain zero in these specific fixtures; no evidence here of changed classification or recurrent gradients. A04 confirmed against S04. Recurrent layer, nonzero inputs, gradient kink, realistic impact and per-correction baseline still required.
- Independent regularizer fixture L1=2, L2=4, combined unit-coefficient spike gradient=1.25 for every element; exact match on both devices.

## Noise, copy and RNG observations

A02: same seed and same four-step drive; noise None does not change RNG hashes; 0% and 10% change CPU RNG to the same final hash on CPU and CUDA. CUDA RNG remains unchanged in all three forward arms. All observed voltages and spikes equal in this specific fixture, including 10%; this does not prove nonzero noise has no effect, as threshold samples were not captured and fixture may not distinguish them. Confirms redundant zero-noise RNG consumption, not the exact count or timing of random calls. Removing it changes the global CPU RNG stream (and may affect later shuffling/ties); require explicit policy review. A01: original layer noise stds [.1,.1], copy returns [None,None] on both devices. A06: CPU model copy changes CPU RNG; CUDA model copy changes CUDA RNG (CPU RNG unchanged). This demonstrates configuration loss and RNG side effects; no selected checkpoint validation accuracy impact measured. Fix proposals remain gated.

## Timings (synthetic batch, not full training)

Median of three non-warmup synchronized elapsed times, milliseconds. Total is median of per-update total, not the sum of phase medians. Ranges min..max; loss/gradient phase includes objective and BPTT backward or manual e-prop calculation. Peak allocated MiB, not total process VRAM; peak memory can include allocator and previous-arm state.

| Device | Mode | Noise % | Forward ms | Loss+gradient ms | Optimizer ms | Total ms | Total range ms | Peak alloc MiB |
|---|---|---|---:|---:|---:|---:|---|---:|
| CPU | BPTT | 0 | 15.405 | 10.699 | .266 | 26.105 | 25.91–28.33 | n/a |
| CPU | BPTT | None | 11.776 | 13.619 | .276 | 25.665 | 20.87–26.95 | n/a |
| CPU | Bellec | 0 | 7.152 | 10.733 | .240 | 19.929 | 15.94–20.36 | n/a |
| CPU | Bellec | None | 6.312 | 7.887 | .212 | 14.208 | 12.96–14.73 | n/a |
| CPU | Frenkel | 0 | 7.235 | 7.367 | .245 | 14.530 | 14.17–16.70 | n/a |
| CPU | Frenkel | None | 5.568 | 9.119 | .309 | 14.830 | 14.69–15.44 | n/a |
| CUDA | BPTT | 0 | 106.548 | 49.305 | .625 | 183.799 | 138.64–191.15 | 16.76 |
| CUDA | BPTT | None | 96.737 | 59.352 | .597 | 155.585 | 153.82–211.19 | 16.76 |
| CUDA | Bellec | 0 | 60.741 | 66.963 | .631 | 128.304 | 89.43–181.57 | 18.37 |
| CUDA | Bellec | None | 55.121 | 81.322 | .479 | 138.145 | 91.42–149.98 | 20.40 |
| CUDA | Frenkel | 0 | 47.353 | 55.065 | .511 | 131.895 | 86.67–169.76 | 21.61 |
| CUDA | Frenkel | None | 59.774 | 38.583 | .409 | 101.815 | 72.22–104.70 | 22.83 |

Within each device/mode, 0 and None have identical input hashes, all three initial and final weight hashes, and all four recorded loss values (including warmup). Every recorded gradient finite. This is strong fixture-specific evidence for the numerical redundancy of zero noise on a fixed repeated batch, not per-timestep/gradient equality proof or full-training RNG equivalence.

Total time reduction (1 - median_none/median_zero): CPU BPTT +1.69%, Bellec +28.71%, Frenkel -2.07%; CUDA BPTT +15.35%, Bellec -7.67%, Frenkel +22.81%. Fixed order, only three observations per arm, heterogeneous warmup and high CUDA variability; no accepted speedup estimate. CPU first BPTT warmup optimizer 1.170 s versus later sub-ms; CUDA first BPTT warmup total .466 s. Do not mix startup and steady-state latency. GPU slower at these dimensions (zero-noise median ratios CUDA/CPU 7.04, 6.44, 9.08); consistent with dispatch/launch-heavy tiny workload but does not establish cause. CPU and CUDA inputs differ, so this is timing context only, not a matched cross-device correctness/acceleration experiment. No algorithm ranking because dynamics and learning rules differ.

A25: every measured e-prop iteration on both devices has requires_grad=True for hidden membrane and readout membrane; hidden spikes False. All three manually assigned gradients require grad in both e-prop modes, versus False for all three BPTT weight gradients. Confirms autograd tracking of unused manual learning computations; not evidence of an unbounded memory leak. No no_grad comparison yet. GPU peaks differ across arms and should not be attributed to specific changes without isolation. Current harness does not capture grad_fn details, actual gradient hashes/optimizer state or CPU RSS; retain as P2d follow-up.

## Proposed next investigation (not yet authorized)

P2a infrastructure evidence complete, approval to close and proceed requested. P2b focus A01/A02/A06:
- Independent fixed/injected threshold sequences including threshold-adjacent examples, recurrent and feedforward layers, non-unit nominal threshold, both reset modes, nonzero noise. Record threshold draws and correlation/shape, actual forward traces and post-copy behavior. Instrument calls separately from timings.
- Compare zero versus None with CPU-generated shared input/weight fixture transferred to each device. Capture individual tensor/gradient/optimizer state checks, RNG state and next shuffle/tie draws; reset or replay identical optimizer initial state for each paired timing trial. Do not conflate RNG policy and pure performance.
- Randomized or counterbalanced arm order, additional warmups, >=10 measured repetitions per arm, fresh process or explicit cleanup for comparable peak memory, synchronized timings and separate profiler run. Start B=4,T=64 then B=16,T=256; increase to B=16,T=1024 only if memory safe, before longer sequences. Use laptop on stable power, one run at a time; no large H=450 or B=128/T=3700 workload yet.
- Proposed decision gate: measure call counts and overhead, reproduce copy behavior on real selected-model paths using synthetic validation, and approve RNG separation and checkpoint noise semantics before any production change. No test-set access. Later P2c covers A04 and P2d covers A03/A12/A25, including diagnostic no_grad contrast without production edits.

No R1 or correction approved. This is a report of the observed smoke evidence, not exhaustive feature validation or full training performance.
