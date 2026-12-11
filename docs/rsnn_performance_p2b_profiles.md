# P2b W2 — operation-level legacy profiles (2026-12-11)

## Evidence and scope

L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; measured HEAD 90b50e50ab2dcac1d404238de5ebdabbe1887909; harness SHA256 44851dabc2a74f62c2dd79f2042907301f99b0b2139177db0b36939db723bd6c. Original archive SHA256 9f1a53e8bdbef8e380e84134f2d80fae3d2523a229a8503ea2c6949a7e286bf0.
- rsnn_p2b_profile_w2_cpu.json SHA256 1d50cc2c573452ac434b0152167d5d4ddd62086dc9edb85338fd9268e3bd1e5e
- rsnn_p2b_profile_w2_cuda.json SHA256 81f94886d248ad7bdc96468176b9c98dbc16296c0757a24282187377c5c8cc10

Both COMPLETE, zero exceptions. Same W2 fixture, all input/label/initial weight hashes match previous W2. WSL, torch 2.13.0+cu130, FP64 B=16,T=256,H=12,I=24,C=6, 8-bit, seed42, two CPU threads. One separate profiled update per arm after an unprofiled warmup update of that model (not the fresh-weight timing trial). CPU and CUDA each have two profiles, noise 0 vs None. Preliminary one-pair snapshots exact within device; preliminary total times CPU 126.754/94.205 ms, CUDA 646.927/588.615 ms; not accepted timing samples. Raw Chrome traces not uploaded; retain locally. No stage-level profiler ranges or kernel occupancy/clock counters; no absolute wall-time accounting from these aggregated events.

## Operator counts and CPU time

Counts are per complete profiled training update, not forward only. Times ms, cumulative across all events in one profile.

| Operation | CPU count zero/None | CUDA count zero/None |
|---|---:|---:|
| SurrGradSpike | 512/512 | 512/512 |
| SurrGradSpikeBackward | 512/512 | 512/512 |
| aten::normal | 512/0 | 512/0 |
| aten::to | 4117/2069 | 2573/525 |
| aten::empty | 6143/3583 | 5639/3079 |
| aten::copy_ | 5136/4112 | 3591/2567 |
| aten::item | 2061/1037 | 2051/1027 |
| aten::nonzero | 1014/1014 | 1024/1024 |
| aten::index | 512/512 | 512/512 |
| aten::index_put_ | 1536/1536 | 1536/1536 |
| aten::bmm | 772/772 | 772/772 |
| cudaLaunchKernel | n/a | 23804/23804 |
| cudaStreamSynchronize | n/a | 1024/1024 |
| cudaMemcpyAsync | n/a | 2563/2563 |
| cudaDeviceSynchronize | n/a | 5/5 |

| CUDA operation | Self CPU zero/None ms | Inclusive CPU zero/None ms | Device total zero/None ms |
|---|---:|---:|---:|
| cudaLaunchKernel | 200.843/237.469 | 200.843/237.469 | 0/0 |
| cudaStreamSynchronize | 39.040/55.413 | 39.040/55.413 | 0/0 |
| cudaMemcpyAsync | 33.553/32.542 | 33.553/32.542 | 0/0 |
| cudaDeviceSynchronize | 1.534/.415 | 1.534/.415 | 0/0 |
| aten::nonzero | 31.653/33.168 | 128.821/150.007 | 8.567/27.325 |
| aten::bmm | 29.217/32.593 | 38.472/44.163 | 7.715/27.225 |
| aten::index | 9.095/9.985 | 81.940/91.815 | 6.112/19.941 |
| aten::index_put_ | 4.232/3.608 | 102.158/116.680 | 6.961/22.321 |
| SurrGradSpike | 16.792/15.780 | 53.058/52.064 | 2.175/7.050 |
| SurrGradSpikeBackward | 23.900/22.188 | 86.050/95.725 | 5.167/17.114 |
| aten::normal | 5.443/0 | 19.898/0 | 0/0 |

Sum of self CPU events: CPU profiles 105.130/91.970 ms; CUDA profiles 783.807/822.967 ms. Four CUDA runtime API categories above sum 274.970/325.839 ms (35.08%/39.59% of CUDA profile self CPU aggregate). Not wall time or removable fraction. Inclusive operator times nest and must not be added; device totals also nest. Runtime API calls are not GPU kernel elapsed time. Count average ~93 launches per network timestep including backward and optimizer. Count unchanged across noise arms. Kernel event names starting with "void " have 54 names and 24577 events in both arms, cumulative device time 50.250/169.290 ms; this is a name-filtered subset, not total GPU busy time or direct reconciliation to launch counts. Large device-time variability (e.g. bmm ~3.5x) precludes speedup inference from single profiles. Need timeline/clock/thermal controls and repeated profiling for attribution; no proof of GPU utilization from these aggregates.

## Source crosswalk and optimization priorities (proposals only)

- SurrGradSpike.forward in utils/neuron_models.py:195–197 uses zeros_like and boolean-indexed assignment. Both neuron loops (510–570,875–936) call once per step/layer; 512 calls. Candidate fixed-shape comparison cast, retaining custom backward, strict threshold, dtype, device and detach semantics. E-prop hard spike path separately uses boolean assignment; needs its own coverage. Compare forward spikes and surrogate gradients including equality, NaN/Inf policy, all relevant dtypes and noncontiguous inputs.
- update_refractory_perdiod_counter at 397 and 739 uses batch_slice[batch_slice > 0] -= 1 and batch_slice[spk > 0] = ref_per_value. Candidate fixed-shape saturating decrement and conditional update, preserve partial batch and exact refractory semantics. No semantic change during optimization; P2c/P3 resolve physics first. The 512 aten::index, 1536 index_put_, 1024 CUDA nonzero and stream sync counts are consistent with indexing operations in both loops. Aggregated profile cannot prove exact callsite attribution; use phase/callsite ranges or isolated microbenchmarks before changes.
- Recurrent timestep einsum plus backward explains many small bmm operations (772 total); consider matmul/layout and fusion only after reference approval and benchmark isolation.
- Backward includes 512 SurrGradSpikeBackward and SelectBackward0 calls; consider eliminating redundant clone and history handling only after exact gradient checks. Fusion/compilation is later and must preserve all accepted feature paths.
- A02 zero-noise sampling adds 512 CPU normal calls plus 2560 empty, 2048 to, 1024 copy_ and 1024 item calls in both device profiles, without changing CUDA runtime call counts. W3 forward benefit consistent with host overhead; separate RNG policy correction from performance.
- GPU launch/sync pattern now empirically documented, not proof that any particular change delivers a given wall-time benefit. Prioritize fixed-shape eager operations after R1, before compiler/custom kernel work.

## Remaining P2b protocol (authorized existing scope)

New isolated `scripts/research/rsnn_noise_replay.py` commit 31380314ec5f4065350a4dbaf4c177e6ea559e9a. CPU then CUDA, FP64 B=4,T=256,H=12, 16 sequences; BPTT only. Observe real sampled thresholds (pass-through, no injected values), 4096 samples/layer/device, nominal 1 and std .1; compare empirical moments, temporal lag-one and same-time cross-layer correlations, exact seeded replay with/without instrumentation and RNG hashes. Not a formal distribution/independence proof. Actual train() one epoch with synthetic train/validation, sentinel prohibits test access, compare current and selected model weights/noise/evaluation, expected-vs-legacy validation RNG and trusted self-generated checkpoint reload. Actual CLI reload helper tested separately and exceptions retained (not hidden by workaround). No real dataset, no production edit, no timing claims from instrumented calls. Temporary self-generated checkpoints removed after case; report retains hashes and observations. Harness statically reviewed, not run on laptop yet. Commands:

```bash
git pull --ff-only
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_noise_replay.py --device "$dev" --output "/tmp/rsnn_p2b_replay_${tag}.json" || break
done
zip -j /tmp/rsnn_p2b_replay.zip /tmp/rsnn_p2b_replay_cpu.json /tmp/rsnn_p2b_replay_cuda.json
mkdir -p results/rsnn_performance/p2b
cp -n /tmp/rsnn_p2b_replay* results/rsnn_performance/p2b/
```

Upload reports even on errors; use unique paths on retry. Retain profiler traces locally. Following replay, review stochastic validation/inference policy, independent RNG streams and sampled soft reset before requesting P2b closure/P2c authorization. P2c/P2d and P3 remain gated.
