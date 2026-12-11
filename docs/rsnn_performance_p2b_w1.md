# P2b W1 — paired legacy noise/copy/RNG measurements

2026-12-11. L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; run HEAD 95b4e3ee75f6b6a90a54bf8ada067ca53571805a; harness SHA256 44851dabc2a74f62c2dd79f2042907301f99b0b2139177db0b36939db723bd6c.
Original report hashes:
- rsnn_p2b_w1_cpu.json: f7cd7bd09c8ce112981e949644d956fea958a7310fb1a141e0f324ff5ae2b689
- rsnn_p2b_w1_cuda.json: a2dc23f48d076c89ddf9eca0d20315de626c03172837fc929a26de27d685cbfd

Both COMPLETE, zero errors. WSL environment matches P2a (Python 3.11.15, torch 2.13.0+cu130, RTX A500 4 GiB). FP64, B=4,T=64,H=12,I=24,C=6, 8-bit, seed 42, 2 threads, 3 warmups/arm, 10 paired measured trials/mode/device. Shared fixture hashes identical across devices (input 2144b034f410b3884029b150f2bb687f11372b84b0e5b9ecab60824125430cc0); labels and all initial weight hashes also equal. No profiles, real data or production modifications. Raw evidence retained locally.

## A01/A02/A06/A11

- All 24 forward cases per device match nominal reset oracle exactly. All 24 spike traces also match sampled-reset oracle; 20/24 voltage traces match it. Four noisy soft-reset cases/device (FF/recurrent, BPTT/e-prop threshold paths) differ in membrane by max .125. At t0 v=1.375, realized theta=1.25, nominal=1.5: post-reset L0 -.125 vs candidate +.125. Feedforward pre-reset trajectories L0 [1.375,.3125,1.90625,.328125], candidate [1.375,.4375,1.96875,.296875]. Recommend S02 sampled reset, pending final approval. No evidence yet of a changed emitted spike in this reset fixture; additional discriminating test needed.
- Each four-step layer call: None 0 draws, 0% and 10% four scalar CPU draws, mean 1.5, std 0 or .15 respectively. Zero samples exactly 1.5. Nonzero draws recorded but replaced by injected sequence for dynamics. Same seed reset for each case; repeated samples are not independent statistical observations. Confirms scalar sharing across neurons/batch and sampling per timestep in these cases. No two-layer uninstrumented noisy run or empirical distribution/cross-layer correlation test yet.
- CPU RNG final hashes and next shuffle/uniform values differ for None versus 0/10; 0 and 10 match. First next shuffle indices None [6,3,0,7,10], enabled [6,9,2,5,0]. CUDA RNG unchanged in layer forward. Every one of 60 paired training comparisons also has differing CPU RNG after update. Skipping zero noise is numerically redundant on fixed batches but changes historical seeded trajectories unless other RNG streams are isolated or replayed.
- All three copied weight hashes equal, all configurations and both devices. Copy consumes CPU RNG for CPU, CUDA RNG for CUDA (CPU unchanged). Copy loses noise std 0 or .15 to None. For 10%, injected thresholds [1.25,1.75,1.25,1.75] original spikes [1,0,1,0], copied [0,1,0,1] in both layer types, both devices, both neurons and samples. Confirms observable forward mismatch despite identical weights. None/0 copy traces equal in fixture; still RNG side effects. One copy time per config (CPU .115–.272 ms, CUDA 1.004–1.467 ms); no reliable performance estimate. Actual selected-model/checkpoint path still pending.
- All six first-pair zero-vs-None snapshots exact within device, incl traces/output hashes, gradients, master/effective weights, optimizer state and loss. All 60 paired losses equal, all measured gradients finite. Not a multibatch or actual training replay.

## Timing

Milliseconds, median of ten trials per arm. Paired difference = zero minus None, median of ten differences, not difference of medians. Positive means disabled faster. Count positive total differences in parentheses.

| Device/mode | Forward zero/None | Total zero/None | Paired total difference | Paired forward difference |
|---|---:|---:|---:|---:|
| CPU BPTT | 13.287 / 10.647 | 22.846 / 19.572 | +2.047 (6/10) | +2.278 (9/10) |
| CPU Bellec | 11.500 / 16.286 | 24.485 / 34.943 | -5.984 (3/10) | -4.137 (4/10) |
| CPU Frenkel | 9.911 / 8.239 | 20.967 / 20.314 | +2.281 (7/10) | +1.588 (7/10) |
| CUDA BPTT | 95.565 / 86.273 | 153.587 / 160.693 | +12.344 (6/10) | -1.921 (5/10) |
| CUDA Bellec | 52.934 / 49.514 | 110.559 / 106.216 | +6.981 (7/10) | +.774 (6/10) |
| CUDA Frenkel | 58.764 / 54.629 | 107.840 / 105.845 | +3.338 (6/10) | -1.300 (5/10) |

Example CUDA BPTT paired totals range -86.096 to +44.289 ms; CPU Bellec disabled unexpectedly slower. W1 insufficient for accepted speed estimates. Fresh models/optimizer on each trial, GC/cache clearing outside timings; GPU e-prop live allocations increasing (below) violate constant baseline memory assumption. BPTT W2 can proceed separately. No algorithm ranking.

## New evidence and follow-up

A25 extension: CUDA memory_allocated BEFORE update increases monotonically in chronological e-prop trial order despite fresh objects, gc.collect and empty_cache. Bellec measured arms 28.51 to 67.16 MiB (about 2.03 MiB per arm); Frenkel 76.52 to 99.73 MiB (about 1.22 MiB per arm). BPTT remains 16.30 MiB. This is live allocation, not merely caching/reservation. Hypothesis: graph references/cycles through manually assigned differentiable .grad fields; not proof of cause or leak in normal training, which clears/reuses gradients. Need isolated P2d compare explicit grad=None after each trial (outside timing), no_grad manual computation, process isolation, repeated ordinary training updates with frozen/trainable permutations. Do not scale e-prop W2/W3 until clarified. Preserve original evidence.

A27 (new, cross-device BPTT sensitivity): same initial tensors and loss 1.6524931455023553, exact output and hidden-spike hashes; membrane hashes differ. Max absolute CPU/CUDA gradient differences (input, recurrent, output) .008267864657, .004082513404, 3.33e-16; relative L2 vs CPU 2.034%, 1.490%, 6.52e-14%. 171 input and 22 recurrent components exceed 1e-10, no sign differences. First Adamax master max deviations 5.86e-7,1.15e-9,5.55e-17; quantized effective weights differ only roundoff <=1.12e-16. Both e-prop modes gradients agree to max 1.14e-13, master <=5.56e-17; hidden spikes hash exact, membrane/probability hashes differ. Plausible BPTT cause: linear sign-decay zero-crossing sensitivity or floating-point cancellation in recurrent arithmetic, not established by hashes. Investigate actual traces, near-zero states, local derivatives, clamp/threshold masks and exponential vs linear in P2c; distinguish numerical tolerance from mathematical bug. Do not loosen tolerances based on this observed discrepancy. No cross-device gold standard.

## Next run within approved P2b

W2 BPTT only on both devices, B=16,T=256,H=12, otherwise unchanged; separate optional W2 CPU/CUDA profiles (same command with --profile and unique output; trace files local, summary in JSON). For W2 initial use:
```bash
git pull --ff-only
poetry run python scripts/research/rsnn_noise_probe.py --device cpu --mode bptt --batch 16 --steps 256 --output /tmp/rsnn_p2b_w2_cpu.json
poetry run python scripts/research/rsnn_noise_probe.py --device cuda:0 --mode bptt --batch 16 --steps 256 --output /tmp/rsnn_p2b_w2_cuda.json
```
Keep original W1 reports. W3 and e-prop scaling deferred. P2b still open; RNG policy, sampled reset approval, actual selected-model path and noise sampling verification remain outstanding. Proposed independent RNG streams for data order, initialization, threshold noise and tie-breaking; copies must be RNG-neutral and preserve noise policy, but no production implementation yet.
