# P2b W2 — BPTT scaling and paired threshold-noise timings

2026-12-11. L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; run HEAD 28b526e56b295bf4279669b8360686780068ec19; harness SHA256 44851dabc2a74f62c2dd79f2042907301f99b0b2139177db0b36939db723bd6c.
Original report hashes:
- rsnn_p2b_w2_cpu.json: bbb7bfe4314c61a1ffca1dfe4df9ff552d89a7f479b1f0a246364f0f7eb6dcc5
- rsnn_p2b_w2_cuda.json: e372ef5480fb3eebe6a39025464837d3523b8de8f7cbc9e07d2270e5a1a17ef8

Both COMPLETE, zero errors, same WSL/Python/PyTorch environment as W1. BPTT only, FP64, B=16,T=256,H=12,I=24,C=6, 8-bit, seed 42, 2 threads, 3 warmups/arm, 10 paired measured trials/device. Input SHA256 2a6d5a26e03b5fe34bbe0d7742ca6eb8a25076dcd70592d01279e3551898089c; labels and all initial weight hashes match across devices. W1 and W2 are different fixtures (weights also regenerated after inputs); scaling comparison is descriptive, not isolated batch/sequence scaling. No profiles, real data or production edits.

## Reproduced observations

All 24 forward cases/device match nominal-reset oracle; all spikes match sampled-reset oracle; 20/24 voltages match sampled reset, four noisy soft-reset cases differ by .125. Copy cases reproduce loss of noise, RNG effects and spike differences under injected thresholds, while all weights match. These small oracle fixtures are unchanged from W1, not additional independent noise samples. All 20 paired training losses exactly 5.231084895293078, all gradients finite, both first-pair snapshots exact within device (gradients, weights, optimizer state, trace hashes). CPU RNG after update differs between arms for all 20 pairs; no full-training equivalence claim.

## Timings

Milliseconds, median of ten measured updates per arm. Paired difference = zero minus disabled; positive favours disabled. Phase medians not additive to median total.

| Device | Arm | Forward | Loss/backward | Adamax | Total | Total min..max |
|---|---|---:|---:|---:|---:|---|
| CPU | zero | 56.070 | 44.247 | .321 | 100.775 | 95.102..113.067 |
| CPU | disabled | 46.306 | 41.947 | .312 | 89.322 | 81.879..152.342 |
| CUDA | zero | 398.017 | 232.196 | .626 | 625.640 | 498.479..757.595 |
| CUDA | disabled | 365.590 | 211.531 | .616 | 577.779 | 542.610..640.128 |

| Device | Paired total median | Range | Positive pairs | Paired forward median | Positive forward pairs | Paired loss/backward median |
|---|---:|---|---:|---:|---:|---:|
| CPU | +12.854 | -55.961..28.275 | 9/10 | +11.110 | 8/10 | +1.449 |
| CUDA | +46.004 | -57.794..191.780 | 6/10 | +35.096 | 6/10 | +19.022 |

Reduction from arm medians 11.36% CPU, 7.65% CUDA, not accepted speedup estimates. Backward difference despite equal within-device snapshots suggests measurement variability and/or indirect effects. First CPU warmup 2.013 s, CUDA 1.083 s; exclude warmups. W2/W1 total median ratios zero 4.41 CPU,4.07 CUDA; disabled 4.56 CPU,3.60 CUDA, versus 16x sample-timesteps. GPU/CPU W2 total ratio 6.21 zero,6.47 disabled. Disabled throughput 179.1 vs 27.7 samples/s (synthetic). Suggests substantial temporal dispatch overhead; cannot identify cause without profile or infer workstation/full-epoch results. Do not rank devices universally.

All 20 measured CUDA arms have identical pre-update allocation 17.00684 MiB and peak allocated 21.56201 MiB. No growing live allocation in W2 BPTT. This is not a bound on total process VRAM or evidence that e-prop is safe to scale. A25 still open.

## A27 cross-device gradients

First zero arm snapshot, CPU reference denominator for relative L2; disabled arm identical within each device. Output and hidden spikes hashes equal, both membrane traces differ in hash, loss exact. Numerical gradients:

| Matrix | Max absolute difference | Relative L2 (%) | Entries abs diff >1e-10 |
|---|---:|---:|---:|
| Input-hidden | 4.752174792e-4 | .00382251034 | 288 |
| Hidden-hidden | 2.449667618e-4 | .00290617292 | 102 |
| Hidden-output | 1.439509073e-5 | .00009496307 | 16 |

No sign differences. Master weights max abs differences 4.122e-12,5.408e-10,2.573e-10 respectively; effective weight differences <=1.111e-16. W1 relative L2 2.034%,1.490%,negligible, respectively. W2 confirms discrepancy beyond roundoff but smaller relative magnitude; different fixtures preclude inference that increasing workload cures it. Readout gradient now also differs. Need actual trace values and first divergence analysis in P2c; near-zero sign-decay hypothesis not proved. Do not loosen tolerances or claim long-run equivalence.

## Next steps within P2b

W3 BPTT only, B=16,T=1024, otherwise same, CPU then CUDA. W2 separate operation profile CPU/CUDA with --profile --warmup 1 --repeats 1 (the preliminary timing pair is not an accepted timing sample). Profiling calls the existing harness and exports two Chrome traces/device; keep traces locally unless requested, upload JSON summaries first, use unused paths. W3 is a sequence-length scaling diagnostic; same batch but regenerated fixture, not exact fixed-weight scaling. No large e-prop workload until P2d. Commands:
```bash
git pull --ff-only
for dev in cpu cuda:0; do
  tag=${dev%%:*}
  poetry run python scripts/research/rsnn_noise_probe.py --device "$dev" --mode bptt --batch 16 --steps 1024 --output "/tmp/rsnn_p2b_w3_${tag}.json" || break
done
for dev in cpu cuda:0; do
  tag=${dev%%:*}
  poetry run python scripts/research/rsnn_noise_probe.py --device "$dev" --mode bptt --batch 16 --steps 256 --warmup 1 --repeats 1 --profile --output "/tmp/rsnn_p2b_profile_w2_${tag}.json" || break
done
```
Profile results are descriptive (one profiled update/arm after warmup); report operator call counts and CPU self/total versus device time separately, no sum of nested totals. Profile memory/shape collection disabled. No speedup claim from profiled runtime.

P2b closure still requires actual selected-model/reload path, uninstrumented noisy two-layer sampling/replay and distribution/correlation checks, explicit RNG and inference semantics, sampled reset approval. Preserve S01 per-layer/per-timestep scalar, shared across batch and neurons; distinguish sampling convention from statistical autocorrelation. Candidate RNG streams must preserve intended noise sharing, include train vs validation isolation and serializable states; historical seed equivalence not promised. Nonpositive Gaussian tails and realized-threshold surrogate policy remain P2d/P3 decisions. No production correction or R1 approval.
