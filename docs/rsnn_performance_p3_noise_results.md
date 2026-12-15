# P3 D01–D04/D10–D11: noisy neuron dynamics validation

2026-12-15. Validation passed; recommend user acceptance of this scoped package. D09 and D18–D22/D24 previously accepted. User-uploaded rsnn_p3_noise.zip directly inspected; ZIP integrity OK, SHA256 980c465fdc08c819b4810ce93d57d0e2028aab8a7d0e0b4510a7dc045f23c216.
Members:
- rsnn_p3_noise_tests.txt d2433c707455bff362007077dbbe2c3d01277058b8904ed797f90c8a0b77cf3f
- rsnn_p3_noise_full_suite.txt c28873f1d92739d64461b904e1591e786ff6cc2e4afff3b953da8573bfe4c97a
- rsnn_p3_noise_cpu.json 5b42f3db6f7c63c524578fadd3f1d62969b827119fe1173496a6eaa4c3906a9e
- rsnn_p3_noise_cuda.json 186ae885acd2d937caa4646f4aa914fcc83b10b0b34372c78e94a05c989e3558

All four reports identify measured HEAD 6b3f1eea4e145a58f72d67c991e3bbf5df5d0253; logs have no short-status output. Neuron blob f6c1954a72e7f3a94804ad365ce906ff639e400b, test blob 5230a7a4dae222ce727a09c9c88b4a21a812d261, harness SHA256 8cb2df8a92f92072433dce2f66d30764a026a0fb207c3d5a25e414f3ecf15508. Both JSON COMPLETE, errors empty. Compared pinned predecessor 2d1ee01882ab26838f116aa036ab75055b4c1d1f to measured HEAD via GitHub: 14 commits ahead, 0 behind, only production diff utils/neuron_models.py; additional test, harness and docs changes. No other learning/data/optimizer implementation change. Python3.11.15, Torch2.13.0+cu130, WSL6.18.40.1, RTX A500 Laptop driver596.86, TF32 false, highest matmul precision.

## Independent tests
162 passed in 10.60s: 142 new noisy dynamics and 20 D09 tests, including CUDA, no skips/failures. Full suite 465 passed in 11.54s (323+142), no skips/failures. No tolerance changes. 64 independent state/tangent subcases, 16 disabled/zero equivalence, 8 actual scalar Gaussian and RNG replay, 40 refractory cases, 8 invalid percentage, 2 integer nominal and 4 explicit nonpositive-threshold emission/reset cases. Verifies D01 percentage and finite nonnegative percentage/std, D02 shared scalar draw per spiking layer/time, D03 no draws for disabled/zero, D04 subtract realized threshold on emitted spike, D10 next R steps blocked with continued integration/state clear, D11 order, clamp and surrogate tangents. No clipping/resampling zero/negative draws. E-prop forward checked, manual noisy eligibility derivative not yet corrected or certified.

## Synthetic learning-path comparisons
48 pairs/device (96 pairs total, 192 optimizer updates), W1 B4/T64/H12/I24/C6, four modes, FP32/64, hard/soft, None/0/10%; FP32 default scalar dtype in both model dtypes. All finite. Independently rechecked stored scientific equality flags against actual snapshots, initial masters and RNG hashes. Per device:
| Noise/reset | Pairs | All scientific fields equal | Post-update RNG equal |
|---|---:|---:|---:|
| None (both resets) |16|16|16|
| 0 (both resets) |16|16|0|
| 10%, hard |8|8|8|
| 10%, soft |8|0|8|

Legacy zero consumes CPU draws (128 per BPTT arm,64 per e-prop arm); corrected zero consumes none, matches None exactly. All positive draws exactly equal across revisions; same count/values/shape/device; CPU state advances as before. CUDA RNG unchanged during measured updates in all arms. All 16 noisy-soft pairs change loss, output, traces, gradient/master/Q/optimizer snapshots and hidden refractory hash; BPTT readout refractory hash also changes. CPU FP32 loss predecessor/current linear1.5774145/1.6076690, exponential1.5923110/1.4423161, Bellec/Frenkel7.5503159/7.1306162. Hidden spikes linear74->76, other modes83->83 (count equality not trace equality). Native manual gradients still legacy; these are finite path/regression checks, not a mathematical noisy e-prop learning oracle. No full seeded trajectory equivalence claimed.

## Real corrected-data batch timing
All data identity and independent raster assertions passed again. Exact audited source hash, 1080 train/validation records, recovered11134 bins and changed1773408 coordinates, no extra floor changes at1ms, ordered memberships and corrected FP32 tensors identical to accepted data evidence. All modes/devices use same first128 canonical training records, input SHA256 c694385e41d76137363fc38493c77f82a25377c6cdd0220d8a9fd80a4e26c642, labels356a6f95de16c1c908c6c2f9f4be5c5e41976243c20d685b37c8dd8404869f27. FP32 T3700, 8bit, zero noise, hard reset. 32 pairs total including 8 warmups (64 updates), all finite; all recorded scientific snapshots exact across revisions and within repeated arms. Corrected RNG before/after exact; predecessor CPU advances, CUDA unchanged. Combined with synthetic:256 updates.

Median synchronized seconds of three measured pairs, excluding warmup:
| Mode/device | Forward before | Forward after | Total before | Total after | Total change |
|---|---:|---:|---:|---:|---:|
| linear CPU |.916152|.791034|15.992936|14.819085|-7.34%|
| exponential CPU |.831003|.687959|13.429098|13.455891|+0.20%|
| Bellec CPU |.504393|.463975|1.661480|1.717789|+3.39%|
| Frenkel CPU |.495180|.428398|1.499266|1.390614|-7.25%|
| linear CUDA |6.504025|6.322407|13.550839|13.311421|-1.77%|
| exponential CUDA |6.261227|5.790715|12.885593|12.378406|-3.94%|
| Bellec CUDA |3.331081|2.969168|7.326771|7.060711|-3.63%|
| Frenkel CUDA |2.984922|3.123187|6.491379|6.705765|+3.30%|

Forward median decreases in 7/8 arms; total median decreases in 5/8. All 3 measured CUDA pairs faster for linear, exponential and Bellec; CPU Frenkel all three faster, CUDA Frenkel two slower and one faster. Linear CPU corrected measured totals14.517/14.819/18.551s vs14.278/15.993/16.203s; thus median change not robust universal speedup. CUDA peak allocated bytes unchanged for every pair: linear423505920 (403.887MiB), exponential321235968 (306.354MiB), Bellec1957009408 (1866.350MiB), Frenkel1161121792 (1107.332MiB). Isolated batch timings, not epochs, three adjacent pairs per arm only; no statistical or cross-machine speedup claim. Eliminating zero-noise draws is a correctness change, not a new optimization stage. No real held-out evaluation or convergence claim.

## Disposition
Recommend accept D01–D04/D10–D11 for validated scope, pending explicit user acceptance. Positive-noise distribution and scalar sampling convention retained; separate streams, copy/selection noise preservation and RNG-neutral cloning still D05–D07. Manual e-prop gradient corrections D12–D17/D23 remain required, especially clamp and realized threshold surrogate. D28 checkpoint gate, D31 trace/export contract, larger batch capacity and prior data/D09 caveats remain. Next D05–D07 after acceptance. No production edit during review, no R1, HPO and early stopping remain deferred.

## User acceptance (2026-12-15)

User explicitly accepted D01–D04 and D10–D11 with documented caveats and authorized D05–D07. Thirteen decisions accepted. Retain the noisy e-prop gradient, checkpoint, trace/export, capacity and prior numerical/data caveats. No R1 promotion.
