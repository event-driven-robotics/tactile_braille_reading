# P5e.1 — Same-forward mathematical weight reuse

**Authorized 2026-12-16; candidate implemented, local validation pending.** R1 frozen at e49821cb75b5a862a5d229a7efc80fb40e5a36eb; accepted P5d production predecessor 9e2961f1f86d21d337484a7c7b495a4bd90a561a. P5e.1 production pin b9f5068dbe5c80b2faf5978c58590e772ede63f4 (atomic utils/snn.py and utils/train_snn.py commit). [P5d closure](rsnn_performance_p5d_protocol.md), [P5 plan](rsnn_performance_p5_plan.md).

## Scope and invariants

Forward already evaluates the three mathematical weights; native quantized manual training used to quantize all three again before grads_batch. The candidate adds an optional private keyword-only _eprop_weight_sink to run_snn. Native manual training creates a fresh empty list per batch, passes it only in e-prop, and consumes its one tuple after successful forward/finite checks. The forward supplies the actual mathematical tensors, no clones or re-quantization, no persistent cache, no state in params/layers/artifacts/debug dictionary. Nonempty destination, BPTT or autograd-enabled use rejected; missing or duplicate handoff fails closed. Pop the tuple, delete three mathematical local references immediately after grads_batch, before optimizer update; fresh destination next batch. Keep the unquantized master identity and grad_targets=None, normalized quantized settings still target original floating masters. Retain the pre-mask recurrent mathematical tensor for autapses, frozen feedback, all gradient-family rules and same-forward thresholds. No change to quantizer (binary tie, zero-inclusive rounding, FP64 working arithmetic, 1–64 bits), recurrence, eligibility, optimizer, RNG, losses, finite checks, debug snapshots, BPTT STE or two-return public interface. The private keyword extends the callable signature; callers/mocks that wrap native training forwards must forward it. Ordinary evaluation and public calls omit it. Input-copy expansion unchanged, including the second tile if copies>1; P5e.2 separate.

Quantized forward/manual path logically calls quantize_weight three rather than six times per batch. This excludes optional telemetry, debug, evaluation or artifact quantization. No measured acceleration or memory improvement claimed; keeping small mathematical proxies alive through manual gradient can affect memory lifetime. At W2 H12/I24/C6 FP32 the three results total 2016 bytes; H450 864000 bytes. Do not equate result tensor size with peak or cumulative traffic.

## Exact-first validation budget

New independent targeted suite: 50 expected CPU/CUDA cases:
- 32 direct handoff tests across FP32/64, None/binary/8/64 bits, autapses on/off; scalar grid oracle, actual forward quantizer return identity and count, same master objects deliberately mutated across two forwards, debug clone values and two-return extended history equivalence.
- 16 native Bellec/Frenkel tests across four bit policies and CPU/CUDA. Two updates on seven synthetic samples with tail batch; frozen recurrent/output/input cases. Assert exactly three forward quantization helper calls, reject training requantization before optimizer, actual gradient mathematical tensor identity and independent grid values, correct master target/optimizer membership and frozen gradients. Weak references must show quantized proxy release before Adamax; test-only controlled master changes after first real optimizer step make the next forward sensitive to stale proxies. This injected fixture is not a scientific benchmark; independent W1 runs use unmodified updates.
- 2 guard/STE tests: reject autograd/BPTT/nonempty sinks, no handoff on invalid input, ordinary BPTT backward to masters.

W1: 14 configurations per CPU/CUDA (28 three-revision configurations; 56 exact pairs), each three native updates. All eight inherited e-prop cases, including FP32/64, unquantized/binary/8-bit, noisy autapses/clamp, hard/soft reset, factorized and extended, late loss/partial batches; four additional 64-bit frozen-input, frozen-output, output-only and unquantized autaptic cases; two BPTT controls. Requested histories on two autaptic cases, ordinary no-history otherwise. Separate verified Git exports of R1, P5d and P5e.1; accepted helper files unmodified. Exact same-device captured forward/gradients/optimizer/master/RNG/metric records; no tolerance relaxation. No timing if science fails.

W2: one captured CUDA Frenkel pair (P5d and P5e.1; audited B128/T3700/H12 FP32 8-bit original training batch) after W1. No warmup, measured repetitions, timing campaign, larger network or CPU timing control. Captured times/peaks are diagnostic artifacts only, not performance conclusions. No held-out rasterization/evaluation. Full W0 only after successful targeted and exact W1/W2: 1883 expected tests (1833 inherited +50 new), zero failures/errors/skips, clean unchanged source. All gates require local evidence review before acceptance. No extra P5d runs.

## Local execution

```bash
cd ~/code/tactile_braille_reading
git pull --ff-only
bash scripts/research/run_rsnn_p5e1_weight_validation.sh \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

Permanent evidence: results/rsnn_performance/p5/p5e1_weights/run_*; preflight, raw per-arm scientific records and environment attestations, comparison.json, targeted/full JUnit XML, logs, report.md, exit status, adjacent ZIP and SHA256. Source/production and lock hashes checked, accepted helper identities retained, start/end clean checkout. Disposable exports and real batch file outside archive. No raw dataset committed; no new dependencies, remote jobs, merge, R1 promotion, P5e.2, streaming, HPO or early-stopping changes. Code statically reviewed via repository connector; local syntax/runtime and GPU validation pending. No timing campaign requested; performance non-regression not independently established for this candidate.
