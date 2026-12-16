# P5c — Shared local eligibility coefficient

Authorized after P5b validation; R1 frozen at e49821cb75b5a862a5d229a7efc80fb40e5a36eb. Immediate accepted production baseline P5b 6c10b5ca429bbc4906f4d33bda6adfb219fe2e59. Candidate production commit 42b4b41e5a2559f50adaa784894d04366c526050. [Prior evidence audit and latest P5b gate](rsnn_performance_p5ab_evidence_audit.md).

## Change

Only utils/train_snn.py, grads_batch. The receiver-specific membrane eligibility coefficient depends on previous spike, previous surrogate (if autapses), effective recurrent diagonal, beta and reset, not the presynaptic family. Compute it once per timestep when either hidden weight family is active and the receiver-specific path is used. Retain the scalar beta in the extended soft/no-autapse path, preserve the original multiplication and unsqueeze ordering in the hard-reset/no-autapse path, and the original autaptic expression and unsqueeze. Apply the same coefficient to both families independently. Factorized recurrence unchanged; clamp gate still multiplies the full recurrence after adding the direct term. No change to eligibility filter, score, loss, optimizer, RNG, quantization, trainability, monitoring, artifacts, public API or BPTT. Output-only training does not construct hidden eligibility coefficients. Avoid holding redundant copies of the coefficient; no claimed peak or timing gain without measurements. New local name local_coefficient denotes the shared scalar or receiver-specific broadcast tensor. No broad renaming.

## Validation

Use the already independently derived scalar/finite-sum local e-prop and autapse oracles (test_corrected_eprop.py, test_rsnn_autapses.py), unchanged. No new tests added, expected full suite 1717 with CUDA. Independent exports of R1, P5b and candidate, all tracked source blobs verified before workers run, all three cumulative changed production module hashes recorded and rechecked at end (neuron_models.py, snn.py, train_snn.py); approved P4/P5a controller/helper files unchanged. Clean HEAD must be equivalent to P5c production pin plus approved documentation and new harness files. W1 targeted e-prop cases only, 8 per device (FP32/64, factorized and extended, noisy clamp/autaptic, frozen feedback, partial batch, late supervision). Compare all recorded science and full captures to both predecessors, exact; 16 three-revision configurations, 32 exact pair comparisons, 144 native updates across all arms. Existing independent tests also cover both hard and soft autaptic, clamp, frozen targets and both quantization/precision variants. No new arithmetic tolerance.

W2 CUDA Bellec/Frenkel, original audited training-only H12/B128/T3700 FP32 8-bit anchor. Compare contemporaneous P5b vs P5c only: one captured diagnostic, one warmup, three paired fresh timings per mode and revision (20 updates, 12 measured); explicit baseline P5b in report keys. Exact captured and final scientific comparisons, paired AB/BA/AB, serial training; no timing R1 again. Practical 5% median paired runtime reduction / >=2 of 3 faster / <=10% range / no material regression gates unchanged. Measure memory too; no presumed improvement. CPU confirmation deferred until screen review; if justified, one targeted mode, three five-update timing blocks per revision plus diagnostic/warmup, conditional full 1717 tests. Do not retry until favorable, pool sessions or waive failed gates. If no clear benefit, review retention as simplification or discard separately. Preserve every attempt and stop for review before P5d.

## Local execution

```bash
git pull --ff-only
bash scripts/research/run_rsnn_p5c_jacobian_validation.sh \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

Optional targeted follow-up after review: --mode bellec or frenkel and --repeats 5. Conditional CPU confirmation after review: --cpu-confirm PATH_TO_SCREEN_COMPARISON_JSON (defaults to mode with largest screening reduction, can select explicitly); full suite only on passed CPU gate. Permanent evidence results/rsnn_performance/p5/p5c_jacobian/run_* with raw captures, timing blocks, JSON, JUnit, logs, status, ZIP and SHA256 adjacent. Disposable exports and real training fixture outside archive. No real held-out use, new dependency or reference promotion. Local syntax/runtime and GPU validation pending; code inspected via repository connector, not executed as a full local checkout. P5d–e and streaming separately gated.
