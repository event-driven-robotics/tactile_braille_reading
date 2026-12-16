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


## Screen results and retention decision — 2026-12-16

User explicitly approved retaining P5c as a mathematically clearer implementation, not as a demonstrated acceleration. Screen checkout e59915d6e7fbe7cf53a68c185b1941feb0cb2876; production pin 42b4b41e5a2559f50adaa784894d04366c526050. Permanent evidence `results/rsnn_performance/p5/p5c_jacobian/run_20261216_154555_3iQ1C4.zip` beside its raw directory. Archive re-opened: CRC passes, SHA256 `1575abf780ab03c9fc13dc166007d9cb751e6b74ed186bc6ebd7241c8348cb49`. comparison.json SHA256 `e9844c23c197e30b61a1fc0020f2000097b01da3456f2a782c58b97caaa72b2e`; original controller SHA256 `506125404214dc832f2e4f22a72ae32bbd25b09d437f3bf8a03d76603889b607`. Prior raw comparison review: 595/595 independent tests, 16 three-revision W1 cases / 32 exact pairs; two captured W2 exact pairs, 16 exact warmup/measured final replays. Exit 0; disposition INCONCLUSIVE_EXTEND_TARGETED.

| CUDA mode | P5b median s | P5c median s | Median paired reduction | Faster pairs | Ranges P5b/P5c |
|---|---:|---:|---:|---:|---|
| Bellec | 6.90835 | 6.83227 | 0.8158% | 2/3 | 2.85% / 22.43% |
| Frenkel | 5.83201 | 5.75650 | 1.0698% | 2/3 | 1.27% / 9.17% |

Both modes/revisions peak allocated 215498240 bytes (205.515 MiB), reserved 289406976 bytes (276 MiB). Neither meets the 5% practical speed screen; Bellec variability exceeds the 10% flag. No claim of demonstrated speedup or general non-regression. No additional CUDA repetitions requested. Do not pool sessions or change the prior screen disposition.

## Approved bounded confirmation

Controller commit bed23b1 permits only this exact historical report hash to enter the explicitly authorized retention route despite the inconclusive CUDA screen; checks the old controller hash separately, retains exact source/production/helper/lock/environment checks, requires 595 passing targeted tests, all W1 cases and both W2 modes, no observed material paired median runtime regression. The original screen and its controller identity remain immutable; this is a change to the review workflow, not a scientific or performance tolerance. CPU Frenkel only, three paired blocks of five fresh updates per arm (30 measured updates plus two diagnostics and two warmups); no W1 or CUDA repeat. Require exact scientific replay and stable timing with no >5% median paired regression; if passed run the full 1717-test suite once. If noisy or regressing, stop and review, not repeat automatically. The 10% relative-range flag and 5% practical regression threshold remain unchanged. CPU confirmation cannot prove general non-regression. Full suite and CPU results still pending.

```bash
git pull --ff-only
bash scripts/research/run_rsnn_p5c_jacobian_validation.sh \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl \
    --cpu-confirm results/rsnn_performance/p5/p5c_jacobian/run_20261216_154555_3iQ1C4/comparison.json
```

Preserve previous local evidence and new ZIP/sidecar. Continued presence/backup on the user's machine not independently verified. P5d review only, no production implementation before the remaining P5c gate and separate approval.


## Final confirmation — 2026-12-16

Archive `results/rsnn_performance/p5/p5c_jacobian/run_20261216_161309_jiNCFr.zip`, SHA256 `af076b7ea9446521784527560e0eb9bc523694e7d25c0c06c3388744747ae8fa`. ZIP CRC verified, clean start/end checkout d5a764a9d6f93a0a642a7c9c5286666a50af5c03, production candidate 42b4b41 unchanged. Source exports: R1 98, P5b 105, candidate 107 tracked blobs verified by harness. Prior screen report hash matches approved pin. No held-out rasterization/evaluation recorded. Exit 0, COMPLETE / CONFIRMATION_READY_FOR_REVIEW. JUnit 1717/1717, zero failures/errors/skips, 50.13 s console (50.113 s JUnit).

Independent archive inspection: both captured diagnostics match exactly in inputs, labels, config, scientific and capture records. All 17 raw arms per role complete; 32 non-diagnostic records match their respective diagnostic final science exactly. All individual timing samples and block totals recomputed from raw records.

| CPU Frenkel block | P5b s | P5c s | Paired reduction |
|---|---:|---:|---:|
| 1 | 8.988626 | 8.915949 | +0.808548% |
| 2 | 8.904380 | 8.917006 | -0.141796% |
| 3 | 9.173700 | 9.164468 | +0.100644% |

Median paired reduction 0.100644%, 2/3 faster; ranges 2.99624%/2.78702%, no material runtime regression under the practical gate. Process-level CPU HWM/RSS not equivalent to per-arm allocator peaks; no CPU memory-saving claim. Prior CUDA disposition remains inconclusive, with unchanged peak allocated/reserved memory. Latest controller checks source/environment at end but does not serialize separate end snapshots; commit and clean status independently checked from runner logs. Ongoing local backup not verified. Historical failed attempt run_20261216_161211_txxD0Q.zip (previously reviewed SHA256 37d9453e26e817e898bad54d8cfad28c7fec958fa298d01d536aa1a76ed5f95f) used obsolete controller, stopped before training, retained.

**Disposition:** P5c retention approved by user and all remaining validation gates met. Close as code simplification, not a measured acceleration. No additional runs needed. P5c production pin 42b4b41 becomes immediate accepted predecessor for any separately approved P5d work; R1 frozen unchanged. P5d design review only.
