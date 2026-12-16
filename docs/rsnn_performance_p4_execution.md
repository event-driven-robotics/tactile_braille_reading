# P4 — Initial local W0–W2 pilot

**Authorized 2026-12-16.** The user approved the P4 scientific specification, exact-first comparison policy and staged methodology, then requested maximum useful information with minimum time and compute. No R1 promotion, optimization, dependency change or remote workstation execution is authorized. The scientific candidate is the immutable P3 commit `e49821cb75b5a862a5d229a7efc80fb40e5a36eb`. The [reference specification](rsnn_performance_p4_reference.md) remains the contract; this document specifies the compact initial measurement budget.

## Run locally

From the repository root, with the existing Poetry environment and the same trusted audited file used for P3:

```bash
git pull --ff-only
bash scripts/research/run_rsnn_p4_reference_validation.sh \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

The runner uses serial CPU and cuda:0 workloads. It does not install dependencies, alter GPU visibility, kill other jobs, check out another branch, or access the real held-out test data. It requires a clean checkout and rejects any difference from the pinned candidate except root/docs Markdown and the two new P4 harness files. The verified-equivalent checkout avoids a duplicate worktree. Start/end identities, harness hashes, local Poetry lock hash (the lock is ignored by this repo), installed package versions, hardware and execution settings are recorded; no environment equivalence is inferred from the source SHA alone. W1/W2 use two PyTorch CPU threads, FP32 default dtype, highest matmul precision and CUDA TF32 disabled; explicit FP64 W1 cases retain their dtype. W0 runs the existing regression suite without changing its assertions. No silent CPU fallback if CUDA is requested but unavailable.

If time is tight, execute separately instead of launching all three stages:

```bash
bash scripts/research/run_rsnn_p4_reference_validation.sh --stage W0
bash scripts/research/run_rsnn_p4_reference_validation.sh --stage W1
bash scripts/research/run_rsnn_p4_reference_validation.sh --stage W2 \
    --device cuda:0 --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

The CPU W2 arm remains an outstanding comparison if it is postponed. W0 runs the full available suite regardless of the W1/W2 device selection; without CUDA it reports CPU_ONLY rather than claiming the original 1636 CUDA-inclusive tests. Each command produces a separate immutable local evidence directory and ZIP. A complete all-device pilot is preferred if resources permit.

## Minimal initial budget

| Workload | Count on CPU + CUDA | What we learn |
|---|---:|---|
| W0 | One full suite, expected 1636 passing tests with CUDA | Revalidate pinned science in the current local environment, without rerunning all historical P3 probes |
| W1 | 14 cases per device, two captured executions each, three native optimizer updates per execution (168 total updates) | Exact replay of inputs, labels, histories, gradients, masters, optimizer states, RNG and metrics under targeted combinations |
| W2 | 4 modes × 2 devices × (1 captured diagnostic + 1 warmup + 3 measured) = 40 single-batch native training runs; 24 measured | Coarse bottlenecks, real-duration timing and memory, exact final scientific replay |
| W3–W6 | Not run | Scale, longer training, artifacts and concurrency only after review |

W1 uses H12/I24/C6, B4/T64 and both FP32/64 for the four anchor cases (eight cases). Six extra FP32 cases exercise filtered BPTT, binary and unquantized weights, soft/hard reset, clamp, noise, frozen recurrent masters, factorized and extended autaptic e-prop, and late supervision. Selected stress cases use odd T65 and 11 samples in batches of 4/4/3. All arms use three native optimizer updates (three one-batch epochs or one three-batch epoch). Synthetic DataLoader worker count is zero to avoid redundant startup cost; real W2 uses native four workers. The case manifest is generated before execution. The independent scalar/finite-sum mathematical oracle remains the existing W0 tests; W1 is a repeatability check, not an independent derivation or a factorial experiment.

W2 uses the exact audited first128 corrected training rows of G–L, B128/T3700/I24/H12/C6, FP32, 8-bit, seed42, hard reset, clamp None, no filtering/noise/autapses, refractory3, tau=.06 s, dt=.001 s, gamma15, threshold1, LR .07944159, BPTT L1 .0015/L2 .01 and e-prop multipliers (1,1,1). The explicit initial masters use the historical P3 Gaussian fixture (input/readout 1/sqrt(fan-in), recurrent .02/sqrt(H), cast from FP64). This is a new canonical anchor, not an assertion that earlier P3 settings/timings are identical. In particular P3 harnesses used different clamp/reset variants. The source pickle is loaded only after exact SHA-256 verification; ordered train/validation membership is verified from labels, and only the first128 training records are rasterized through the accepted corrected loader subset path. The full 1080-row audit is not repeated. The original source is unchanged; the disposable subset pickle is outside the evidence archive. Real held-out rasterization/evaluation is forbidden; native train receives a test-access sentinel, no validation, no early stop, no end-of-epoch evaluation, legacy metric mode (native online accuracy remains expected). The separate W4 train/validation study remains deferred. No raw real-data raster arrays are saved in the ZIP.

## Measurement and follow-up

Each W2 arm starts with fresh layers and optimizer. The captured diagnostic run records actual full forward hashes, thresholds/refractory/clamp when produced, real batch labels/scores, gradients, masters and Adamax states and synchronized coarse phase timings. W1 also retains values for small histories. The warmup and three measured repetitions do not install snapshot/phase hooks; wall time includes native loader/transfer, model execution, mandatory checks, optimizer and metrics, excludes fixture preparation and model setup. GPU allocator peaks are reset before each measured arm, CPU RSS/HWM are process-level. Final master/effective/selected weight, loss/accuracy, non-timing metrics and RNG records must exactly match the captured arm; full W2 history hashes are captured once, not checked separately in every timing repeat. W1 compares two complete captured histories. Diagnostic phase times include nested hidden/spiking-readout within forward, backward/manual gradient, optimizer, batch/update integrity. They are instrumented, nested and not additive to clean total wall time. The e-prop readout is part of forward rather than a spiking-readout timing. Full profiler traces/kernel counts, detailed transfer/projection breakdown and explicit candidate comparison tooling are deferred until the initial measurements justify them.

Three W2 repeats are an initial pilot, superseding the earlier proposal of at least five upfront for this stage. Report median, raw samples, IQR/min/max, throughput, memory and relative range. A range exceeding 10% of median flags a selective follow-up, not a statistical confidence interval or a speedup test. No global performance claim from n=3. If an arm is noisy or central to a later optimization, run a new five-repeat campaign for that mode/device only:

```bash
bash scripts/research/run_rsnn_p4_reference_validation.sh --stage W2 \
    --device cuda:0 --case bptt_exponential --repeats 5 \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

Keep distinct sessions separate; do not silently pool timing samples from different hardware/environment/contended sessions. For candidate acceptance preapprove matched paired repetitions, tolerances (if any), primary metric, worthwhile gain and resource budget. Exact-first scientific requirements are unchanged.

## Permanent evidence

`results/rsnn_performance/p4/reference/run_YYYYMMDD_HHMMSS_XXXXXX/` contains manifests, environment and source status, W0 JUnit/log, W1 JSON/logs, W2 JSON/logs, timing summary CSV, Markdown report, exit status, and start/end checks. The ZIP and SHA-256 sidecar are adjacent. Per-case and per-repeat JSON is saved incrementally; ordinary nonzero exit or handled interrupt still attempts report/archive creation. Abrupt power loss/SIGKILL may prevent packaging; raw completed records remain. An invalid command-line invocation may fail before a run directory is created. Do not delete prior P3 or failed evidence; raw evidence remains local and is not committed to Git. Review archive contents before sharing. Missing data, source mismatch, numerical failure, OOM or exact replay mismatch must stop rather than trigger an automatic substitution.

**Status:** implementation and protocol committed; local runtime validation pending. No new scientific reference timing measurements yet, no R1 promotion. W0–W2 pilot evidence will be reviewed before authorizing any expansion. The current assistant environment cannot clone the full private repository (DNS restriction), so full runtime verification is the user's local gate.


## Final status — 2026-12-16

Local W0–W2 complete and accepted; R1 frozen and P4 closed. See [results and immutable reference registry](rsnn_performance_p4_results.md). No repeat of this campaign required for closure. Historical instructions above remain for reproduction on an equivalent R1 checkout; future candidate comparison requires a separately approved harness. [P5 plan](rsnn_performance_p5_plan.md) pending review.
