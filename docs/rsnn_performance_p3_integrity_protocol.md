# P3 D25/D27 — FP32 and numerical integrity

2026-12-15. User accepted D12–D17/D23 with documented caveats and authorized D25/D27. Acceptance commit d584741; 23 decisions accepted. Immediate accepted predecessor c2b919540a4f41dcf4dbfadd4459457ee7bbf8f8 (subsequent commits before this package documentation only). L0 immutable. No R1, HPO objective or early-stopping redesign.

## Candidate policy

FP32 standard in both training CLI entrypoints, layer constructors, builder and encoded-data loader. Explicit FP64 supported; no implicit narrowing of constructed FP64 models. Programmatic forward/train/eval with explicitly typed models or inputs and no dtype parameter infer that declared tensor dtype; contradictory configured dtype fails. Native FP16/BF16 training and model inference reject, as does CPU/CUDA autocast. Low-level quantizer/reduction utilities remain available for numerical reference experiments; no certification of native narrow-precision models. Quantizer working precision, codebook, STE, Adamax lr/betas/eps, TF32 setting, RNG seed policy and approved scientific equations unchanged. Entrypoints set default scalar dtype to selected model dtype as before; low-level callers retain caller-managed default scalar dtype. No implicit checkpoint dtype conversion; D28 still gates checkpoint inference/warm start.

Precision policy identifier rsnn-fp32-fp64-finite-v1, realized dtype recorded in runtime metadata. Temporal reductions retain native FP32/64 for current lengths; narrow float sums at least FP32, integer sums int64, floating count sums beyond 2^24 steps FP64 (exact binary counts within FP64 capacity). Stable torch softmax uses FP32 or explicit FP64, diagnostics promote narrow floats before score math. No objective, gradient aggregation or reporting-axis correction (D30) here.

## Mandatory integrity checks

All checks apply even if legacy strict_training=False, for both evaluation metrics and all learning modes. Before model use, verify all master matrices including frozen and structurally masked entries (binary quantization can hide NaN). Reject mismatched dtype and simulation grid, empty/malformed input and target shapes, invalid class IDs, nonfinite inputs and forward configuration. Check input/readout projections; in neuron layers check raw pre-clamp membrane, threshold difference, post-reset state and synaptic history so clamping/thresholding cannot conceal overflow. Check all returned histories and required readout activity, shape and dtype. Manual e-prop same-forward eligibility metadata still validated by its accepted math path. Compute per-timestep finite flags on device, synchronize at end of layer, group other finite tensor checks by device; additional work and memory measurable, no attempt to optimize before R1. Some boundary checks deliberately overlap to catch both invalid internal states and custom forward returns.

Before each optimizer update reject missing or nonfinite trainable gradients, nonfinite loss/scores and malformed/nonfinite existing Adamax state/hyperparameters. After update check every master, including frozen, and require complete correctly shaped/dtyped Adamax moments and finite state. Reject a failed update/run, not rollback or recover. Check complete epoch sample count, finite epoch loss/online accuracy, and valid train/selection accuracy when requested. Preserve intentional early-stop behavior, missing validation metrics and legitimately undefined diagnostics (absent classes, e-prop spike-silence/raw regularizers, unavailable fixed-weight evaluation, zero denominator telemetry). No new accuracy imputation or normalization.

Classification and trace evaluators fail closed on exception, missing histories, invalid inputs/targets/scores, wrong shapes and incomplete sample counts. No zero-filled replacement for missing synaptic traces, no numeric partial accuracy in legacy nonstrict mode. Production sequential evaluation loader and random training sampler retained; arbitrary custom samplers that repeat rows while preserving length are not certified. Separate trace replay still not same-forward capture (D31). Data/training/evaluation/requested trace failures in entrypoints write exclusive failed_rep_<zero-based>.json and re-raise, aborting rather than silently skipping a repetition. Failure marker dominates any earlier diagnostic artifacts (no atomic rollback of earlier epochs, optimizer updates, valid classification results or files); precision/config rejection before directory allocation is an explicit exception without marker. Non-grid monitor surfaces FAILED status and flags failed repetition rows. Existing HPO objective/callback and early-stop policy unchanged; other artifact-persistence I/O policy remains D28/D31.

## Implementation crosswalk

- Precision/integrity utility 3b2f057, 2725cbb, 9611b41, 8339128.
- Neuron defaults and dynamics checks d89ad6a; forward and prediction guards 64e35dd, 93f6644.
- Training guards ab35c7b, 34c5da4; fail-closed evaluator 0c545a8, 7e46fa7.
- Data default 096d5be, stable metric reductions/metadata 35abe49, 2819333.
- CLI 31b8e1f/1fcff10, NNI entrypoint 236aa6e/388b97e; monitor cdcddc4/d062a0f. README 060ff62.
- New dedicated tests scripts/tests/test_rsnn_integrity.py fd9de2a/a0fc112/a2e8b58. Existing two mocked evaluator fixtures now supply complete histories (fbc6bf1/f0cca41); original accuracy/fault assertions unchanged, no HPO behavior change.
- Matched native training probe scripts/research/rsnn_p3_integrity_probe.py 77f07ed.

## Prospective acceptance

312 new parametrized cases expected with CUDA (full expected suite 1165 = 853+312):
| Coverage | Cases |
|---|---:|
| FP32 defaults and explicit FP64 |1|
| Native FP16/BF16 training rejected before forward |16|
| Real forward dtype and binary NaN master |8|
| Pre-clamp negative overflow |4|
| Exact long count and stable probability reductions |2|
| Both evaluation metrics, BPTT/e-prop, diagnostics on/off, clean/fault cases |160|
| Trace completeness and finiteness |8|
| Actual builder/training clean and injected boundary faults |96|
| Failure marker and autocast rejection |1|
| Finite activity but overflowing scores |4|
| Actual frozen master evaluation rejection |8|
| Native narrow inference rejected |4|

Actual training faults cover input, frozen master, returned activity, missing/nonfinite gradient, loss/score, post-update frozen master, Adamax state missing/nonfinite and truncated epoch, across all four modes/devices, strict flag false. Injected faults are controlled tests, not evidence of spontaneous failures. Classifier mocks intentionally provide clean complete histories except fault under test; clean controls must retain sample-weighted accuracy. Long-count utility fixture distinguishes 2048 from 2049 exactly, stable promoted softmax reference uses independent NumPy formula (rtol2e-6, atol2e-7 per probability, rtol2e-6/atol2e-5 summed). Existing regression acceptance tolerances unchanged. No runtime execution yet.

Matched benchmark: actual predecessor modules loaded from pinned Git objects and reconnected, including its metric functions; no checkout mutation. W1 B4/T64/H12/I24/C6, quant8, clamp-1/ref3/hard/zero noise, seed42, actual train(), three epochs one batch each, synthetic validation and ForbiddenTest sentinel, worker0, FP32 and FP64, four modes. Eight pairs/device, 48 updates/device. Exact same-dtype predecessor/current hashes and numeric records required for input, full forward/gradient/master/Q/optimizer, loss/accuracy, selected weights, private RNG and non-timing metrics. Across FP32/64 report relative L2/abs gradient/master/code changes and hidden spike mismatches, not exact equivalence or arbitrary tolerance near D09 kink; compare against documented D09 caveat. This is native shuffled training rather than original repeated fixed-order micro-update. Scalar default FP32 for both dtypes in probe, zero noise. Explicit FP64 models remain independently verified.

Optional full duration: use accepted corrected-data prep (source hash, independent P2e coordinates, same ordered train/validation identities), first128 canonical train records, FP32, all four modes, native four-worker DataLoader, one full batch/epoch, no validation/test call, one warmup plus three adjacent measured pairs/device/mode with alternate order. 16 pairs/device, 32 updates/device including warmups. Exact scientific comparisons and global/private RNG, synchronized forward and raw/adjusted native training wall, peak/live memory; host hash/optimizer snapshot instrumentation measured and subtracted from adjusted wall, raw and native epoch/optimization timers retained. Snapshot synchronization and worker overhead are included as documented, adjusted wall not a clean profiler-only measurement. Same data/order/optimizer both arms; no claim of general performance or convergence. All synthetic and real arms 80 updates/device, 160 total excluding tests. No real held-out rasterization/evaluation. If resource limit, explicit reduced repeats or omit real-data argument with documented limitation; no silent fallback. Failure JSON preserved. Checks may significantly increase kernel count and latency; quantify overhead, optimize only after R1.

## WSL execution

```bash
git pull --ff-only
git branch --show-current
git status --short
git ls-tree HEAD scripts/tests/test_rsnn_integrity.py scripts/research/rsnn_p3_integrity_probe.py
mkdir -p results/rsnn_performance/p3/integrity
set -o pipefail
(
    git rev-parse HEAD
    git status --short
    git hash-object utils/rsnn_integrity.py utils/neuron_models.py utils/train_snn.py utils/validate_snn.py utils/snn.py scripts/tests/test_rsnn_integrity.py
    poetry run python -m pytest scripts/tests/test_rsnn_integrity.py -ra -vv
) 2>&1 | tee /tmp/rsnn_p3_integrity_tests.txt
(
    git rev-parse HEAD
    git status --short
    poetry run python -m pytest scripts/tests -ra -q
) 2>&1 | tee /tmp/rsnn_p3_integrity_full_suite.txt
```

Only after both regression commands pass:
```bash
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_p3_integrity_probe.py --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl --device "$dev" --output "/tmp/rsnn_p3_integrity_${tag}.json"
done
zip -j /tmp/rsnn_p3_integrity.zip /tmp/rsnn_p3_integrity_{tests,full_suite}.txt /tmp/rsnn_p3_integrity_{cpu,cuda}.json
cp --update=none /tmp/rsnn_p3_integrity_{tests,full_suite}.txt /tmp/rsnn_p3_integrity_{cpu,cuda}.json /tmp/rsnn_p3_integrity.zip results/rsnn_performance/p3/integrity/
```

Static review only; implementation and all prospective acceptance tests pending user-run WSL. Preserve any error reports; do not lower checks to pass. No R1. Next after acceptance D08/D28–D29 safe persistence and deferred exact continuation, then D26/D30/D31 connectivity/reporting/trace consumers.

## Formal acceptance — 2026-12-15

User explicitly accepted D25/D27 with caveats; 25/31 P3 decisions accepted. Validated commit 179a1830bb94fd6b8dc742c73d58723a0f046719 (import-newline fixes bc04c4f and 179a183); predecessor c2b919540a4f41dcf4dbfadd4459457ee7bbf8f8. Evidence archive rsnn_p3_integrity.zip SHA256 4c8bb64e9ee9dc5450b5e0727b6f93f4fab88bb464eb25de08b271eaeaa16248, retained locally by experimenter. Dedicated 312 passed in 14.25s; full 1165 passed in 48.40s. CPU and CUDA COMPLETE, no errors; exact same-dtype matched scientific records (48 pairs, 160 updates including warmups), including global/private RNG. Harness SHA256 c6d3f4a5312c90ea1b6455484759b6be79a122b8e7c4a5df11a49a6af6a8293e. WSL2 Python 3.11.15, Torch 2.13.0+cu130, NumPy 2.4.6, TF32 false, matmul highest; RTX A500 Laptop GPU 4096 MiB.

| Algorithm | CPU adjusted training median s (old/new) | CUDA adjusted median s (old/new) | CUDA peak MiB (old/new) | CPU/CUDA forward overhead |
|---|---:|---:|---:|---:|
| BPTT linear | 15.607/16.105 | 14.913/17.145 | 403.89/431.29 | 6.3%/28.4% |
| BPTT exponential | 15.203/15.474 | 13.859/15.787 | 306.36/333.76 | 16.4%/26.7% |
| Bellec | 2.328/2.661 | 6.547/7.794 | 180.82/219.06 | 30.3%/41.7% |
| Frenkel | 2.173/2.414 | 6.124/7.581 | 180.82/219.06 | 13.8%/37.9% |

FP32 versus FP64 maximum relative gradient L2 for linear BPTT 13.489% CPU / 13.487% CUDA; 12 differing quantized codes per device at third update, no hidden-spike mismatches in measured comparisons. Other modes maximum gradient relative L2 below 2.0e-6. Consistent with D09 sensitivity, not proof of individual gradient cause. Caveats: FP32/64 not interchangeable trajectories; native FP16/BF16/autocast not certified; adjusted training overhead 1.8–23.8%, CUDA peak allocation +6.8–21.2%, endpoint live allocation unchanged; CPU high-water marks cumulative. Failure aborts rather than rolling back optimizer or artifacts; count-preserving duplicate custom samplers uncertified. Single batch, three measured repetitions, laptop hardware; no convergence or workstation generalization. P5–P7 must profile/fuse/consolidate checks without weakening the 312 fault regressions or same-dtype equivalence. No R1 yet; D08/D28–D29 next. HPO and early stopping remain out of scope.
