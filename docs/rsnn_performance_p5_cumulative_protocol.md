# Cumulative P5 against frozen R1 — executed and accepted

User approved the cumulative budget on 2026-12-16. No production modification, R1 promotion, merge, naming audit, streaming, P6/P7 or remote job authorized. R1 is e49821cb75b5a862a5d229a7efc80fb40e5a36eb; cumulative P5 is bf71ca9397a97c00e30552bf85658324b04344da. See [R1 contract](rsnn_performance_p4_reference.md), [P5 plan](rsnn_performance_p5_plan.md) and [P5e.2 closure](rsnn_performance_p5e2_protocol.md).

## Local execution

```bash
cd ~/code/tactile_braille_reading
git switch research/rsnn-performance
git pull --ff-only
bash scripts/research/run_rsnn_p5_cumulative_validation.sh --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

Use the existing Poetry environment, CPU and cuda:0, no competing workload if possible. No dependency installation, alternate device fallback, changed dataset, or held-out use. The original accepted P5e.2 final ZIP is used directly from its recorded location if hash, CRC, JUnit, checkout, production, lock and environment agree. Otherwise run the existing 1935-test suite once (no retries). Changed source/test or lock identity stops preflight rather than silently accepting changed science.

## Fixed budget

| Stage | Executions | Updates |
|---|---:|---:|
| W1: 14 P4 cases x 2 devices x 2 revisions, 3 updates each | 56 | 168 |
| W2a: 4 modes x 2 devices x 2 revisions x (1 capture + 1 warmup + 3 measured) | 80 | 80 |
| W2b: 2 e-prop modes x CUDA x 2 revisions x (1 capture + 1 clean memory), 2 updates each | 8 | 16 |
| Total (excluding conditional W0) | 144 | 264 |

The 28 short exact cases and all 10 real-duration capture pairs must pass before any clean measurements. W1 retains FP32/64, binary/8-bit/unquantized, filtered BPTT, reset/clamp/noise/autapses, frozen families, late supervision and partial batch cases. W2a uses P4 canonical B128/T3700/I24/H12/C6, one copy, FP32 8-bit, seed42, hard reset, no clamp/filtering/noise/autapses, refractory3, tau60ms, dt1ms, gamma15, LR .07944159, BPTT L1 .0015/L2 .01 and e-prop multipliers (1,1,1). W2b partitions the same audited first128 train rows into two consecutive B64 batches, two copies (48 features), otherwise identical. Bellec and Frenkel CUDA only. Width-aware construction uses accepted P5e.2 fixture helper. No extra multi-copy W1 matrix or independent P5d/e timing runs.

Export both revisions separately and verify every tracked blob before overlaying the approved measurement helpers. Check import roots, all exported file hashes before/after, production and helper hashes per worker, clean start/end branch, lock, stable package/hardware/precision/thread settings, source/input/label/split/preprocessing identity. No raw dataset in archive. Same-device/dtype exact exposed forward histories, scores/loss, gradients, optimizer/master/RNG/metric records; no tolerance relaxation. Internal eligibility arrays are not independently materialized by the P4 capture helper; existing oracle coverage remains binding. Clean runs use capture=False and compare exact final science to both captured controls and each other; no claim to inspect every intermediate of clean runs.

W2a clean timings use serial fresh processes, one separate session warmup per revision and alternating AB/BA ordering across three measured pairs, balanced across arms. This is not in-process steady-state warmup. Native training includes loader, transfer, forward/backward or manual gradient, mandatory checks and optimizer; excludes model/fixture setup. W2b one clean pair per algorithm, no additional timing campaign. GPU utilization snapshots do not establish exclusive occupancy.

## Review criteria and evidence

Median paired runtime reduction >=5% and >=2/3 faster pairs is an improvement screen; >5% deterioration or >10% relative range requires review. CUDA memory screen uses maximum clean allocated peaks (three per W2a revision; one per W2b revision), >=5% reduction or >5% increase flags. CPU RSS/HWM are descriptive process metrics, not total worker memory or live tensors. Reserved bytes are allocator cache. No statistical significance claim, automatic rerun or automatic acceptance; any scientific mismatch or incomplete arm fails the execution gate. Prior individual caveats preserved. No general H50/H450, other input copy counts, convergence, full-dataset or cross-device equivalence claim.

Outputs: unique results/rsnn_performance/p5/cumulative/run_* with report.md, comparison.json, regression.json, full.xml, summary.csv, figures (runtime, paired speedup, variability, one/two-copy CUDA memory), raw per-worker records/logs, source/environment and exit status; adjacent ZIP and SHA256 sidecar. Failure paths attempt to retain partial records and package them; hard kill/power failure may prevent packaging. No automatic cleanup of evidence. Review returned archive before cumulative closure.

Executed 2026-12-16; accepted and closed 2026-12-17. See [closure and evidence register](rsnn_performance_p5_closure.md). The commands above are historical reproduction instructions, not authorization to rerun.


## Formal cumulative P5 closure — 2026-12-17

User accepted the cumulative assessment with all documented caveats. [Evidence register](rsnn_performance_p5_closure.md) and [post-P5 review](rsnn_post_p5_work_packages.md). 144 executions, 264 updates, 72 exact matched pairs, 1935 verified regression records; scoped CUDA BPTT and two-copy CUDA e-prop memory improvements. No additional experiments or P6 implementation; R1 and P5 pins unchanged. Historical status descriptions above are retained as chronological records.
