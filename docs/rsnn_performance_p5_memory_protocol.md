# P5.0 — Phase-resolved Bellec/Frenkel memory attribution

**Approved 2026-12-16:** diagnostic harness and resource-efficient screening methodology only. No P5a or other production optimization until the user reviews these results. R1 remains the immutable source `e49821cb75b5a862a5d229a7efc80fb40e5a36eb`. The P4 measured checkout/harness `aa4cbb11cb7cfc467fd8dd9bcf717bde40286c4c` is reused unchanged. See [R1 baseline](rsnn_performance_p4_results.md) and [P5 plan](rsnn_performance_p5_plan.md).

## Question and testable hypotheses

W2 recorded equal whole-run allocated peaks of 224017920 bytes (213.64 MiB), even though R1 Bellec allocates extra filtered eligibility arrays. For hard reset, all hidden weights trainable, autapses off and FP32, both modes have pre[0] of shape B×H×I and pre[1] of shape B×H×H. Bellec adds filtered arrays with those same shapes; Frenkel does not. This predicts a difference of 4*B*H*(I+H) bytes in persistent hidden eligibility, not necessarily in whole-run or gradient-phase peak. Both algorithms also filter emitted spikes for the output update. Common full-length input, activity, membrane, probability histories and temporaries may dominate the peak. The existing baseline cannot identify its phase.

| Workload | Mode | B / T / I / H / C | Predicted pre bytes | Predicted filtered bytes |
|---|---|---|---:|---:|
| Original W2, audited first128 training rows | Bellec | 128 / 3700 / 24 / 12 / 6 | 221184 | 221184 |
| Same W2 | Frenkel | same | 221184 | 0 |
| Synthetic short sequence | Bellec | 128 / 64 / 24 / 50 / 6 | 1894400 | 1894400 |
| Same synthetic input | Frenkel | same | 1894400 | 0 |

The predicted extra state is 0.2109375 MiB at H12 and 1.806640625 MiB at H50. H50 short sequences are chosen to reduce the common temporal-history footprint while increasing trace size, not to infer long-duration throughput. We do not extrapolate these predictions to a measured H450 peak.

## Minimal execution budget

One clean whole-run control and one disjoint phase diagnostic per case: four of each, eight single-batch native Adamax updates total, CUDA:0 only. No warmup or repeated timing campaign is required for allocator attribution; this is not a speedup experiment. No full regression suite rerun, P4 replay campaign, larger network, soft-reset extension or profiler session upfront. Those are follow-up options only if the initial evidence is ambiguous. The identical scientific source is verified against frozen R1 and the accepted P4 harness before and after the campaign, with a clean branch and a strict documentation/new-harness diff allowlist. The start/end stable environment is also checked; GPU utilization is recorded but not required identical. No dependency changes, no held-out evaluation or rasterization. The real-batch loader validates the exact trusted source, ordered membership, input and label hashes and prepares only the first128 training rows. Both synthetic modes share identical generated input and initial masters.

All configurations use the accepted P4 W2 settings: FP32, 8-bit, seed42, hard reset, no clamp/filtering/noise/autapses, refractory3, gamma15, threshold1, dt1 ms, tau60 ms, LR .07944159, three trainable matrices. H50/T64 uses the same conventions with synthetic data and zero loader workers; original W2 retains native workers. Exact case settings are saved in the workload manifest.

## Instrumentation and scientific checks

- Clean control calls the unchanged P4 native training helper without diagnostic hooks and retains its whole-run peak allocated/reserved bytes.
- Diagnostic executes the same native training helper, temporarily wrapping only run_snn and grads_batch in the research process. Synchronize before resetting peak counters and at phase exit. Record live allocated/reserved bytes at entry and exit, absolute phase peak, and peak minus entry. Forward and gradient scopes are disjoint, not nested; no peak reset inside either. The diagnostic's post-last-reset allocator counters are explicitly NOT a whole-training peak. Allocated bytes are live allocator allocations, reserved bytes include caching, and phase increments are peak increases, not cumulative traffic.
- Observe actual eligibility allocations at the pinned R1 new_zeros source lines. The temporary method wrapper delegates unchanged to the original operation, records shape/dtype/device/logical/storage bytes without retaining tensor references or materializing frame locals, and is restored after grads_batch. The decorator is unwrapped only for source identification; actual computation calls the original decorated function. Validate count and shape of pre, filtered and other initialization allocations. The recorded allocation counters after the last observed zero allocation precede any later initialization operations, not a complete phase baseline.
- Inventory returned forward and manual-entry tensors with logical bytes and deduplicated storage sizes, including aliased views, and store diagnostic hashes of histories and gradients outside the measured peak boundaries. These inventories describe named tensors, not a complete additive decomposition of the allocator peak. Transient allocations are reflected in phase peak counters but not individually enumerated.
- Compare exact final scientific records (masters, effective weights, selected weights, loss, accuracy, metrics, RNG states) of clean and diagnostic runs. Check matching initial masters/input/labels and exact first-forward history hashes between Bellec/Frenkel within each workload. The modes intentionally have different gradient rules; no equality of their gradients or final weights is required. Intermediate hashes are captured only in the diagnostic, not compared to a separately captured clean history. Any mismatch stops the campaign; do not lower tolerances.
- Interpret the phase peak differences and actual trace allocation sizes together. A lower gradient-phase peak need not lower the full-run peak. If neither measured phase explains the clean peak, report attribution as incomplete (the between-phase/optimizer/other work is not separately reset in this initial probe). Reserved memory is not interchangeable with allocated memory. Do not equate allocator peak to the total of logical tensor sizes.

## Local command and permanent evidence

After pulling the research branch, run from the local checkout:

```bash
bash scripts/research/run_rsnn_p5_memory_validation.sh \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

The runner checks syntax of the new Python harness and uses the existing Poetry environment. No automatic CPU fallback or alternate dataset. All retained evidence goes directly into `results/rsnn_performance/p5/memory/run_YYYYMMDD_HHMMSS_XXXXXX/`: memory.json (incrementally saved), summary.csv, report.md, console and syntax logs, source and environment metadata, exit_status.txt. ZIP and SHA256 sidecar are adjacent. Ordinary failures and handled interrupts attempt report and archive creation; power loss/SIGKILL may prevent packaging. Completed raw records remain. Invalid arguments may fail before directory creation. Prior evidence is untouched; no raw real data in the ZIP.

**Status:** implementation prepared, runtime validation pending user-run CUDA. An isolated CPU PyTorch 2.10 mechanism check confirmed temporary new_zeros wrapping, observation through a no_grad decorator, actual tensor size inspection and restoration. This is not a test of the complete R1 harness or CUDA memory counters. Full repository checkout/runtime unavailable in the assistant environment. Review the new archive before any P5a implementation. The approved screening methodology applies to later separately authorized optimization candidates; no screening run or threshold evaluation in P5.0.


## Accepted results — 2026-12-16

User explicitly accepted P5.0 with caveats and authorized P5a only. Archive `results/rsnn_performance/p5/memory/run_20261216_120628_sECwkd.zip` beside its raw directory; independently reopened, ZIP integrity OK, SHA256 `7cd4864c2684e59b259ce69c0aa78a9fd538a841f0c8a5d2d0a36dbe6a58361b`. Clean measured checkout d95f6cf4e1a8190bd6aeaff78a271f2dfbf7ba22, R1 e49821c unchanged, stable start/end source and environment, exit 0. Four clean/diagnostic scientific comparisons exact, shared initial masters and forward hashes match between modes within each workload. Eight native updates total, no held-out evaluation.

| Workload / mode | Whole peak MiB | Forward peak MiB | Gradient entry MiB | Gradient peak MiB | Additional gradient peak MiB | Hidden eligibility MiB |
|---|---:|---:|---:|---:|---:|---:|
| W2 H12 Bellec | 205.515 | 205.515 | 134.744 | 135.614 | .870 | .422 |
| W2 H12 Frenkel | 205.515 | 205.515 | 134.744 | 135.268 | .524 | .211 |
| Synthetic H50 Bellec | 21.485 | 19.273 | 13.773 | 21.485 | 7.712 | 3.613 |
| Synthetic H50 Frenkel | 19.273 | 19.273 | 13.773 | 18.482 | 4.709 | 1.807 |

Whole/forward peaks equal at H12; gradient peaks smaller. H50 Bellec gradient peak determines whole peak, Frenkel forward peak determines whole peak; Frenkel whole peak 10.3% lower. Measured additional gradient peak reduction 39.7% (H12, 362496 bytes) and 38.9% (H50, 3148800 bytes). Extra persistent Bellec hidden eligibility exactly 221184 / 1894400 bytes, matching 4*B*H*(I+H) in both cases. Both algorithms allocate filtered output spike state; only Bellec allocates hidden filtered eligibility. At H12 named forward tensors occupy about 113.83 MiB distinct storage, not an additive peak decomposition. Temporal history burden scales with T whereas persistent eligibility does not. No additional attribution campaign necessary.

Caveats: H12 peak shifted from 213.64 MiB in P4 to 205.515 MiB in this session for both modes; cause not isolated and not an optimization benefit. Hard reset, FP32, 8-bit, all matrices trainable, autapses off only. H50 short synthetic is not realistic throughput or H450 measurement. Single clean/diagnostic per case is not a timing comparison. Clean final-state agreement does not independently capture intermediate histories in the clean arm. Raw evidence preserved locally, ongoing filesystem presence not verified remotely. P5.0 closed; see [P5a protocol](rsnn_performance_p5a_protocol.md) and [future streaming e-prop opportunity](rsnn_streaming_eprop_research.md).
