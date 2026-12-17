# P4 closure — R1 scientific reference and initial performance baseline

**Accepted and frozen 2026-12-16.** The user explicitly accepted W0–W2 and the initial performance baseline with its documented caveats, approved R1 and closed P4. This approval authorizes planning P5 for review, not implementing or benchmarking optimizations. R1 is the immutable scientific source revision, not the current research branch or a trained model.

## Reference registry

| Item | Immutable identity |
|---|---|
| L0 historical source (known discrepancies) | `608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7` |
| **R1 approved scientific source** | `e49821cb75b5a862a5d229a7efc80fb40e5a36eb` |
| R1 Git tree | `b25cd1f9736ec97173d946cb5895620a82ec8897` |
| Measured equivalent clean checkout / P4 harness | `aa4cbb11cb7cfc467fd8dd9bcf717bde40286c4c` |
| Accepted scientific specification | [P4 reference specification](rsnn_performance_p4_reference.md) |
| Initial measurement method | [P4 execution protocol](rsnn_performance_p4_execution.md) |
| Prior accepted decisions | [P3 closure](rsnn_performance_p3_closure.md) and [model conventions](rsnn_model_conventions.md) |

The measured checkout differs from the scientific source only by documentation and two P4 research harness files. The archive's start/end identity and environment (excluding dynamic GPU utilization) are equal, and both working-tree records are clean. The SHA, rather than a mutable branch name, is authoritative. No production code, existing tests or dependency changes are part of promotion. A convenience Git tag is optional; the current connector cannot create tags, so the registry pins the exact immutable SHA. Never move a reference to a new source under the same name; if a new scientific defect invalidates the reference, suspend affected comparisons and obtain approval for R2 after correction.

## Evidence verification

Permanent local archive: `results/rsnn_performance/p4/reference/run_20261216_113230_0MV8Dg.zip` beside its raw run directory and SHA256 sidecar. Uploaded archive independently reopened during closure: ZIP member integrity passed, SHA256 `cff8a676ad535463cc8ce73fa041bcfe44a28b4aa242c8b91951dbcc1d1b68f9`; exit status 0. No local original has been moved, deleted, recompressed or overwritten. Keep prior P2/P3 and failed evidence. Continued presence on the experimenter's machine must be verified locally; this is not an independent backup.

| Gate | Accepted evidence |
|---|---|
| W0 | 1636/1636 passed, 50.99 s, 0 failures/errors/skips |
| W1 | 14 cases per device, 28/28 exact captured replay comparisons; 168 native updates total |
| W2 | 4 modes per device, 8/8 complete; 8 diagnostic, 8 warmup, 24 measured runs; 32/32 exact final scientific replay comparisons to each mode/device's captured run |
| Data | Ordered training membership and first128 input and label hashes exact on both devices; no real held-out rasterization/evaluation recorded |
| Provenance | Start/end source, harness hashes, lock hash and stable environment verified |

W1 comparison includes actual captured history, per-update gradients, optimizer/master records, scores and RNG. W2 captured full history once per arm, and exact final scientific records for the other four runs per arm; it does not assert intermediate history equality in every uninstrumented timing run. Independent mathematical oracles remain W0 and accepted P3 tests. The archive is a screening baseline, not a proof of convergence or exhaustive configuration coverage.

Harness SHA256:
- `scripts/research/rsnn_p4_reference_probe.py`: `29bc50b33f4af1022b27f232ef81ccf93acc4c75d1ae5903c7acd8c77330277a`
- `scripts/research/run_rsnn_p4_reference_validation.sh`: `64ba750f1be908fdc3089839b4634192960036a8e788b24c8871a7b2a9e53e8e`
- Local Poetry lock (ignored in repo): `0c43b860559367062b1bf283cdc3d70541df21291ed042046283220af41da28c`

Data provenance (SHA256): source `cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02`; train ordered membership `cbd30562ad7b465519c940297b8983b3e881b692fcdc7860ef75e20cbce77b8b`; validation ordered membership `778d5195d405503aafea20cdaee1f31a4a0b42dac9ab188e36094f7ba9f93073`; input `c694385e41d76137363fc38493c77f82a25377c6cdd0220d8a9fd80a4e26c642`; labels `356a6f95de16c1c908c6c2f9f4be5c5e41976243c20d685b37c8dd8404869f27`; preprocessing identifier `31e1dddeec17f77e1a35a1d90c8096081f88e7d6e52431fa9d3214d53084edea`. Split seed42. Full environment, source row IDs and case settings in original manifests/JSON.

## W2 performance results

Intel Core i7-1360P, two PyTorch CPU threads; RTX A500 Laptop GPU, 4 GiB class; WSL2, Python 3.11.15, PyTorch 2.13.0+cu130, NumPy 2.4.6, CUDA build 13.0. Matmul precision highest, CUDA matmul TF32 false (cuDNN TF32 true), deterministic algorithms false. Same-device replay was exact in this environment, not a guarantee of all backend determinism.

Canonical W2 B128/T3700/I24/H12/C6, G–L, FP32 8-bit, seed42, hard reset, clamp None, no filtering/noise/autapses, refractory3, tau=.06 s, dt=.001 s, gamma15, threshold1, LR .07944159; BPTT L1 .0015/L2 .01 and e-prop multipliers (1,1,1). Native training and required checks included; setup/data preparation excluded. Three fresh measured repetitions after separate diagnostic and warmup. Raw values below rounded to 5 decimals for readability; source JSON retains full precision.

| Device | Mode | Measured seconds (execution order) | Median s | Range / median | Samples/s | Peak allocated / reserved GPU MiB |
|---|---|---|---:|---:|---:|---|
| CPU | BPTT linear | 17.26889, 17.04946, 18.96685 | 17.2689 | 11.1% | 7.41 | n/a |
| CPU | BPTT exponential | 14.36163, 15.41559, 14.77985 | 14.7798 | 7.1% | 8.66 | n/a |
| CPU | Bellec | 2.36048, 2.26707, 2.33255 | 2.3325 | 4.0% | 54.88 | n/a |
| CPU | Frenkel | 2.28851, 2.19890, 2.12953 | 2.1989 | 7.2% | 58.21 | n/a |
| CUDA | BPTT linear | 16.67284, 17.14091, 16.40330 | 16.6728 | 4.4% | 7.68 | 398.8 / 450 |
| CUDA | BPTT exponential | 14.45152, 15.82282, 15.05667 | 15.0567 | 9.1% | 8.50 | 301.2 / 352 |
| CUDA | Bellec | 6.83855, 7.24388, 7.63060 | 7.2439 | 10.9% | 17.67 | 213.6 / 284 |
| CUDA | Frenkel | 6.91847, 7.14408, 7.18984 | 7.1441 | 3.8% | 17.92 | 213.6 / 284 |

BPTT CPU/CUDA timing difference is small relative to spread. E-prop CPU is 3.11x (Bellec) and 3.25x (Frenkel) faster than this GPU at H12; no general claim for H50/H450, other hardware, or maximum CPU performance. E-prop peak allocated GPU memory is about 29% below exponential and 46% below linear BPTT here; no extrapolation to autaptic or larger eligibility traces. These are different devices/algorithms, not semantics-preserving optimization ratios.

### Diagnostic phase analysis

One synchronized, instrumented run per arm; seconds, fractions of its own wall time. Hidden and spiking readout are nested in forward and must not be added again. Remaining time includes other work and instrumentation overhead. The numerical integrity fractions in this table do not isolate the in-loop finite checks, which are included in forward.

| Device | Mode | Diagnostic wall s | Forward s (% wall) | Gradient s (% wall) | Hidden within forward s | Spiking readout within forward s |
|---|---|---:|---:|---:|---:|---:|
| CPU | BPTT linear | 17.1975 | 1.9222 (11.2%) | 13.3952 (77.9%) | 1.1711 | .6864 |
| CPU | BPTT exponential | 15.1139 | 2.0369 (13.5%) | 12.7311 (84.2%) | 1.2954 | .6447 |
| CPU | Bellec | 2.4302 | 1.1315 (46.6%) | 1.0046 (41.3%) | .9540 | n/a |
| CPU | Frenkel | 2.2966 | 1.1954 (52.1%) | .8161 (35.5%) | 1.0318 | n/a |
| CUDA | BPTT linear | 15.2659 | 7.4514 (48.8%) | 6.5501 (42.9%) | 4.0321 | 3.3412 |
| CUDA | BPTT exponential | 14.9853 | 7.9540 (53.1%) | 6.5569 (43.8%) | 4.3488 | 3.5485 |
| CUDA | Bellec | 8.2030 | 4.5361 (55.3%) | 3.2734 (39.9%) | 4.3021 | n/a |
| CUDA | Frenkel | 6.9899 | 3.9418 (56.4%) | 2.6331 (37.7%) | 3.7510 | n/a |

Prioritize per-step forward and gradient overhead, not Adamax (generally tiny observed cost; linear CUDA diagnostic .0904 s is an exception but still small relative to total). BPTT CPU backward dominates; even eliminating all forward work in this diagnostic would yield only about 1.13–1.16x ideal speedup if other work stayed unchanged (Amdahl illustration, not a prediction). GPU launch overhead is plausible, not measured: no kernel counts, occupancy or full profiler traces yet. Use a short selective profile if necessary, not a broad profiling campaign.

## Closure and caveats

All P3 limitations carry forward. Three W2 repeats are a screening baseline, not a statistically conclusive comparison; CPU linear and CUDA Bellec exceed the 10% relative-range flag. No additional full W0–W2 campaign needed before approval. Repeat only relevant arms under matched conditions when evaluating a candidate. W2 is a single batch at H12, no real held-out evaluation, no convergence/accuracy study. CPU thread scaling, large H, W3–W6, detailed profiles, cross-device bitwise equality and hardware equivalence are outside this baseline. The archived results, not these rounded tables, are the source for calculations. R1 is approved for the exact-first comparison scope and supported capabilities; numerical exception rules remain prospective, not post-hoc.

**P4 closed. P5 plan pending user review.** See [P5 optimization plan](rsnn_performance_p5_plan.md). No optimization implementation, new benchmark run, dependency change, remote job, HPO/early-stop change, or production source edit during this closure.

## Bellec/Frenkel memory clarification (user follow-up)

Reopened archive: both algorithms have exactly 224017920 allocated and 297795584 reserved peak bytes, in every recorded W2 measured arm. This is a whole-training peak; no phase peak data. R1 grads_batch allocates an extra filtered[B,H,I] and filtered[B,H,H] only for Bellec. For FP32 all hidden matrices trainable, this is 4*B*H*(I+H) bytes: 221184 (0.211 MiB) at H12; 1.807 MiB at H50; 104.150 MiB at H450, B128/I24. Hard-reset persistent presynaptic traces are receiver-specific in both modes. Soft/no-clamp/no-autapse factorization further reduces Frenkel presynaptic trace memory but Bellec's filtered state stays receiver-specific. These are theoretical persistent state bytes, not measured peaks. Common full-length histories and transient buffers dominate potential whole-batch peak at H12, but the phase of the peak is unmeasured. Diagnostic manual-gradient times Bellec/Frenkel: CPU 1.0046/.8161 s, CUDA 3.2734/2.6331 s (single diagnostic per mode, not a paired timing claim). Phase-resolved memory attribution is proposed as P5.0 before any production change. See [P5 plan](rsnn_performance_p5_plan.md).


P5.0 follow-up accepted 2026-12-16: [measured phase attribution](rsnn_performance_p5_memory_protocol.md) verifies that H12 forward peak dominates both algorithms, H50 Bellec gradient peak dominates and Frenkel's whole peak is 10.3% lower in the short synthetic fixture. Additional gradient peaks are ~39–40% lower for Frenkel. These are separate-session results, not changes to this frozen P4 baseline. [Future streaming e-prop proposal](rsnn_streaming_eprop_research.md) documents a potential way to reduce shared temporal-history memory; no implementation or measured benefit yet.


## Subsequent cumulative P5 acceptance (2026-12-17)

R1 remains unchanged. Accepted optimized production pin bf71ca9397a97c00e30552bf85658324b04344da; see [P5 closure and evidence register](rsnn_performance_p5_closure.md) for contemporaneous comparisons and limitations. Historical P4 evidence is not replaced or pooled. P5 is not a new scientific reference.
