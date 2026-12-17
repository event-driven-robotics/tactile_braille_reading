# P4 — Corrected R1 scientific reference specification (approved and frozen)

2026-12-16 | P3 closed, 33/33 decisions accepted. User approved P4 specification, exact-first policy and staged methodology on 2026-12-16; reference promotion is a separate explicit user decision. The [compact local W0–W2 execution protocol](rsnn_performance_p4_execution.md) implements the authorized initial budget. **R1 formally approved and frozen 2026-12-16; P4 closed.** See [accepted baseline and registry](rsnn_performance_p4_results.md). The immutable reference is the clean, validated commit `e49821cb75b5a862a5d229a7efc80fb40e5a36eb`, not the moving research branch tip. L0 remains `608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7`, historical and known to contain defects. [P3 closure and evidence index](rsnn_performance_p3_closure.md) and [decision register](rsnn_performance_p3_correction_register.md) are normative for accepted changes. The model-conventions document supplies the D32/D33 derivations. This proposal is a contract for comparisons, not a new model or optimizer implementation.

## 1. Reference identity and scope

R1 denotes the eager PyTorch implementation of the corrected scientific model, not an optimal hyperparameter setting, trained checkpoint, optimized kernel or accuracy target. Pin the source SHA, lock/environment and measurement manifest for each run. A documentation-only branch commit does not change the candidate. A production change, dependency change or discovered scientific defect must be reviewed separately; if approved, re-pin and validate the affected reference before comparing optimizations.

Default model: BPTT, exponential leak, no synaptic filtering, hard reset, zero threshold noise, no clamp, autapses off, FP32, all three matrices trainable, quantization disabled unless requested. Ordinary entrypoint default batch 128, H450, dt1 ms, tau_mem=tau_mem_rec=.06 s, gamma15, threshold1, refractory3 ms, one input copy, 50 epochs, LR .0001; legacy accuracy metric and train evaluation interval 5. These are parser defaults, not scientific recommendations; use explicit realized settings in comparisons. HPO-specific defaults/cadence may differ. The canonical benchmark below deliberately does not inherit defaults.

## 2. Capability matrix and boundaries

| Dimension | Reference contract | Coverage / caveat |
|---|---|---|
| Learning | BPTT linear and exponential; Bellec and Frenkel e-prop | Legacy aliases traditional→Bellec and experimental→Frenkel, not extra algorithms |
| Synapse | BPTT supports filtered and unfiltered, linear or exponential leak | E-prop rejects linear leak and filtered synapses; no two-state eligibility claimed |
| Topology | Dense input→hidden, hidden→hidden, hidden→output; one-step-delayed recurrence | Autapses default false, optional true; off-diagonal mask or all ones; no zero-delay algebraic loop |
| Reset / clamp / refractory | Hard or sampled-threshold soft reset, optional lower clamp, configured refractory duration; integrate while emission is gated | Accepted D01–D04/D10–D11; equality rules and histories retained |
| Noise | None/zero consumes no draws; positive std in percent of nominal threshold, shared scalar per spiking layer/time, untruncated | Evaluation configured or explicitly disabled, replayable purpose-specific streams |
| E-prop eligibility | Bellec filtered vs Frenkel instantaneous local eligibility; factorized only soft/no clamp/no autapses | Receiver-specific extended local trace for hard/clamp/autapses; frozen feedback still influences eligibility; not global BPTT |
| Supervision | Full window by default; e-prop last K (1..T); None/0 normalized to full; full causal histories | Existing explicit programmatic BPTT late-loss path retained; parser e-prop window not a new BPTT flag |
| Trainability | Three independently controlled master matrices, at least one trainable for training | Frozen weights participate in forward; no frozen gradients/updates; inference separate |
| Quantization | None or 1–64 bit integer setting, binary ±1 including zero→+1, 2–64 symmetric zero-inclusive grid and ties-to-even | Float64 quantizer working arithmetic on CPU/CUDA, result master dtype; nominal levels not all representable; STE backward identity |
| Precision | FP32 standard, explicit FP64 verification, CPU/CUDA separately | Native FP16/BF16/autocast not certified/supported by current contract; no silent dtype or TF32 change |
| Data | Versioned FA/SA and ON/OFF rows, declared historical nested sigma-delta/base, exact ordered taxel/feature/copy/class identity, half-open floor bins, ceil horizon | No guessing, negative wrap or implicit one-based conversion; historical standalone encoders/notebooks not all certified |
| Splits | Existing stratified membership with realized seeds and source indices, record-only provenance | No new grouping strategy; no test-set selection/tuning |
| Batches | Full and partial; fresh per-forward scratch state; supported sizes subject to memory | No general claim about every size/device/feature Cartesian product |
| Objective | BPTT NLL over summed emitted output spikes plus existing L1/L2; e-prop monitoring NLL over summed readout probabilities, separate manual gradient objective | Preserve sum over time/batch and layer multipliers for e-prop; no implicit gradient normalization |
| Optimizer | Existing Adamax, betas .9/.995, per-batch step, existing epsilon/defaults | Freeze all actual options in run manifest; no optimizer policy changes |
| Selection | Validation-only model selection when enabled; last equal best epoch, existing repetition policy; expected or legacy accuracy | Expected mode requires validation and disables old early stop; no-validation retains final epoch and existing train-based repetition choice |
| Persistence | Selected model v2, verified CPU FP32/64 masters, topology/data/split/config identity, restricted load; v1 denotes autapses off | Warm start fresh optimizer/RNG; exact continuation, cross-dataset transfer and broad legacy migration deferred |
| Diagnostics | Metrics v5 sample-weighted epoch batch-objective; legacy fields retained; topology-aware telemetry; trace v2, same-forward scores and typed readout | Separate summary and diagnostic realizations; undefined diagnostics distinct from failure; requested traces and failure semantics preserved |
| Deployment | Active M⊙Q(W) and masks, explicit address mapping; actual binary spike exports only | E-prop probability output rejected for spike export; hardware clock/address conflict unresolved |
| External orchestration | CLI, NNI and supported research workflow integration | HPO completeness/early stopping redesign deferred (A16/A24); historical external/notebook/hardware consumers not blanket certified |

The matrix describes accepted capabilities and constraints, not proof of every combination. Use the independent P3 tests as the minimum regression floor (1636 passing with CUDA in the recorded environment); rerun any affected feature combinations and add independent tests for uncovered interactions before claiming support. An optimized path may have explicit reference fallback for a supported configuration only if it is visible in provenance, verified and separately timed; no silent feature disablement or hidden fallback counted as acceleration.

## 3. Mathematical invariants

All accepted D01–D33 rules remain binding. Use pre-reset membrane v, post-reset u, emitted spike z, nominal positive threshold theta, realized scalar theta_t, and clamp derivative g. Weighted recurrent input uses z[t−1]. If enabled, synaptic history uses alpha*s[t−1]+weighted arrivals; otherwise direct input. Exponential drive = beta*u[t−1]+J[t]; linear drive = sign(u)*max(|u|−delta,0)+J[t]. Clamp, strict > threshold, refractory emission gate, then reset using emitted spike (detached reset gradient). Record v, retain u for next step. For linear leakage derivative zero at/inside dead zone, one outside; clamp equality follows D11/D12. No tolerance band around these mathematical boundaries.

Autapses off: M diagonal zero, no diagonal gradient. On: all entries active and effective diagonal contributes to local e-prop J_j[t]=beta*r_j[t−1]+Q(W_jj)*psi_j[t−1], where r=1 for soft and 1−z for hard reset. Eligibility = g*(J*previous eligibility+presynaptic term); surrogate centered on realized threshold, nominal width and mode amplitude, refractory-gated. Preserve Bellec filtered and Frenkel unfiltered traces; existing learning signals, output recursions, late supervision and scaling unchanged. Read [model conventions](rsnn_model_conventions.md) and [e-prop evidence](rsnn_performance_p3_eprop_results.md) rather than treating hard-spike finite differences or global BPTT as manual e-prop ground truth.

Score semantics: output spike count or summed per-step membrane-softmax; expected correctness = 1/k for a true class among k exact maxima, zero otherwise; discrete tie policy and independent RNG unchanged. Online training accuracy is sample-weighted expected correctness; fixed-weight eval separately recorded. Total training loss reporting is sample-weighted actual batch-objective means, not a global regularizer recomputation. Preserve semantic NaN/null for absent/nonapplicable diagnostics, reject nonfinite computation including hidden/masked/frozen masters, gradients, optimizer state and incomplete sample counts. Preserve same-forward diagnostic histories/metadata, checkpoints and data identities. Performance improvements must not remove mandatory checks, change RNG or reduce monitoring cadence unless separately approved as a scientific/protocol change.

## 4. Approved exact-first equivalence gates

Compare candidate optimization with R1 at identical dtype, backend, device, TF32/matmul precision, deterministic settings, initialization, input/label order, injected or replayed threshold/tie streams, batch partition, hyperparameters and reporting options. Use independent expected values in addition to pairwise agreement. Report the first divergent timestep/sample/neuron/parameter where practical, plus max abs, max relative (with denominator declared), relative L2 (zero reference norm handled explicitly), exact mismatch counts and boundary distances. No post-hoc tolerance relaxation.

| Quantity | Proposed initial gate |
|---|---|
| Data/labels/ordered splits/feature maps, shape/dtype, masks, RNG states/draw count, discrete spikes/refractory/tie winners/codes and selected epoch/repetition | Exact (bitwise for stored canonical data and RNG; value equality for discrete outputs); identity fields for matching realized runs, not wall-clock IDs |
| Frozen masters and inactive gradients, checkpoint roundtrip on same backend, no-algorithm-change control | Exact; absent gradient stays absent |
| Finite continuous state, scores, loss, local traces, gradient, optimizer moments and trainable masters | Exact preferred for semantics-preserving eager changes; preapprove any operation-reordering exception and its field-specific bounds before measuring |
| Existing independent small oracle tolerances | Preserve existing tests verbatim. FP32 typical state/tangent/gradient rtol 3e-5, atol 2e-6 to 3e-6 per existing test; FP64 rtol 1e-10, atol 1e-12; trace archive checks retain their own specified tolerances. These are existing oracle bounds, not a blanket optimization waiver |
| Long trajectories / accuracy | Matched discrete outputs, selection and scores under exact gate; any tolerated continuous differences still require full multi-update/epoch evidence and no unapproved discrete changes |
| Cross-device, cross-dtype, changed RNG, precision or codebook | Descriptive comparison only; separate approved numerical/scientific policy, not exact optimization acceptance |

A new arithmetic-reordering proposal may require an explicit numeric comparison contract (including per-field tolerance, horizon and independent high-precision reference) and paired multi-seed validation non-inferiority protocol. Neither is authorized generically by P4; define before execution, never rescue an observed failing comparison by lowering requirements. D09 boundary sensitivity remains a known limitation; equal classification accuracy cannot hide changed spike/gradient histories. Metadata timestamps, unique run/realization IDs and timing fields are compared semantically, not byte-for-byte; artifacts must be self-consistent and bound to the correct selected source.

## 5. Staged benchmark workloads

Separate correctness, isolated timing, full epoch and end-to-end measurement. Use no real held-out test data. Synthetic production tests may use generated independent train/validation/test fixtures. Real-data performance harness must use the existing audited **train/validation only** loader path and native training/evaluation functions; do not invoke a real-data entrypoint that automatically evaluates the held-out test set. Preserve the existing dataset, no new split policy.

| ID | Workload | Scope and purpose |
|---|---|---|
| W0 | Full existing regression suite; reuse accepted D32 and D26/D30/D31 production evidence for the unchanged scientific source | All supported scientific paths, CPU/CUDA, exact repeatability, persistence and consumer checks. Reuse P3 evidence only when source/environment/protocol match; run clean full suite in baseline environment |
| W1 | Synthetic B4/T64/I24/H12/C6, FP32 & FP64; B3 partial, odd T65; one and three native Adamax updates | Four learning modes, unquantized/1/8-bit, soft/hard, clamp, noise, autapse off/on, filtered BPTT and frozen matrices via targeted cases. Existing independent oracles plus matched repeated runs; not exhaustive cross product |
| W2 | Audited first128 corrected train records, B128/T3700/I24/H12/C6, FP32 8-bit, all four modes | Direct continuity with P2g/P3 native phase workloads; fresh model/optimizer for each repeat; no validation/test call in timed batch. Pin exact historical realized config per arm when comparing with archived runs; otherwise label new workload, no direct historical ratio |
| W3 | Same corrected inputs, H50 then H450 (subject to resource gate); B128/T3700; four modes | Scaling and peak memory; test default-off first; explicit autaptic and extended e-prop, filtered exponential BPTT, telemetry/diagnostics stress as separate workloads. OOM is evidence; smaller B or T is a distinct workload, never a hidden substitution |
| W4 | G–L audited train840/validation240, B128 (tail72), T3700, H12, three fixed epochs, seeds 42/43/44, explicit split42, 8-bit FP32 | Native end-to-end training + validation + selected-model evaluation restricted to train/validation, no real held-out evaluation. Fixed-budget, early stopping disabled. Preserve partial batches, split, epochs, selection and diagnostics. Later repeat at H50/450 only after memory/runtime review |
| W5 | Synthetic two-repetition production CLI/NNI with requested artifacts and inspection; matched with/without optional telemetry and trace export | Artifact creation, selection, selected-rep metadata, reporting and integration overhead; compare like-for-like artifact policies; no hardware claim |
| W6 (later) | Separate workstation multi-trial concurrency and longer fixed-budget validation experiments | Only after explicit resource/workload authorization; quantify throughput rather than conflate with single-job acceleration; HPO objective unchanged |

New proposed canonical W2/W4 anchor settings: all taxels ordered 0..11, one input copy, letters G H I J K L, dt1 ms and observation3700 ms, H12, tau_rec=tau_out=.06 s, tau_ratio10, threshold1, gamma15, hard reset, clamp None, refractory3 timesteps, noise0, unfiltered unless labeled, autapses off, all trainable, LR .07944159, BPTT L1 .0015/L2 .01 (e-prop weighted terms zero), full supervision, explicit e-prop layer multipliers from candidate, expected validation metric W4, train_eval_interval=0 during optimization, selected train/validation evaluation as separately timed phase. These are comparison settings, not recommended learning hyperparameters. For W1/W3 stress cases fix exact settings in a versioned manifest before launch; paired enabled vs disabled autapses is a scientific contrast, not an optimization arm.

Known real input provenance: encoded SHA256 cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02; corrected ordered first128 FP32 input SHA256 c694385e41d76137363fc38493c77f82a25377c6cdd0220d8a9fd80a4e26c642 and labels 356a6f95de16c1c908c6c2f9f4be5c5e41976243c20d685b37c8dd8404869f27 from prior P3 reports. Verify actual byte/hash conventions and ordered membership against [data report](rsnn_performance_p3_data_results.md), no arbitrary alternate data if missing. Data pickle remains trusted-input only.

## 6. Measurement method and reference baseline gate

The P3 package timings compare different intermediate revisions, fixtures and instrumentation; they are not a final R1 baseline. Establish a fresh, revision-pinned baseline after workload protocol review; do not reuse historical timings from a different host or claim L0-to-R1 performance improvement where scientific behavior changed.

- Record exact source SHA and tracked source hashes, clean status, harness revision/hash, command line, parameters, dataset hash and ordered split indices, all relevant RNG states/seeds, Python/Poetry/lock/PyTorch/CUDA/NumPy versions, CPU thread counts, GPU model/driver/memory, visible slot, TF32/matmul settings, determinism and workload contention. Never stop another job. CPU and each GPU are separate results; laptop 4 GiB vs workstation not directly interchangeable.
- For the resource-conscious initial W2 pilot use one separate captured diagnostic, one warmup and three fresh minimally timed repetitions per arm. Extend only discriminating or noisy arms to five or more fresh measured repetitions; relative range above 10% of median flags review, not a significance threshold. W3 remains deferred. Baseline repeats characterize variance; future candidate comparisons counterbalance order on same hardware/session with same settings and fresh initial weights/optimizer. For W4 fixed-epoch, keep warmup distinct from measured training; at least three paired seeds, report all including failed or censored runs. More repeats when dispersion obscures a result. Report raw samples, medians, IQR/min/max, paired ratios and number faster, not only mean or best time.
- Use synchronized wall-clock boundaries (synchronize before/after CUDA timed segment); CUDA events for device work where appropriate. Separate minimally instrumented total wall time from diagnostic snapshot/hash/profiler runs. Measure data prep/loader and transfer, projections, hidden recurrence/readout, state history, loss, backward or manual gradient, optimizer, checks/synchronization, validation, telemetry/artifacts, epoch and whole run. Clearly label any overlapping phases and do not sum overlapping durations.
- Report peak allocated and reserved GPU bytes (reset peak before measured workload), baseline live allocation, CPU RSS where available, samples/s, timesteps/s and completed epochs/hour for like workloads. Include compilation cold/warmup and graph breaks in P6, compile break-even and amortized whole-run cost. Profile separate representative runs (operator counts, CUDA kernels, CPU/GPU utilization, memory); store raw traces locally. Do not treat asynchronous launch latency or profiler time as wall speedup.
- Resource gate: run W1 then W2 on laptop first, record peak and available memory; W3 H50 then H450 only if feasible, no silent downsizing; explicit workstation authorization for remote jobs. Do not launch W4/W6 without approved budget and configuration. OOM or numerical failure is recorded, not silently excluded.
- Per-optimization acceptance: scientific gates first; agree primary workload, minimum worthwhile improvement and allowed memory/runtime tradeoffs before each change. Require paired repeat evidence beyond timing noise and no hidden regressions in supported configurations. No single global speed target imposed now. Separate correctness changes (L0→R1) from optimization (R1→candidate). For algorithm changes (including autapse on/off, altered precision or early stop) use separately approved scientific experiments, not performance-only acceptance.

## 7. Permanent evidence layout and repeatability

All new baseline/optimization evidence writes directly into unique local directories, e.g.

    results/rsnn_performance/p4/reference/run_YYYYMMDD_HHMMSS_<unique>/
        manifest.json
        source_identity.txt
        environment.txt
        workload_manifest.json
        regression/
        correctness/
        timings/
        profiles/
        report.md
        exit_status.txt

The initial W0–W2 runner implements the manifest, environment, regression, correctness, timings, report and exit-status evidence layout; full profiler traces and detailed future candidate-comparison tooling are deferred. Preserve per-arm raw JSON/CSV/logs and source/environment info on failure; zip plus SHA256 beside each run, raw artifacts retained. Temporary fixtures may be disposable; original local P2/P3 results and failed attempts must not be modified. Commit scripts, manifest schema and concise analysis, not large outputs, raw datasets or secrets. Use exact pinned baseline from an isolated checkout or equivalently verified clean source; don't run two historical training modules sharing a current forward implementation and call it fully independent revision comparison.

## 8. P4 exit checklist and next action

- [x] P3 acceptance recorded, final candidate SHA identified, evidence catalog consolidated.
- [x] Draft reference capabilities, invariants, proposed comparison gates, benchmark workloads and measurement protocol.
- [x] User approved specification, exact-first policy and initial local W0–W2; explicitly requested resource efficiency. W3–W6 execution remains deferred.
- [x] Implement initial pinned W0–W2 replay/measurement harness, explicit workload manifest and local report tooling without changing model code. Runtime validation complete; independent numerical oracles remain W0. Future candidate comparison tooling follows only when needed.
- [x] W0–W2 completed and accepted with documented caveats; 1636 passing tests, 28 exact captured replays, 32 exact W2 final-state comparisons.
- [x] User approved and froze R1 source, specification, evidence and comparison gates. Registry pins full SHA; no tag creation capability in connector.
- [ ] Review [P5 plan](rsnn_performance_p5_plan.md); authorize individual changes separately. P6/P7 remain gated.

No performance optimization, dependency change, remote job, real-data access, benchmark execution or reference tag performed during harness preparation. No HPO or early-stopping redesign. No claim that all unsupported or untested configurations are resolved.
