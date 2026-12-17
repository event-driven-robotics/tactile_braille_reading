# RSNN performance research — roadmap and progress tracker

Updated: 2026-12-17 | Branch: research/rsnn-performance
Original legacy L0: main at `608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7`.
Approved reference: **R1 = e49821cb75b5a862a5d229a7efc80fb40e5a36eb**. P3 and P4 closed 2026-12-16. [Accepted W0–W2 baseline and registry](rsnn_performance_p4_results.md); [P5 plan](rsnn_performance_p5_plan.md): P5 closed and accepted 2026-12-17; [cumulative closure](rsnn_performance_p5_closure.md). A16/A24 deferred.
Read [AGENTS.md](../AGENTS.md) before proceeding. N1 is closed and accepted 2026-12-17 after 36 exact pairs and 1,935 full regression tests. Documentation integration and merge preparation are authorized; final merge requires separate approval. No further production rename, additional experiments, P6 implementation, workload expansion, remote jobs or merge without explicit approval.

## Objective

Reduce end-to-end training time and memory consumption of the existing framework while retaining its supported network, learning, hardware-modeling, precision, data, monitoring and experiment features. Optimize the computational core rather than migrate frameworks. Neither faster execution nor agreement with legacy is sufficient evidence of correctness.

## Stages and approval gates

| ID | Status | Work item | Exit evidence |
|---|---|---|---|
| P0 | Approved 2026-12-11 | Branch, rules and roadmap | User approves scope and next stage |
| P1 | Initial audit closed 2026-12-11; explicit carryovers to P2 | Inventory and mathematical specification | Initial parser/implementation/test crosswalk, independent equations, intended semantics, supported combinations, unresolved questions and explicit remaining coverage tasks |
| P2 | P2a approved; P2b closed and D01–D08 approved; P2c closed and D09–D11 approved; P2d closed and D12–D17 approved; P2e initial measurements complete including real train/validation binned-input impact; D18–D24 approved; P2e closed; P2f authorized; primitive quantization/connectivity/precision measurements complete; learning-path precision complete; D25 FP32 standard approved; checkpoint and monitoring initial measurements complete; D26–D31 approved; P2f closed; P2g complete in revised scope, P2 closed 2026-12-15 | Establish reproducible legacy measurements | Synthetic oracle comparisons plus matched realistic timing; immutable L0 manifests, profiles and discrepancies |
| P3 | Closed and accepted 2026-12-16 (D01–D33) | Resolve correctness discrepancies | [Closure and evidence index](rsnn_performance_p3_closure.md); 1636 full regression tests passed at e49821c |
| P4 | Closed and accepted 2026-12-16 | Freeze R1 scientific reference | [Accepted results](rsnn_performance_p4_results.md): 1636 tests, 28 exact W1 and 32 exact W2 comparisons |
| P5 | Closed and accepted 2026-12-17 | Low-risk eager optimizations | [Cumulative closure](rsnn_performance_p5_closure.md): 72 exact pairs, 1935 verified tests, scoped CUDA BPTT and two-copy memory benefits |
| N1 (separate) | Closed and accepted 2026-12-17; 36 exact pairs and 1935 regression tests | Semantic naming/readability | [Current code naming reference](rsnn_code_naming_reference.md) · [Inventory and compatibility register](rsnn_n1a_semantic_naming_audit.md) · [Final validation protocol](rsnn_n1_validation_protocol.md) |
| P6 | Design review pending separate approval; implementation blocked | Compilation and launch reduction | Functional core, graph-break analysis, compile amortization, matched forward/backward and complete feature tests |
| P7 | Blocked by P6 review | Specialized recurrent kernels if justified | Evidence of remaining bottleneck; compare CUDA/Triton or compiled scan only if warranted; preserve fallback |
| P8 | Blocked by prior gates | End-to-end and HPO evaluation | Matched multi-seed validation, throughput, memory, full monitoring, resume, both e-prop modes, CPU/GPU regression |
| P9 | Blocked by P8 review | Integration decision | User approves changes, documentation and any merge; no automatic merge |

Stages may be revisited. Each optimization has its own approval checkpoint before acceptance. A newly discovered defect can invalidate an approved reference; stop affected comparisons, document and re-approve a corrected version. P3 may conclude that no fixes are needed, but must still be reviewed.

## P1: inventory and scientific review

See [P1 static audit and candidate mathematical specification](rsnn_performance_p1_audit.md). Findings A01–A26 began as source-derived discrepancies, modelling decisions and hypotheses. See [P2a WSL evidence](rsnn_performance_p2a_wsl.md) for empirical confirmation of A01/A02/A04/A06/A25; other findings remain open. P0 explicitly approved. P1 initial audit accepted and closed with user-confirmed requirements S01–S09 in section 9 of the audit. Remaining detailed static coverage is assigned to relevant P2 case preparation; no exhaustive verification or R1 promotion.

Start at scripts/braille_reading_rsnn.py (parse_arguments), utils/neuron_models.py, utils/snn.py, utils/train_snn.py, utils/validate_snn.py, classification_metrics, data loading, telemetry, HPO backbone and controlled runner. Read tests and developer/metric plans. Map each argument and non-CLI parameter to actual call paths, defaults, valid combinations, rejected combinations, output contracts, tests, and an independent expected-behavior source. Confirm CLI/runner defaults separately; do not assume advertised support works.

Initial inventory (not yet verified exhaustively):
- Architecture: channels, input copies, hidden sizes, class counts/order, recurrent diagonal mask, weight initialization and three independent trainability flags.
- Dynamics: layer-specific time constants, timestep/bin units, exponential versus sign-based linear decay, optional synaptic current, lower clamp, threshold noise and RNG, refractory length/mask/update semantics, strict threshold, hard/soft reset, detached reset gradient, initial state and pre-reset traces.
- Learning: BPTT fast sigmoid and exact gradient scaling; Frenkel/ReckOn and Bellec e-prop eligibility recursions, learning signals, delayed output, permitted dynamics (e-prop currently rejects linear decay and synapse); Adamax and frozen weights.
- Quantization: disabled, binary and symmetric 1–64-bit STE, clipping, rounding/ties, representable precision, floating master weights and effective export/resume, quantized recurrence and e-prop gradients.
- Objectives: spike-count NLL versus membrane-softmax e-prop scores; exact L1 and normalized squared mean-neuron L2, weighting, windows, ties, sample-weighted metrics, validation-only selection, early-stop semantics.
- Execution: FP16/32/64, CPU/CUDA, full and partial batches, seeds and split membership, dataset encodings and time bins, HPO/controlled scheduler.
- Monitoring: all spike/membrane/synaptic/refractory histories, gradient and weight diagnostics, epoch/online/validation metrics, telemetry cadence, logging, plots, artifacts and checkpoint/inference/resume behavior.

Independent oracle design: write equations and hand-computable small examples before inspecting corresponding legacy outputs where feasible; include boundary thresholds, noise-disabled and injected-noise cases, refractory off-by-one, signed decay crossing zero, synaptic integration order, self-connection exclusion, reset gradient, tie handling, batch duplication, quantizer endpoints and half steps, finite precision and frozen matrices. For surrogate gradients compare the explicitly defined derivative, not finite differences of hard spikes. For e-prop compare independent eligibility-trace derivations and tiny worked examples, not assume equality to BPTT. Record references and distinguish intended behavior from observed behavior. Audit existing tests for circular expectations.

## P2: evidence protocol

Before executing each case, finish its remaining static test-body, encoding/source or hardware-export consumer inspection as appropriate. Record expected vs observed L0 outcomes separately, including failures. User-confirmed requirements S01–S09 guide oracle design; sampled-threshold soft reset is approved (D04), e-prop normalization approved (D17), refractory semantics approved (D10–D11), binning approved (D22). Prioritize zero-noise/copy RNG and e-prop graph overhead, then monotone linear leak, clamp eligibility, realized-threshold surrogate and binning. All measurements precede production fixes. P2 authorization must cover only benchmark/oracle harness work and approved execution, not modifications to model behavior.

Keep L0 immutable; use separate checkout/worktree or equivalent revision-pinned environment when approved. A proposed correction/optimization must have relevant L0 and immediate approved-reference measurements under the same protocol; if L0 fails, record failure instead of inventing a baseline. If an earlier result is reused, prove matching configuration and environment. If correctness changed, present L0-to-corrected and corrected-to-optimized comparisons separately, and identify non-equivalent workloads rather than computing misleading speed ratios.

Proposed workload matrix (user approval required before execution):
- Tiny synthetic deterministic cases covering all supported features and interactions; binary and multiclass, short/long and odd sequence lengths, full/partial batches, frozen weights, quantized/unquantized, each learning mode. Pairwise coverage plus targeted high-risk combinations; record untested combinations rather than claim exhaustive coverage.
- Realistic anchor: six classes G–L, hidden 12, batch 128, seed/split 42, 8-bit STE, L1 .0015, L2 .01, LR .07944159; verify exact dataset, precision and controlled runner defaults first. Additional hidden sizes 50/450, seeds 42/43/44, longer sequences and telemetry on/off as approved. Do not treat these settings as optimal.
- CPU and each available GPU separately; confirm current hardware/driver/load (historical workstation notes mention RTX A6000 and Quadro RTX 6000). Fixed GPU slot, no interfering workload where practical; never stop another user's job.
- Compare FP64 to FP64 etc. FP32/FP16 are separate numerical policies, not equivalent performance arms unless explicitly reviewed. Record TF32, autocast and determinism settings.

Record environment, SHA/dirty state, dataset hash and split indices, exact configuration, initial weights, RNG states/order, hardware, driver, Python/PyTorch/CUDA versions, tensor shapes and workload, output paths and hashes. Use independent run directories. Store manifests, raw logs, traces and profiler data locally; commit concise reports only unless agreed.

Measure data loading/transfer, input projections, recurrent/readout forward, state recording, loss/regularizers, BPTT backward or e-prop gradient, optimizer, synchronization, validation, telemetry/artifacts, epoch and whole run. Use synchronized wall-clock timing and CUDA events where appropriate; separate profiler runs from timing, warm-up and cold compilation from steady state; repeat matched arms, report median and spread, throughput, peak allocated/reserved memory, kernel counts and GPU utilization. Record contention and failures. Compare CPU and GPU separately. Measure compilation payback and HPO trial throughput, not only kernel latency.

Correctness comparisons: exact discrete outputs/masks and codebook where applicable, numerical traces and state, losses and gradients, master/effective weights after one and multiple updates, checkpoint roundtrip, evaluation/metric and monitoring schema, RNG and reproducibility. Prespecify tolerances by dtype and tensor, inspect threshold-adjacent divergences; never relax tolerances after seeing a failure without documented rationale and approval. For unavoidable stochastic differences use controlled injected draws where possible and preapproved paired multi-seed validation criteria. No test-set tuning.

## Optimization backlog (hypotheses, not approved changes)

| ID | Candidate | Hypothesis / risk / required checks |
|---|---|---|
| O1 | Replace indexed spike assignment with comparison/cast | Fewer kernels/allocations; strict comparison, dtype, custom backward and noise boundaries must match |
| O2 | Remove unnecessary clones/allocations and cache masks/constants | Lower overhead; avoid stale state, wrong device/dtype, aliasing and gradient changes |
| O3 | Matrix multiply/layout and input projection | Reduce dispatch or improve GEMM; preserve orientation, masks, quantization and accumulation precision |
| O4 | Mode-aware explicit trace recording | Avoid redundant stacks only when not consumed; retain autograd-required state and full diagnostics on request, e-prop histories intact |
| O5 | RNG and threshold-noise generation | Avoid host overhead if measured; preserve distribution, draw count/order or seek separate approval for changed RNG semantics |
| O6 | Batch/epoch transfers and scalar synchronization | Reduce host-device barriers; preserve metrics, strict nonfinite checks, logs and evaluation cadence |
| O7 | Functional neuron step and torch.compile | Fuse pointwise ops, reduce dispatch; test graph breaks, long-loop unrolling, dynamic last batch, compilation time and custom autograd |
| O8 | CUDA graphs or chunked compiled recurrence | Reduce launches; check static buffers, RNG, state reset, gradients and capture compatibility |
| O9 | Manual e-prop computation | Profile traces and contractions; preserve exact recursions, learning signals and trainability |
| O10 | Dedicated fused recurrent kernel / compiled scan | Only after profiling; high effort, exact dynamics/backward and all dtypes/configurations or explicit reference fallback |
| O11 | Precision and parallel trial throughput | Separate policy experiment; verify numerical and statistical behavior, memory, contention and quantization |
| O12 | Evaluation/monitoring overhead | Audit existing cadence and overlap with other branches; no silent diagnostic removal or selection change |

Order after P2 depends on measured bottlenecks. Do not assume GPU launch overhead dominates. No external framework migration planned.

## Per-change record (copy for each proposal)

- ID / stage / status / owner / date:
- Hypothesis and intended mathematical behavior; independent source:
- Affected capabilities, configuration interactions and risks:
- L0 revision, matched measurement and correctness result:
- Approved reference revision, matched measurement and correctness result:
- Proposed change, candidate revision and isolated diff:
- Preapproved workloads, tolerances, speed/memory acceptance criteria and cost:
- Commands, environment, manifests, evidence paths/checksums:
- Results (including failures, uncertainty, numerical and scientific implications):
- Decision: reject / revise / approve; user approval date and message reference:
- Follow-up / reference version (if applicable):

## Reference registry

| ID | Revision | Status | Evidence / approval |
|---|---|---|---|
| L0 | 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7 | Historical, not approved | P2a synthetic CPU/CUDA evidence recorded, including known defects |
| R1 | e49821cb75b5a862a5d229a7efc80fb40e5a36eb | Approved/frozen 2026-12-16 | [Registry and W0–W2 evidence](rsnn_performance_p4_results.md) |

## Decision and progress log

- 2026-12-11: User requested independent development branch, documentation first, staged progression, legacy measurements for every proposed change, independent validation and reasoning, explicit approval before reference promotion, and permission to propose correctness fixes before optimization.
- 2026-12-11: Branch created from current main at L0. AGENTS.md committed at 629580f57b56d81e862b27bc27bb3ebcef0a77cf. Existing developer and metrics plans consulted; no changes to them or other branches.
- Proposed workload, branch name, stage numbering, candidate order and artifact protocol are planning decisions subject to review. No profiling, correctness testing, benchmark execution, code modification or reference approval has occurred.

- 2026-12-11: User explicitly approved P0 and authorized deep P1 audit. P1 report committed at d5c7f28325b54b667d2fc4c38e498941c4603dc4, with follow-up A25–A26 in the subsequent documentation commit. Independent equations, hand examples, functional crosswalk, test gap analysis and 26 findings recorded. No tests or benchmarks executed; no code changes.

- 2026-12-11: User agreed with the audit, confirmed noise semantics, preferred sampled-threshold soft reset, requested realized-threshold e-prop surrogate, monotone linear decay, both clamp-aware e-prop recursions, investigation/fix of redundant e-prop autograd, and correction of temporal discretization; refractory and binning details deferred. Decisions S01–S09 and oracle proposals recorded in audit commit ad9aa390c13031d9a4a246198b64e88eee36e7cd. P1 initial audit closed at user request with explicit carryovers to P2; no runtime validation, corrections or gold standard approved.

**Next action:** review and approve a bounded cumulative P5 comparison against immutable R1; no further individual P5e.2 runs.

## P2a — initial WSL harness and historical evidence (2026-12-11)

User authorized starting the work on a laptop running WSL and supplied 17 ZIP archives. AGENTS authorization updated; production code stays pinned to L0. Added `scripts/research/rsnn_legacy_probe.py` (bddc088, f5a7bca). It rejects tracked production differences from L0 and unexpected untracked source files, captures environment/config/git/harness identity and RNG hashes, and writes separate JSON evidence. CPU default, float64, 2 threads, synthetic 4x64x24 input, 12 hidden, 6 outputs; 1 warmup + 3 measured iterations per mode/noise arm. Compare independently calculated scalar forward traces (strict threshold, hard/soft, synaptic integration, refractory, clamp, saturating linear candidate), noise/copy RNG and regularization, and synchronized forward/loss+gradient/optimizer timings for BPTT and both manual learning modes with zero-percent versus None constructor noise. The latter is a diagnostic configuration contrast, not an accepted optimization or seed-equivalence claim. E-prop uses exponential leak, BPTT linear, both lower bound -1 and 8-bit STE; these are synthetic microbenchmarks, not real training or matched algorithm comparisons. GPU allocation/reservation peaks and graph flags recorded. Existing stage P2a is infrastructure, not a complete P2 audit; additional independent e-prop, data and export oracles plus profiler instrumentation remain P2b–P2g work.

User chose existing WSL checkout rather than separate worktree, with Poetry Python 3.11. Actual smoke run used the commands below (clean branch, no dataset needed).

```bash
git fetch origin
git switch --track origin/research/rsnn-performance
poetry env use python3.11
poetry lock
poetry install --no-root
poetry run python -m pip install pytest
poetry run python -m pip freeze > /tmp/rsnn_p2_environment.txt
poetry run python scripts/research/rsnn_legacy_probe.py --device cpu --output /tmp/rsnn_p2a_cpu.json
poetry run python scripts/research/rsnn_legacy_probe.py --device cuda:0 --output /tmp/rsnn_p2a_cuda.json
```

Choose unused output filenames each invocation; upload reports even if discrepancies/errors occur. No full-size run yet. Harness initially reviewed statically; user WSL CPU and CUDA smoke runs now completed. No real test data or production fixes.

### Uploaded evidence (context only, not L0)

All 17 ZIP directories inspected, manifest hashes verified for seven top-level research archives with epoch JSONL; no raw archives committed. Later source versions and workstation environment are not transferable as L0 performance. Relevant archive provenance:
- benchmark_report(2).zip SHA256 a1b26f0ee4698451ed4d9fc3b06f0116bff70b8bbea3f52a66cce6f5fce22758; commit 80dbb38358beccc59e3185014e793d22ae545029, one round per arm, 54 epochs per arm. Dataset SHA256 2d55f8bf03043c4f07fd9f16e0631e3b1c0394f3aff800335fb5b6c84a5116c7. Host scheduler timings, not kernel timings:
  - slots 1+1: 2.596 epochs/min, mean individual epoch 37.085 s.
  - slots 2+2: 3.683 epochs/min, mean 49.676 s.
  - slots 4+2: 4.185 epochs/min, mean 61.032 s.
  - slots 5+3: 4.362 epochs/min, mean 76.924 s.
  - All 54 matched (trial,seed,epoch) recorded loss, validation accuracy and split fingerprints equal across arms; does not prove weight/trace equality. Aggregate throughput +68% despite slower individual jobs; motivates profiling launch overhead/utilization but does not establish cause.
- gradient_smoke_report(1).zip SHA256 f26eb5f0d3cd3593aa40e938653e4f0485c5aa5d8662b877f6677517a306ade8; both arms commit adace03b0d57b472691f4dad3548258ea2370dbd, same recorded 30 losses/validation accuracies/split fingerprints, best 84.0278%; wall 1100.825 vs 1331.877 s (+21.0%), 16 gradient measurements averaging 8.522 s (interval 2). Single seed and sequential runs; no inference of causal overhead beyond observed contrast. Gradient diagnostics must remain available, separate timing enabled vs disabled.
- off_research/on_research: commit e2fd017407344416dd5ba7680587bd7fb28b0840, 6 epochs, sample validation recording off/on, identical recorded loss and accuracy. Wall 250.085 vs 243.085 s; one pair not proof of speedup or zero overhead.
- rsnn_research_final_20261210_153300(1).zip SHA256 9acda2f84e99fd608ff919023dc4775553eb4b6abcd0d1c1256bcdd53da4d899: 810/810 epochs, 27 repetitions, no issues, missing per-epoch commit provenance; earlier snapshots 635/708/722 are same experiment, not independent samples.
- research(1).zip SHA256 47e8d5205b5295ac3d87636abd14468031a0456c3f91dd9c6cc833d402597864: partial 217/1080 epochs, 8 observed repetitions, commit ff4983476b1799848d6b364a040701c598e3a4bb; not complete. Includes weight, validation sample and gradient monitoring settings.
- Remaining analysis, historical HPO and early-stop replay archives are contextual; no new stop policy, no test-data analysis. No transfer of observed timings or scientific conclusions to R1.

P2a acceptance: reports readable, pinned L0 check passes, observed vs independent values retained (discrepancies expected), no silent fallback or code modification; environment/seed and timing coverage visible. Review laptop hardware and data availability after smoke. Full P2 protocol, acceptance tolerances and workload expansion pending.


### P2a results and gate (2026-12-11)

[Detailed results and provenance](rsnn_performance_p2a_wsl.md), commit 6b249e064d4318d1968579713d06909b8351d5e2. Both reports COMPLETE, 15 cases per device, zero exceptions, clean pinned checkout, finite gradients. Five independent scalar forward fixtures and regularizers match, both A04 fixtures reproduce unintended membrane oscillations; A01 copy loses threshold noise; A02 zero-percent noise consumes CPU RNG on both devices; A06 copying consumes device RNG; A25 both e-prop modes track manual gradient graphs. All six within-device/mode zero-vs-None comparisons match input/initial/final weight hashes and all recorded loss values; no full-training RNG equivalence established. Timing observations are noisy and not accepted speedup estimates. P2a smoke evidence meets infrastructure criteria; user explicitly approved closure and P2b on 2026-12-11. Retain existing laptop Poetry environment and original evidence. No production changes, no P3 or R1 approval.


## P2b — threshold noise, checkpoint copying and RNG (authorized 2026-12-11)

User approved P2a and proceeding with P2b. AGENTS updated at 3e1c01b; new isolated harness `scripts/research/rsnn_noise_probe.py` at d062194. Hypotheses: zero noise causes avoidable CPU sampling and scalar overhead, but omitting it changes global CPU RNG; copying drops noise and changes initialization RNG; noisy soft reset currently subtracts nominal rather than realized threshold. A01/A02/A06/A11, S01/S02, with A12 gradient correction reserved for P2d. No changes to legacy production sources or dependencies.

Protocol: CPU-seeded shared FP64 fixture transferred to both devices, seed 42, H=12, 24 inputs/6 outputs, 8-bit STE, two CPU threads; same fixed weights/input and fresh Adamax state for every trial, one training update (not full training). BPTT linear decay, e-prop exponential, lower bound -1, refractory 3. Three warmups per arm, ten measured paired trials per mode, counterbalanced order. GPU synchronized phase timing, peak allocated bytes and pre-update allocation; explicit GC/cache cleanup outside timed region. Record RNG hashes for all arms, next shuffle and uniform draws in scalar tests, actual sampled thresholds and injected threshold sequence separately. Instrumentation separate from timing. First measured pair per mode records numerical gradients/master/effective weights/optimizer state and output/trace hashes; remaining pairs record loss, finite flags, timing and RNG, not all tensor values. No claim of full-training equivalence.

Independent cases: 24 combinations of two layer types, two reset modes, BPTT/e-prop threshold paths, noise None/0/10%; nominal threshold 1.5, deterministic threshold-adjacent input and binary-exact injected thresholds for 10% cases. Retain both nominal and sampled reset oracle, actual scalar draw shapes/devices, compare spikes and voltage separately. Three checkpoint noise configurations; compare weight hashes, RNG and observed forward traces with same seed/injection. Injected draw recording calls original sampler then substitutes a specified value, thus not a candidate production implementation. These tests are not a statistical validation of the Gaussian distribution or exact selected-model path; those remain follow-up if needed.

Acceptance: pinned production check passes, no silent fallback, reports complete with zero exceptions (discrepancies retained), compare same-device first-pair snapshots and all recorded losses/RNG; quantify paired timing spread, no speedup accepted if noisy. No correction authorized; discuss RNG policy, checkpoint semantics and sampled reset after evidence. Profile optional separate run, operator summaries and Chrome traces local. W1 first, W2 B=16/T=256 and W3 B=16/T=1024 only after review and memory check; laptop 4 GiB GPU. Do not extrapolate to whole-epoch speed or claim algorithm superiority. Harness statically reviewed, not executed before user WSL smoke.

```bash
git pull --ff-only
poetry run python scripts/research/rsnn_noise_probe.py --device cpu --output /tmp/rsnn_p2b_w1_cpu.json
poetry run python scripts/research/rsnn_noise_probe.py --device cuda:0 --output /tmp/rsnn_p2b_w1_cuda.json
```

Upload both JSON reports (including errors); keep existing Poetry lock and environment, use unique output paths. No real data. P2b remains in progress pending measurements and review.


### P2b W1 results (2026-12-11)

[Detailed W1 report](rsnn_performance_p2b_w1.md), commit 91ababd78d670394da93042d6fcba8a57fb1210b. Both complete, no exceptions, 48 oracle cases and 120 measured updates, shared fixture hashes. All 24 forward cases per device match L0 nominal reset; four noisy soft-reset cases/device differ from sampled-reset candidate by .125 voltage. A01 now demonstrates changed copied-model spikes with unchanged weights; A02 confirms actual scalar calls and subsequent shuffle differences; A06 confirmed. Six first-pair snapshots exact within device, 60 paired losses equal, all gradients finite. No accepted timing speedup. A25 extended: monotonically growing live CUDA allocations across fresh e-prop trials (not proof of normal training leak); defer e-prop workload scaling and investigate explicit gradient cleanup/no_grad in P2d. New A27: cross-device BPTT hidden gradient discrepancy despite matched inputs/weights/spikes/loss (relative L2 2.034% input, 1.490% recurrent), investigate near-zero linear dynamics and derivative in P2c; e-prop agrees within roundoff in this fixture. Do not silently relax tolerances. W2 BPTT only authorized under existing P2b scope, commands in report; W3 and production corrections remain gated. P2b not closed. No approved reference.


### P2b W2 results (2026-12-11)

[Detailed W2 report](rsnn_performance_p2b_w2.md), commit 656d726b046425f6c0851ff7fe498bfddc21d763. Both COMPLETE, zero exceptions, 40 measured BPTT updates and 48 repeated oracle cases. First-pair snapshots exact within device, all 20 paired losses equal, gradients finite; CPU RNG differs in every pair. Median total zero/None CPU 100.775/89.322 ms, CUDA 625.640/577.779 ms; paired median saving 12.854/46.004 ms, faster pairs 9/10 CPU and 6/10 CUDA. Variable measurements, no accepted speedup. CUDA pre-update and peak allocation constant 17.007/21.562 MiB. A27 reproduced with smaller relative L2 discrepancy (.003823%, .002906%, .000095% for input/recurrent/output gradients); hidden/output spike hashes and loss equal, membrane hashes differ. Different W1/W2 fixtures, no inference that larger workloads fix A27. W3 BPTT and separate W2 profiling may proceed within P2b; commands in report. E-prop scaling remains deferred; P2c–P2g, production corrections and R1 gated. P2b remains open for noisy two-layer sampling/replay, selected-model/reload path, RNG and reset policy review. No production changes.


### P2b W3 results (2026-12-11)

[Detailed W3 report](rsnn_performance_p2b_w3.md), commit 966ee7175db7f0fef1e2d8044e4b411a5292de57. Both COMPLETE, 40 measured BPTT updates, no exceptions, matching fixtures across devices, exact within-device first-pair snapshots and all 20 paired losses, differing CPU RNG in every pair. Median total zero/None CPU 442.240/424.266 ms, CUDA 2792.195/2644.685 ms; median paired total savings 11.662/126.344 ms, positive 5/10 and 8/10. Forward median reduction 11.08% CPU and 9.47% CUDA, 9/10 positive pairs both devices; backward medians effectively unchanged in this noisy sample. No accepted speedup. CUDA live allocation constant before/peak 19.257/37.453 MiB. A27 reproduced, relative L2 .086678% input, .118910% recurrent, 5.595e-9% output. W1–W3 regenerate fixtures, no isolated scaling inference. Uploaded ZIP contains W3 reports only, W2 profiles still pending. P2a archive now supplied with poetry.lock checksum (see W3 report). User requested ZIP exports under /tmp; preserve permanent copies. No production changes, no P2b closure or R1 approval.


### Local evidence retention convention (2026-12-11)

User agreed to permanent local evidence storage inside the WSL tactile_braille_reading project folder. Use `results/rsnn_performance/{p2a,p2b,p2c,...}` and `results/rsnn_performance/environment/` for retained reports, ZIPs, profiler traces and environment snapshots; existing `.gitignore` covers `results/*`. Keep temporary measurement outputs and upload ZIPs under `/tmp/`, copy originals to the corresponding local evidence directory without overwriting existing evidence, and retain an external backup for final evidence. No raw evidence committed. Reuploaded W3 CPU/CUDA JSONs exactly match recorded SHA256 checksums in W3 report; both have profile=false, so W2 profiler reports still outstanding. No new experiments or production changes.


### P2b W2 profiles (2026-12-11)

[Profile analysis and remaining P2b protocol](rsnn_performance_p2b_profiles.md), commit 377e386456188b5acb4a74d3bbdbc87c2dc9f055. Four profiles complete, W2 fixture exact, no exceptions. Both CUDA arms 23804 kernel launch calls, 1024 stream syncs, 2563 async memcpy calls; 512 surrogate forward/backward calls, 1024 nonzero, 512 index, 1536 index_put_, 772 bmm. CUDA runtime API self CPU aggregate 274.970/325.839 ms (35.08%/39.59% of recorded self CPU time, not elapsed time fraction). Zero noise adds 512 CPU normal calls plus 2560 empty, 2048 to, 1024 copy_ and 1024 item calls, no change to GPU runtime counts. Device timings highly variable; no speedup accepted. Fixed-shape spike/refractory operations are leading eager optimization candidates, not proven callsite attribution or approved changes; preserve semantics and establish independent equivalence after R1. Raw profiler traces retained locally. New P2b replay/selection harness commit 31380314ec5f4065350a4dbaf4c177e6ea559e9a, static review only, user-run WSL commands in report. P2b still open for actual measurements and policy approval. No production changes, no P3 or R1 approval.


### P2b replay and selection results (2026-12-11)

[Final replay evidence and proposed policy decisions](rsnn_performance_p2b_replay.md), commit 52dc561cc2226003ac526c31a35dcac67028b4c5. Both COMPLETE, four cases/device, no top-level errors, six recorded CLI reload exceptions. 8192 actual scalar CPU draws/device identical across devices; 4096/layer, mean .998981/1.001135, std .100195/.099140; lag-one -.010316/.007793, cross-layer -.009496, consistent with Gaussian and no appreciable statistical correlation in fixture. All replay checks true, all 16 hidden/output spike hashes match cross-device, membrane hashes differ (A27). Actual one-epoch selection preserves weights but loses noise std 0/.1 to None and eliminates 512 draws/validation; trusted serialization preserves selected configuration including defect (A01). No copied-model accuracy difference in four-sample fixture. Expected-accuracy evaluation restores RNG in every case; legacy changes CPU RNG even without noise (A23). All six actual CLI inference reloads fail with weights-only UnpicklingError on torch 2.13; all six explicit trusted self-generated full-object reloads work (A09 confirmed). Safe versioned checkpoint migration proposed for P3; P2f additional coverage pending. Measurement objectives complete; policy decisions and explicit P2b closure/P2c authorization pending. No production changes, no approved speedups or R1.


### P2b approval and P2c authorization (2026-12-11)

User explicitly agreed to all proposed decisions, documentation and continuing with suggested P2c investigations. P2b closed. Accepted intended requirements for future corrected reference (performance-branch decision IDs, distinct from metric-diagnostics plan IDs):

| ID | Approved policy |
|---|---|
| D01 | Gaussian noise, standard deviation percentage of nominal threshold. |
| D02 | One scalar per layer/timestep shared over neurons and batch samples; separate draws across time/layers, preserve existing sampling convention rather than introduce statistical autocorrelation. |
| D03 | Zero-percent noise consumes no random numbers. |
| D04 | Soft reset subtracts realized threshold; hard reset unchanged. |
| D05 | Copy all model semantics and weights without RNG consumption. |
| D06 | Selected/reloaded model retains configured noise; noise-disabled evaluation explicit and labeled. |
| D07 | Independent RNG streams for initialization, data order, training noise, evaluation noise, metric tie-breaking; documented seed derivation and serializable states. |
| D08 | Versioned safely loadable checkpoint, opt-in trusted legacy compatibility; no blanket unsafe load. |

D01–D08 supersede tentative S02 and clarify S01. Existing reset-detach convention retained for diagnostics; nonpositive Gaussian surrogate policy, stochastic validation seed/repetition policy, exact RNG implementation, migration schema and multibatch/persistence baseline remain to be reviewed before P3. Historical seed equivalence not promised. Approval is of intended policy, not production edits or R1.

P2c protocol [independent dynamics and A27](rsnn_performance_p2c_protocol.md), commit 42672dc; isolated script `scripts/research/rsnn_dynamics_probe.py`, commit 32fa125. AGENTS authorization cc05970. 32 tiny cases/device (8 fixtures x 2 layer types x 2 spike paths; direct e-prop neuron path only, not e-prop training or claim that unsupported modes are supported). Independent scalar recurrence, forward tangents to drive and recurrent weights for BPTT, exact discrete and prespecified numeric comparisons, repeat/partial batch counter check. W1–W3 original fixtures, FP64 BPTT linear/exponential, CPU/CUDA same initial tensors, capture full projection/preclamp/synaptic/pre/post-reset/spike/mask arrays and gradients/effective/master weights, first divergence and sign/gate neighborhoods. Each network arm also records a separate uninstrumented second update after warmup (different optimizer state from first-update trace capture); timing descriptive only. Candidate saturating decay evaluated independently in tiny oracle, not production. Full report may be large; ZIP retained locally. Static review only, no execution here. Run initial W1 to smoke, then W2/W3 in fresh report after checking W1; commands:

```bash
git pull --ff-only
poetry run python scripts/research/rsnn_dynamics_probe.py --workloads w1 --output /tmp/rsnn_p2c_w1.json
```

Later `--workloads w2 w3 --output /tmp/rsnn_p2c_w23.json` after W1 review. Zip under /tmp, archive in results/rsnn_performance/p2c. No real data/test evaluation, no production edits, no P2d/P3 authorization. Existing P2a/P2b harnesses have narrow pinned-diff exclusions and may reject subsequent research scripts; do not modify historical harnesses silently. No new approved speedup.


### P2c W1 results (2026-12-11)

[Detailed W1 dynamics and numerical divergence report](rsnn_performance_p2c_w1.md), commit 8f9f8273105811d6e0eeeeaa28baf424d7c5c1ff. COMPLETE, no exceptions, 64 tiny cases agree with L0 scalar/tangent oracle (max drive gradient error 4.44e-16), 64 repeat traces exact, 40 final counter checks exact. Saturating candidate differs in 24 linear cases across devices; max voltage .125, drive gradient 2.058438, recurrent gradient 1.391896; no spike differences in tiny fixtures. A04 is forward and gradient correction, not performance-only. A27 W1 mechanism directly observed: hidden sample0/neuron8/t11 opposite near-zero signs (-8.67e-17 CPU,+1.35e-16 CUDA), t12 voltage difference .0333333=2delta, all seven meaningful differences confined to t12..18 in same neuron, hard reset at t18 removes discrepancy. No threshold/clamp gate or spike differences. Gradient relative L2 2.034%/1.490% input/recurrent reproduces prior W1; exponential comparison all voltage and gradient max differences <=9.58e-16. Initial effective weights differ by roundoff despite identical master fixture; no exact kernel attribution. Saturating decay would remove this particular sign amplification mathematically, not yet tested on full network. W2/W3 next, no A27 global closure or R1 approval. Single uninstrumented timing per arm descriptive only. User observed cp -n warning; use cp --update=none for future local archival. No production changes.


### P2c W2/W3 results (2026-12-11)

[Detailed W2/W3 dynamics and independent replay report](rsnn_performance_p2c_w23.md), commit 16a773af38a2e690aad7b762f87602bf49a28672. COMPLETE, no exceptions, matching historical fixtures, 64 repeated tiny cases and 40 final counters pass. All 21 contiguous significant voltage-difference interval starts in W2/W3 linear arms preceded by near-zero sign disagreements; 18 opposite signs and 3 zero/nonzero yield 2delta/delta amplification. W2 hidden/readout significant entries 14/28; W3 173/2. All spikes/masks exact cross-device, no clamp/threshold gate disagreements. Exponential arms voltage max <=6.67e-16 and gradient max <=8.89e-15, including two W3 hidden sign disagreements without amplification. A27 mechanism established for tested W1–W3, not universally. Independent offline NumPy forward replay from each device's recorded projection and effective weights reproduces legacy (hidden exact, readout <=4.45e-16, spikes/masks exact). Saturating replay cross-origin voltage differences <=1e-15, spikes/masks exact; compared to legacy changes 48/26 W2 and 167/182 W3 hidden/readout spike entries. Both offline replays executed on analysis CPU; not corrected CPU/CUDA implementation or gradient validation. No accuracy or speedup claim. Proposed D09 signed saturating leak with zero derivative at/inside dead zone, D10 preserve documented refractory semantics, D11 preserve operation ordering and clamp equality derivative. User approval pending; P2d/P3 remain gated. No production changes, no approved R1. A04/A27 require before/after validation on actual correction.


### P2c approval and P2d authorization (2026-12-11)

User explicitly approved D09–D11 and continuing with P2d. P2c closed. A04/A27 mechanism established for tested W1–W3; actual corrected implementation and gradients require before/after validation in P3. Approved policies, additional to D01–D08:

| ID | Approved policy |
|---|---|
| D09 | Signed saturating linear decay sign(m)*max(abs(m)-delta,0), delta>=0; derivative zero for abs(m)<=delta, one outside (including explicit kink convention). |
| D10 | Emitted spike suppresses next R timesteps of spike emission, but integration continues; reset only on emitted spikes; clear state at start of independent forward passes; future hardware alternative explicit. |
| D11 | Current + previous off-diagonal recurrent spikes, optional synaptic filter, decay/integration, lower clamp, strict threshold/refractory gate, detached emitted-spike reset; clamp derivative zero below and one at/above bound. |

D09–D11 supersede deferred dynamics decisions; D04 realized-threshold soft reset retained. P2d to verify local eligibility with D11, realized-threshold surrogate for positive samples, graph retention and frozen gradients. No approval of nonpositive threshold surrogate policy, stochastic validation schedule, or production implementations.

[Independent e-prop and memory protocol](rsnn_performance_p2d_protocol.md), commit 5641894; isolated harness `scripts/research/rsnn_eprop_probe.py`, commit d6f0504. AGENTS authorization 0efedc1. 24 tiny cases per device (both modes, hard/soft, clamp/noise factorial, delayed+refractory and boundary/frozen cases). Independent forward and local sensitivity oracle, L0 vs clamp-only vs threshold-only vs combined candidates on fixed L0 trajectories; positive injected thresholds, no reset change. Test accumulated gradients and diagonal. Actual manual gradients run under no_grad for mathematical cases; graph effects independently studied. Memory experiment uses W1 fixture, 7 fresh-process arms per mode/device, 8 updates per arm (first update separately), fresh model, explicit grad cleanup, reused optimizer, frozen recurrent matrix and matched grad-enabled/no_grad cases. Record RSS, allocated/reserved/peak GPU memory, graph flags, optimizer hashes, all numerical gradients/master weights and trace hashes. Parent process may hold its CUDA context if running both phases; recommend separate oracle and memory commands; memory stats are per child process. No production fixes, no W2/W3 e-prop scaling, no actual Braille data/test access. Script statically reviewed, not run here. Initial commands (user WSL):

```bash
git pull --ff-only
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_eprop_probe.py --device "$dev" --phase oracle --output "/tmp/rsnn_p2d_oracle_${tag}.json" || break
done
```

Review oracle output before memory runs if errors or discrepancies. For memory use same loop with `--phase memory --output "/tmp/rsnn_p2d_memory_${tag}.json"`; independent process for each arm. ZIPs under /tmp, cp --update=none to results/rsnn_performance/p2d. No approved speedup or R1.


### P2d W1 and publication fidelity (2026-12-11)

[W1 evidence](rsnn_performance_p2d_w1.md), commit 77862dad. All four reports COMPLETE, 48 tiny cases, 224 updates in 28 isolated processes, 128 matched comparisons exact in all recorded numerical hashes and RNG. A03 input clamp discrepancy, A12 realized-threshold input/recurrent discrepancy confirmed; W1 does not distinguish recurrent clamp gradient. All frozen recurrent matrices unchanged by Adamax but receive accumulating grads. Fresh graph-enabled CUDA memory grows ~2.034/1.222 MiB per Bellec/Frenkel update, explicit grad cleanup and no_grad prevent growth. Reused all-trainable arms stable over eight updates; reused frozen graph grows ~.789/.539 MiB/update, removed by no_grad or final grad cleanup. No accepted speedup.

User explicitly added paper fidelity and per-neuron eligibility scaling as P2d exit criteria. [Publication crosswalk and finite-sum validation](rsnn_performance_p2d_paper_fidelity.md), commits a311857/5e71d33. Bellec Eqs. 22/23 already factorize unfiltered LIF eligibility; Eqs. 28/29 require synapse-specific output-filtered state. ReckOn Fig. 3 removes that second filter, neuron-only presynaptic traces plus output-filtered spikes, NOT vanilla author PyTorch repo. Source L0 soft-reset/no-clamp Frenkel preserves factorization; hard reset uses per-synapse epsilon, and correct differential clamp gates also generally break sharing. No silent approximate eligibility to reclaim neuron scaling. Paper forward reset order, software surrogate, fixed-point update/optimizer differ; preserve D04/D11 and label extensions, not chip-exact. Independent direct sums on recorded compatible W1 traces agree to max 3.56e-15 across all matrices/devices. No blanket paper equivalence. Supplement and HDL still not fully independently verified.

New small follow-up `scripts/research/rsnn_eprop_paper_probe.py`, commit 5d440a4. 16 cases/device (both modes x hard/soft x clamp/no clamp x kappa 0/.5), equal surrogate amplitude .3, no noise, B1/I2/H3/C2/T4, independent scalar forward and direct finite sums with products of local clamp/reset gates, actual torch.zeros allocation shapes, exact boundary plus recurrent clamp discrimination. W1 prior evidence remains immutable; not a timing/peak-memory benchmark. Static review only, no execution here. Run on WSL:

```bash
git pull --ff-only
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_eprop_paper_probe.py --device "$dev" --output "/tmp/rsnn_p2d_paper_${tag}.json" || break
done
zip -j /tmp/rsnn_p2d_paper.zip /tmp/rsnn_p2d_paper_cpu.json /tmp/rsnn_p2d_paper_cuda.json
mkdir -p results/rsnn_performance/p2d
cp --update=none /tmp/rsnn_p2d_paper_cpu.json /tmp/rsnn_p2d_paper_cuda.json /tmp/rsnn_p2d_paper.zip results/rsnn_performance/p2d/
```

No new policy decisions or production modifications. P2d remains open; subsequent actual train-path freeze/no_grad checks and nonpositive surrogate policy require review before closure.


### P2d paper probe results and integration follow-up (2026-12-11)

[Measured eligibility shapes and recurrent clamp report](rsnn_performance_p2d_paper_results.md), commit 0eaef182. Both reports COMPLETE, 32 cases, 96 same-device gradient matrices exactly match independent direct finite sums. Forward v,z,y exact, probabilities <=5.56e-17. All eight zero-kappa mode pairs identical (matched amplitude .3), eight nonzero-kappa pairs hidden gradients differ, output exact. Cross-device max gradient discrepancy <=5.56e-17. Actual initial torch.zeros call shapes confirm Bellec soft filtered BHI/BHH vs Frenkel soft shared BI/BH, both hard post-specific BHI/BHH; no peak-memory inference. A03 recurrent clamp counterexample: same presynaptic spike, one postsynaptic neuron clamped at u=-1.25, v=-.5, other unmasked. Legacy eligibility [0,1,.5,.25] both; corrected [0,0,0,0] affected vs [0,1,.5,.25] unaffected. Bellec recurrent affected gradient .14801558795 -> 0, Frenkel .10406646671 -> 0 at kappa=.5. All 16 clamped cases input/recurrent discrepancies, outputs unchanged. No production correction. Core paper algebra and state shapes verified; full paper forward/HDL not established. General clamp/reset history cannot be represented by one shared presynaptic trace alone, though dense per-synapse storage is not proven the only exact representation. Paper-aligned baseline scope remains for user review.

New actual train integration harness `scripts/research/rsnn_eprop_train_probe.py`, commit fbfb685. Protocol in paper results report. 16 train cases/device (both modes x no frozen/one of three matrices frozen x graph/no_grad), 2 epochs, 7 samples, partial batches 4+3, T64/H12/I24/C6, quant8 FP64, synthetic validation and forbidden-test sentinel. Observe real train loop and Adamax step with pass-through instrumentation, gradients/graph flags, states, traces, RNG, losses and selected weights, CUDA live/peak memory; clear grads after measured training. No changes inside optimizer/forward or legacy freeze policy. Grad-disabled context covers entire train invocation, not only manual gradient calculation. Cases share process but explicit cleanup between cases; not an isolated timing benchmark. Fresh seven-sample fixture differs from W1. Script static review only, not executed here. Commands:

```bash
git pull --ff-only
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_eprop_train_probe.py --device "$dev" --output "/tmp/rsnn_p2d_train_${tag}.json" || break
done
zip -j /tmp/rsnn_p2d_train.zip /tmp/rsnn_p2d_train_cpu.json /tmp/rsnn_p2d_train_cuda.json
mkdir -p results/rsnn_performance/p2d
cp --update=none /tmp/rsnn_p2d_train_cpu.json /tmp/rsnn_p2d_train_cuda.json /tmp/rsnn_p2d_train.zip results/rsnn_performance/p2d/
```

P2d remains open, no approved speedup or R1, no production changes. Preserve original evidence.


### P2d actual train integration results (2026-12-11)

[Actual training evidence](rsnn_performance_p2d_train_results.md), commit e997012. Archive and member hashes computed from uploaded bytes. Both COMPLETE, 32 actual training cases, 128 optimizer updates, 64 graph/no_grad matched pairs exact for recorded gradients, masters, optimizer states, forward activity, batch order, losses, accuracy, selected weights and RNG. Every case has batch sizes 4,3,4,3; all gradients finite. All 24 frozen cases leave frozen weights unchanged/excluded from Adamax but assign and accumulate nonzero grads. CUDA graph live after step4 frozen input/recurrent 13.710/12.147 MiB Bellec, 11.616/10.835 Frenkel; no_grad after train 8.145 MiB all arms; explicit post-train gradient cleanup returns 8.140 MiB. Output-frozen own gradient has no graph even with graph enabled; no comparable progressive allocation growth. All-trainable cases stable across tested batches. No accepted speedup. Selected model tensors all requires_grad=False; inference snapshot semantics distinct from resume/freeze metadata (P2f).

A06/A23 integration follow-up: all first-epoch CPU/CUDA input/target hashes match, hidden spikes exact, gradient max abs <=4.55e-13, master <=6.67e-16, CPU RNG equal. All epoch-two input/target hashes differ and CPU RNG differs after updates, irrespective of mode/freeze/graph. Not matched-input numerical instability; do not extend A27 to these observations. Existing copy_layers() constructor initialization on model device after validation is strong candidate cause; isolate experimentally. New `scripts/research/rsnn_eprop_copy_rng_probe.py`, commit d48def8. Same seven-sample fixture, both modes/all-trainable/no_grad, legacy vs temporary torch.random.fork_rng around unchanged copy function, before/inside/after RNG, copied weights, existing train instrumentation. Four cases/device, 32 total updates; static review only, no execution here. No fix to copy noise or trainability semantics, no production changes. Commands:

```bash
git pull --ff-only
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_eprop_copy_rng_probe.py --device "$dev" --output "/tmp/rsnn_p2d_copy_rng_${tag}.json" || break
done
zip -j /tmp/rsnn_p2d_copy_rng.zip /tmp/rsnn_p2d_copy_rng_cpu.json /tmp/rsnn_p2d_copy_rng_cuda.json
mkdir -p results/rsnn_performance/p2d
cp --update=none /tmp/rsnn_p2d_copy_rng_cpu.json /tmp/rsnn_p2d_copy_rng_cuda.json /tmp/rsnn_p2d_copy_rng.zip results/rsnn_performance/p2d/
```

Proposed D12 pre-clamp eligibility gate, D13 no-grad e-prop, D14 omit frozen gradients while preserving fixed-weight math, D15 distinguish neuron-factorized Frenkel from extended dynamics and preserve algorithm distinction, D16 retain gradient sum/layer multipliers (normalization separate), D17 realized threshold surrogate normalization open including near-zero positive/zero/negative samples (no arbitrary floor, preserve Gaussian). Paper-forward/HDL scope remains for user review. No new decisions approved, P2d remains open, no R1/P2e/P3 authorization.


### P2d copy RNG isolation results (2026-12-11)

[Checkpoint-copy RNG isolation evidence](rsnn_performance_p2d_copy_rng_results.md), commit 9705bf4. Both COMPLETE, eight training cases, 32 updates. Reuploaded W1/paper/train archives match prior archive and member SHA256 checksums exactly (duplicates, not independent samples). All 16 copies preserve weight hashes; all eight isolated copies restore exact observed CPU/active CUDA RNG hashes. CPU copy consumes CPU RNG, CUDA copy consumes CUDA RNG. CPU legacy epoch-two batch order differs from all other arms; isolated CPU matches CUDA across all four batches, targets, CPU RNG and hidden spikes in both modes. Max matched gradient abs differences 2.842e-13 Bellec/3.411e-13 Frenkel; master <=6.662e-16; loss <=3.56e-15, accuracy histories exact. Causal intervention confirms A06/A23 mechanism in fixture, distinct from A27; supports D05/D07 already approved. No production correction. Initial P2d measurements complete; D12–D16 and D17 normalization still pending. D17 candidate nominal width/amplitude centered at realized threshold avoids singularity while preserving Gaussian draws; differs from sampled-relative width and requires user decision and tests. Paper-forward/HDL scope remains unresolved, no claim of chip equivalence. P2d not closed, no P2e/P3 or R1 approval. No new runs required before policy review.


### P2d approval and P2e authorization (2026-12-11)

User explicitly approved D12–D17 and continuation. P2d closed at initial synthetic measurement scope; published learning-rule algebra verified, no chip-exact ReckOn or complete paper-forward reproduction claim. D15 requires explicit distinction rather than permission to ignore clamp/reset derivatives. Approved policies:

| ID | Approved policy |
|---|---|
| D12 | Pre-clamp derivative gates the entire local eligibility update in both e-prop modes, including the direct input term (D11). |
| D13 | Disable unnecessary autograd during e-prop forward/manual gradient/update; preserve BPTT graph and verify parity. |
| D14 | Skip frozen gradient computation/accumulation while retaining fixed weights in forward and learning signal. |
| D15 | Explicitly distinguish neuron-factorized Frenkel (compatible shared soft-reset eligibility) from extended reset/clamp-aware Frenkel; preserve Bellec filtering versus Frenkel instantaneous hidden update. |
| D16 | Initially retain batch/time gradient summation and per-layer multipliers; normalization separate. |
| D17 | Center triangular surrogate on realized Gaussian threshold theta_t with fixed nominal positive width theta_0: max(0,1-abs(v-theta_t)/theta_0). Bellec amplitude .3/theta_0, Frenkel gamma; retain refractory gate and Gaussian distribution including nonpositive draws. Supersedes sampled-relative width/amplitude proposal; validate near-zero and negative sample cases before/after in P3. |

No P3 correction or R1 approval. Supplement/HDL not exhaustively audited; do not describe software as chip-exact, and separately scope such reproduction if needed. No accepted speedup.

P2e [protocol and source crosswalk](rsnn_performance_p2e_protocol.md), commit 9a5c274; AGENTS authorization 942503e. A05 differing allocation/simulation/filter lengths, asymmetric time rounding and unchecked negative/late indices. New A28 encoder/loader channel-base incompatibility: current RA-I and SA-II zero-based IDs preserved by producer, loader subtracts one. Historical file base/provenance unknown; do not infer actual historical impact from current source. A29 modern sigma-delta ON_spikes/OFF_spikes vs legacy nested events schema, and current producer empty stream shape (0,) vs loader Nx2 indexing. Existing one-taxel test uses one-based IDs, even 8ms/1ms and safe interior events. A17 validation/zip truncation, A18 source/session provenance and membership fingerprint limitations, A15 delayed_output overwritten. Preserve original data and no real test-set access. Candidate half-open floor and nearest-even policies not approved. New isolated `scripts/research/rsnn_data_probe.py` commits 5d29cb1/1472785. Synthetic CPU-only boundary/schema cases, actual NNI encoder integration from generated raw DataFrame, silent producer and unique trial-ID split tests for both validation modes. Report expected legacy exceptions as observations, no production fallback. One descriptive loader time per case, no speedup; later repeated matched measurements before corrections. Static review only, not executed here. Commands:

```bash
git pull --ff-only
poetry run python scripts/research/rsnn_data_probe.py --output /tmp/rsnn_p2e_initial.json
zip -j /tmp/rsnn_p2e_initial.zip /tmp/rsnn_p2e_initial.json
mkdir -p results/rsnn_performance/p2e
cp --update=none /tmp/rsnn_p2e_initial.json /tmp/rsnn_p2e_initial.zip results/rsnn_performance/p2e/
```

P2e remains active. Before closure review historical trusted schema/base provenance and intended time origin/bin policy, input validation, split identity and group-level independence. No claims of actual group leakage or historical training invalidity. No P2f/P3 authorization or R1. All production code unchanged.


### P2e initial results and D18 indexing requirement (2026-12-15)

User explicitly requires zero-based indexing throughout. D18 approved: canonical taxel, channel, feature, class, neuron, timestep and trial IDs and numeric diagnostic labels zero-based; external hardware address spaces explicit mappings; one-based historical files converted only at a provenance-backed declared import boundary, never silently or by guessing minimum ID. Validate integer IDs/bounds; do not rewrite originals. AGENTS update 4a65354. No production change authorized.

[Initial measured data evidence](rsnn_performance_p2e_initial_results.md), commit cc012da. Uploaded archive and member SHA256 verified. COMPLETE, no harness errors, 42 boundary/schema cases (7 observed loader exceptions), 3 actual producer cases (2 loader exceptions), 16 split runs. A28 actual RA/SA encoder generates 42 zero-based events (36 FA/6 SA), loader retains 28, loses taxel0 and shifts remaining IDs; six-event marker fixture confirms exact shift. Historical file base unknown; do not generalize 33.3% loss. A29 current sigma-delta outputs ON_spikes/OFF_spikes, loader KeyError events; silent producer shape (0,) fails, proper (0,2) works. A05 allocation/simulation length mismatch, missing partial final bin, negative indices wrap, valid sigma end events may throw or enter unsimulated bin. A17 duplicate/negative/out-of-range/empty selections inconsistent, fractional IDs truncated, unknown encoding accepted, zip truncation and excluded malformed records confirmed. A15 delayed_output=3 overwritten None. A18 all synthetic split coverage/alignment and fixed-seed replay pass; channel reorder changes tensor hashes but not membership fingerprint; synthetic group overlap not evidence of real leakage. Floor vs nearest grid, boundary/partial duration, validation, provenance/group policy and delayed window not yet approved.

Additional source crosswalk: neuron-model producer flatnonzero, CLI selected_channels and class indices zero-based, input copies tile features; debug plot spike_ch+1 presentation mismatch; circuit exporter reverse-order local-to-global mapping starts at zero; fixed clock address7 overlaps assigned neuron address for >=8 neurons (protocol ambiguity, not confirmed hardware failure). Builder len(selected_channels) fails for None. New isolated `scripts/research/rsnn_index_probe.py`, commit 1ca3e52. 36 synthetic marker configurations (three format/base arms x four ordered selections x three copy counts), actual expanded features and hidden projection compared to independent physical mapping, and actual exported one-hot events roundtrip for sizes [3,2] and [6,12]. Record clock-address overlap separately from index correctness; no hardware protocol change. Optional explicit trusted local pickle provenance report, SHA256, schema, per-stream ID histogram, invalid ID counts under both base hypotheses, empty/malformed shapes; inspect only event records belonging to declared G–L stratified train/validation split (seed42 default), never inspect held-out event contents or export membership/events. Declared split is not verified historical membership; only use matching known split parameters and trusted locally generated file, otherwise synthetic-only. File hash must be matched to historical run manifests before attributing impact. No untrusted pickle loading. No full repository-wide runtime audit yet. Static review only, not executed here. Commands:

```bash
git pull --ff-only
poetry run python scripts/research/rsnn_index_probe.py --output /tmp/rsnn_p2e_index.json
# If trusted historical file is available and declared split matches:
# poetry run python scripts/research/rsnn_index_probe.py --trusted-file data/100Hz/mechanoreceptor_encoded.pkl --letters G H I J K L --split-seed 42 --output /tmp/rsnn_p2e_index_provenance.json
zip -j /tmp/rsnn_p2e_index.zip /tmp/rsnn_p2e_index*.json
mkdir -p results/rsnn_performance/p2e
cp --update=none /tmp/rsnn_p2e_index*.json /tmp/rsnn_p2e_index.zip results/rsnn_performance/p2e/
```

No P2f/P3 authorization or R1 approval, no production changes. P2e remains active. Prioritize historical data compatibility and D18 regression coverage before any correction or optimization.


### P2e indexing evidence and additional policy approvals (2026-12-15)

[Roundtrip and historical file evidence](rsnn_performance_p2e_index_results.md), commit 8d989c7. Both uploaded reports COMPLETE, no errors; repeated same 36 synthetic feature configurations, not independent samples. All input copies and actual hidden projection match actual loader input; all 12 zero-based mechanoreceptor cases fail physical oracle, all 12 one-based and all 12 nested zero-based sigma cases pass. Both circuit sizes and all four layer roundtrips pass reversed-address mapping and times using known writer row order; address7 overlaps hidden local10 in [6,12], protocol ambiguity carried to P2f. No arbitrary-stream decode claim.

Actual file mechanoreceptor_encoded.pkl SHA256 cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02, 280212237 bytes. Declared G–L seed42 split 840 train/240 validation, all inspected IDs integer 0..11, both streams contain 0, no empty/malformed records, zero invalid under zero-based base. FA 592862 rows, ID0 8400; SA 526856 rows, ID0 2789; total 1119718, ID0 11189 (~1.00%). Legacy drops ID0 before binning and shifts other IDs, FA11/SA23 empty with full selection. Actual pre-binning source evidence, not measured tensor loss or accuracy impact. Historical runs using exact file and L0 affected, verify historical identity separately. Preserve artifacts; do not invalidate relative HPO results automatically. User confirms local raw displacement files data/100Hz/data_braille_letters_0.0.pkl and data_braille_letters_0.000125.pkl, as encoder scripts use. Other encoded files available locally. No real held-out event contents inspected.

User explicitly agreed A17, A29 and dataset splitting/reproducibility recommendations; document as D19 strict input validation, D20 explicit versioned schema compatibility and canonical empty streams, D21 distinct dataset/preprocessing/ordered membership identities, fixed-seed stratified baseline and preserved source identifiers. See detailed scope in index results; temporal/window policy and group-aware independent unit not assumed approved. AGENTS update 95c54b8. No production authorization.

New `scripts/research/rsnn_data_impact_probe.py`, commit 5bfa8df. Trusted local file only; declared train and validation membership, chunk16; actual L0 preprocessing observed at pre-split boundary via capture of tensors from subset (does not invoke second split or access original held-out features), independent L0 raster checked exactly per record, index-only diagnostic preserves legacy time grid, index+floor candidate uses half-open bounds and Decimal(str(seconds)) for diagnostic arithmetic. Aggregate occupied bins, channel/time rejection, collisions, changed coordinates, retained physical-coordinate equivalence and counts by feature, no raw events or membership exported. Separate raw-file metadata only: content SHA256, keys, trial/label counts and equality to encoded label counts, no original raw sensor values inspected or re-encoding. Counts do not prove source-to-trial mapping or acquisition group independence. Static review only, not executed here. Default config matches prior 3700ms/1ms G–L seed42; adjust only for known historical settings. Commands:

```bash
git pull --ff-only
poetry run python scripts/research/rsnn_data_impact_probe.py --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl --trusted-raw data/100Hz/data_braille_letters_0.0.pkl data/100Hz/data_braille_letters_0.000125.pkl --letters G H I J K L --split-seed 42 --output /tmp/rsnn_p2e_impact.json
zip -j /tmp/rsnn_p2e_impact.zip /tmp/rsnn_p2e_impact.json
mkdir -p results/rsnn_performance/p2e
cp --update=none /tmp/rsnn_p2e_impact.json /tmp/rsnn_p2e_impact.zip results/rsnn_performance/p2e/
```

No P2f/P3 or R1 approval. P2e remains active. All production code and datasets unchanged.


### P2e real binned-input impact results (2026-12-15)

[Real data impact and raw recording metadata](rsnn_performance_p2e_impact_results.md), commit 3345216. Uploaded ZIP/member checksums verified, COMPLETE, no errors. Same encoded file hash cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02, declared G–L seed42 840/240 train/validation, all 12 taxels, 3700ms/1ms. All 1080 independent legacy rasters exact against actual loader. Raw rows 1119718; legacy occupied bins 1098502, index-only 1109636 (+11134, +1.01356%), 1773408 binary entries changed across all 1080 samples. No collisions. Legacy rejects 11189 channel-zero rows; 55 would also be rejected by time grid, leaving 11134 recovered (8364 FA/2770 SA). Reverse erroneous shift and every retained physical coordinate matches exactly. Legacy FA11/SA23 always empty; corrected physical taxel11 contains 11706/9237 bins. Zero-based floor candidate exactly equals index-only candidate on all inspected records at this resolution; A05 synthetic boundary and other encoding issues remain valid. No accuracy/HPO impact established, no legacy checkpoint migration approved, no historical membership/file attribution without matching manifests. Single aggregate chunk timings descriptive only. No original held-out feature inspection or evaluation.

Both trusted original raw displacement files contain 2700 trials (100/class), combined 5400 and 200/class match full encoded label counts exactly; distinct SHA256 recorded in report. Raw schema experiment_name, letter, repetition, perturbation, timestamp, taxel_data, robot_state_data; current encoding discards acquisition identifiers. No verified raw-to-encoded row mapping, recording-group independence, or actual metadata-value analysis; no raw sensor values inspected. Preserve immutable source provenance and group metadata in future encodings.

Proposed D22 unified half-open floor time grid, N=ceil(T/dt), fixed dt/horizon N*dt including partial final observation bin, crop finite late events with accounting, reject invalid negative/nonfinite timestamps, explicit origin and binary collision policy. D23 preserve explicit delayed_output (None or positive window <=N), consistent classification across train/validation/inference, earlier history retained, legacy 0 handling explicit. D24 source-to-encoded provenance with original file hashes/row IDs and acquisition metadata, group-aware splits only after recording protocol/independent-unit review and explicit approval; keep current stratified baseline and no silent resplit/test tuning. D18–D21 already approved; D22–D24 pending. P2e initial measurements complete, request closure and P2f authorization; group-scope review may carry forward as pre-reference gate, not evidence of real leakage. P2f includes feature-map/preprocessing identity and safe legacy checkpoint compatibility. All production code and data unchanged.


### P2e partial policy approval and D23 code review (2026-12-15)

User explicitly approved D22 unified half-open floor binning and D24 recording provenance, specifying provenance is for the record only and never used in learning. D23 remains open: user considers delayed output relevant primarily to e-prop learning; possible BPTT extension not main objective, requested code review and discussion. AGENTS update f6b94f2. [Detailed D23 source crosswalk and proposed decision](rsnn_performance_p2e_delayed_output_review.md), commit a319cf2. D24 record-only invariant: model-facing samples remain encoded tactile features and class targets; no acquisition/source metadata, robot state, displacement, trial ID, repetition or perturbation used as model inputs, targets, conditioning, weights, loss, eligibility or optimizer signals; no implicit change of split/order/RNG. Group-aware split design requires separate explicit approval.

D23 source review: loader forces None; both e-prop modes build complete history and gate all three gradient contributions to final K timesteps; e-prop monitored NLL uses late summed probabilities, not its manual gradient objective. BPTT already supports late classification loss programmatically, with full-trial hidden regularizers and full BPTT history; both evaluation modes apply same generic late-window helper; activity recorder returns complete traces. Existing tests cover delayed e-prop history (full .45 vs last-step .15) and final-window evaluation for both modes. No dedicated CLI argument identified. Proposed separate supervision and readout concepts: default full trial; e-prop final K error contributions while retaining complete causal state; decide final-K versus full-trial prediction/selection with user (recommend matching supervised interval); BPTT default full, decide explicit compatibility for existing programmatic late loss rather than silent removal or ignored configuration. Validate integer K in [1,N] or None, legacy zero handling explicit. No new experiment executed, no changes to production code or tests, no P2e closure/P2f authorization.


### D23 approval and publication review (2026-12-15)

User approved e-prop delayed supervision with full eligibility history from t=0, task error/assignment only in final K steps, same final-K classification window. BPTT separate, full trial default, preserve explicitly requested legacy late-loss capability without automatic propagation of e-prop settings. [Publication review and final D23 semantics](rsnn_performance_p2e_delayed_output_review.md), commit 5a1f360. Bellec Results Fig. 3b and Supplement S3.4 confirm late decision supervision (150ms; example 2250ms trial, variable delay in protocol); ReckOn Fig. 1 shows early traces and late learning signals; paper regularization and optimizer conventions distinct. Supplement text accessible, screenshot unavailable. Our Braille summed-softmax readout and separate interface remain project choices, not exact paper reproduction. No new runtime tests, no production edits. P3 tests include full history, all matrices, boundary K, early/late contradictory predictions, config persistence, BPTT separation and explicit compatibility. All 24 policy decisions approved at initial scope; P2e ready for closure, P2f authorization pending. No R1.


### P2e closure, consolidated correction register and P2f authorization (2026-12-15)

User explicitly approved P2e closure and continuing. D01–D24 approved. AGENTS authorization 2958fec. User specifically requested assurance that all changes including zero-vs-one indexing are documented. [P3 consolidated correction and disposition register](rsnn_performance_p3_correction_register.md), commit bb435c6, crosswalks A01–A29, approved policies, remaining investigations and mandatory regression/acceptance gates. A28/D18 dedicated unchecked checklist includes physical taxel0 and last, canonical/declared legacy import base, both streams and feature selection/copies, actual 1080-record evidence, downstream diagnostic labels, explicit address maps, checkpoint map identity and legacy run labeling. A29/D20, D22/D23/D24 and all other known findings retained. No known finding considered fixed merely because measured/approved; append new findings, review all dispositions before R1. Not an exhaustive guarantee of undiscovered bugs. P3 production edits remain separately gated.

[P2f protocol](rsnn_performance_p2f_protocol.md), commit 8a61d40. Initial stage P2f.1 uses `scripts/research/rsnn_quant_precision_probe.py`, commit 7953bd3. Synthetic only, 56 top-level cases per device (45 quantizer dtype/bit arms including None, 6 reductions/Adamax arms, 4 connectivity cases, 1 normalization). Quantizer compares exact rational rounding on stored inputs and FP64 working arithmetic, cast to destination dtype; sampled distinct outputs not exhaustive codebook cardinality. Includes clipping, binary zero, adjacent half ties, STE and nonfinite inputs. Actual BPTT diagonal-only intervention with bits None/1/3/8, scalar masked forward oracle, all gradients, master/Q/active representation, actual NPZ exporter and debug table, telemetry diagonal-only deltas. FP16/32/64 count sums near 2048/3700, classification ties, probability reductions, zero/tiny-gradient Adamax two-step scalar reference. No real data, no actual training precision claim; per-case exceptions/nonfinite recorded without fallback; no accepted speedup. Statically reviewed, not run here. Initial commands:

```bash
git pull --ff-only
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_quant_precision_probe.py --device "$dev" --output "/tmp/rsnn_p2f_quant_precision_${tag}.json"
done
zip -j /tmp/rsnn_p2f_quant_precision.zip /tmp/rsnn_p2f_quant_precision_cpu.json /tmp/rsnn_p2f_quant_precision_cuda.json
mkdir -p results/rsnn_performance/p2f
cp --update=none /tmp/rsnn_p2f_quant_precision_cpu.json /tmp/rsnn_p2f_quant_precision_cuda.json /tmp/rsnn_p2f_quant_precision.zip results/rsnn_performance/p2f/
```

P2f follow-ups: actual learning-path precision matrix only after primitive review; persistence A09/A13 and D08 safe checkpoint, feature/class-map compatibility (including A28), optimizer/RNG and warm-start distinction; A26 trace/prediction realization, A19 nonfinite and failed batches, A14 metric/debug axes; hardware clock/address conflict remains separate protocol issue. P2g full profiles and other outstanding dispositions gated. No production changes, no R1.


### P2f.1 primitive results and learning-path follow-up (2026-12-15)

[Quantization, connectivity and precision evidence](rsnn_performance_p2f_quant_precision_results.md), commit 3e428df. Uploaded archive integrity/checksums verified; both COMPLETE, 112 top-level cases, zero exceptions. Triton CUDA helper compilation warning about _POSIX_C_SOURCE redefinition was nonfatal in this run. All 90 quantizer arms finite for finite inputs and STE gradient exact. 80/90 equal exact rational oracle at destination dtype; FP64 rounding deviations <=2.23e-16, CPU/CUDA output hashes match 37/45 arms. High-bit sampled distinct output counts do not establish exhaustive grid cardinality. Binary quantizer maps NaN to -1 and infinities to endpoints, so finite proxies can hide invalid masters (A19/A20). No wrong ordinary codebook demonstrated. All eight diagonal-only connectivity pairs have exact traces and gradients, recurrent diagonal gradient zero, active matrix unchanged; exported Q differs, telemetry claims .5 changed fraction in quantized arms versus zero active change. NPZ/debug table roundtrips verify unmasked diagonal (A07). No deployment failure claimed. FP16 native count reductions create two artificial ties in targeted four-sample fixture (50% deterministic vs 100% FP32/64, expected FP16 75%); wider reduction exact. This fixture uses long counts not necessarily attainable with default refractory=3; not actual dataset accuracy. FP16 Adamax eps1e-8 underflows to zero; two NaN master entries first update despite finite gradient, both devices, additional moment underflow. FP32/64 finite; FP64 scalar master updates exact. Pure FP16 training unsafe at current settings, not yet approved precision-policy change. See report for probability reductions and complete numeric scope.

New `scripts/research/rsnn_learning_precision_probe.py`, commit 49613db. P2f.1b uses W1 synthetic B4/T64/H12/I24/C6, 8-bit, seed42, hard reset, clamp-1, refractory3, zero-percent noise, LR .07944159; BPTT linear anchor and exponential control, Bellec/Frenkel exponential, native FP64/32/16, 12 arms/device, up to three updates/arm (stop at nonfinite or exception). Same generated FP64 fixture cast to each dtype, identical binary input and labels, cast initial masters/proxies explicitly recorded. BPTT graph preserved; e-prop no_grad diagnostic per D13 evidence, not production change. Uses actual run_snn/grads_batch/Adamax through prior noise-probe update function. Native dtype and FP64 score reductions, full traces and gradients, master/Q/state, peak allocation and descriptive timing, within-device comparisons to matching FP64 arm. Differences after earlier updates are trajectory comparisons, not fixed-state precision error. No mixed precision, epsilon change or fallback. No real data/test access. Static review only, not executed here. Commands:

```bash
git pull --ff-only
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_learning_precision_probe.py --device "$dev" --output "/tmp/rsnn_p2f_learning_precision_${tag}.json"
done
zip -j /tmp/rsnn_p2f_learning_precision.zip /tmp/rsnn_p2f_learning_precision_cpu.json /tmp/rsnn_p2f_learning_precision_cuda.json
mkdir -p results/rsnn_performance/p2f
cp --update=none /tmp/rsnn_p2f_learning_precision_cpu.json /tmp/rsnn_p2f_learning_precision_cuda.json /tmp/rsnn_p2f_learning_precision.zip results/rsnn_performance/p2f/
```

P2f remains active; A07/A19/A20 policy review pending, safe persistence/feature-map compatibility and monitoring follow-ups still required. No speedup, new scientific policy, production correction or R1 approval.


### P2f.1b verified learning precision results and D25 (2026-12-15)

[Learning precision evidence](rsnn_performance_p2f_learning_precision_results.md), commit 22cfcd8. Uploaded ZIP read directly, SHA256 and member checksums recorded, integrity OK. Both COMPLETE, no harness errors, 24 finite updates each FP64 and FP32; all eight FP16 arms fail first update despite finite gradients. Nonfinite masters input/rec/out 0/24/7 linear BPTT, 0/23/7 exponential BPTT, 0/26/6 each e-prop, both devices. Exponential BPTT and both e-prop modes have identical hidden spikes and all 8-bit code indices across FP32/64 within each device for three updates; max gradient relative L2 1.980e-6 exponential BPTT, 2.315e-7 Bellec, 2.182e-7 Frenkel. Legacy linear CPU gradient discrepancy up to .806732 relative L2, one hidden spike and 62 code indices differ at third update; CUDA linear same codes/spikes in this fixture. Consistent with prior A27 near-zero discontinuity, not exclusive causal proof. Repeat after D09. Small GPU memory/timing observations not accepted speedup.

User explicitly chose FP32 as standard. D25 approved default direction for corrected training/inference, retain explicit FP64 verification/compatibility; production default changes P3-gated. AGENTS 5960e92, consolidated acceptance register a1ce57f. Keep FP64 historical baselines and add matched FP32 L0 and corrected FP32 profiles. No silent checkpoint casts or TF32/autocast/quantizer working dtype change. Pure FP16 rejection/mixed precision and precise accumulation policy pending review. P2f.1 complete at initial scope; next P2f.2 persistence/inference including A28 feature-map identity and D25 dtype identity, then P2f.3 monitoring/failure handling. A07/A19 remaining policy decisions pending. No new runtime run requested in this turn, no production changes or R1 approval.


### P2f.2 checkpoint and inference diagnostics (2026-12-15)

User authorized continuation. D01–D25 approved, P2a–P2e closed, P2f active. [Executable protocol](rsnn_performance_p2f_protocol.md), commit 0c95a38. Source review confirms actual inference helper retains existing serialized dynamics while params control other runtime choices, moves but does not resize existing refractory capacity, and uses default torch.load despite legacy full-object serialization. Actual training resume applies weight arrays after shape checks, creates fresh optimizer; no feature/class identity or finite master validation. A28 and D25 mandatory checkpoint compatibility gates remain. New `scripts/research/rsnn_checkpoint_probe.py`, commits 3491996/1b0a204, 14 synthetic cases/device, FP32/64, three learning modes. Actual default inference helper and separately explicit trusted diagnostic on self-generated files only, requested dynamics/dtype/quantization/algorithm/batch conflicts, selected snapshot metadata. Actual apply_resume_weights on incompatible same-shape feature/class maps, wrong shape and nonfinite master; marker projection. Research-only tensor/config weights_only=True checkpoint at update boundary with optimizer and CPU/active CUDA RNG, compare uninterrupted vs restored vs fresh optimizer warm start under matching input order. No automatic fallback, full training resume guarantee or final schema approval. No real data/test access. Static review only, not executed here. Commands:

```bash
git pull --ff-only
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_checkpoint_probe.py --device "$dev" --output "/tmp/rsnn_p2f_checkpoint_${tag}.json"
done
zip -j /tmp/rsnn_p2f_checkpoint.zip /tmp/rsnn_p2f_checkpoint_cpu.json /tmp/rsnn_p2f_checkpoint_cuda.json
mkdir -p results/rsnn_performance/p2f
cp --update=none /tmp/rsnn_p2f_checkpoint_cpu.json /tmp/rsnn_p2f_checkpoint_cuda.json /tmp/rsnn_p2f_checkpoint.zip results/rsnn_performance/p2f/
```

P2f.3 monitoring and failure handling pending. No production edit, new D approval or R1.


### P2f.2 checkpoint evidence and P2f.3 monitoring (2026-12-15)

[Checkpoint results](rsnn_performance_p2f_checkpoint_results.md), commit 6cefe82. Uploaded archive and members read directly, SHA256 recorded, ZIP integrity OK, both COMPLETE 14 cases each, no top-level errors. All 12 default inference loads UnpicklingError; explicit trusted matching reloads exact traces/scores, selected copies lose noise and all trainability flags. All 12 larger-batch forwards fail saved counter capacity4 vs requested5; smaller batch works. Conflicting dynamics ignored in saved layer attrs, BPTT traces unchanged 4/4, e-prop readout uses requested beta and changes traces 8/8. Explicit dtype, quantization and algorithm variants run but do not establish coherent semantics or equivalence. All eight incompatible feature-map and four class-order applications accepted by shape-only resume, four wrong shapes rejected, four NaN injections accepted; marker projections differ. All 12 tensor/config weights_only=True update-boundary roundtrips exactly match uninterrupted next update across all recorded fields; all 12 warm starts reproduce forward/gradients but differ in updated master/Q and Adamax state. All 48 updates finite. Same device/environment, synthetic boundary only, not full training continuation. D08 proposed versioned format and separate inference/warm-start/optional continuation; explicit compatibility and conversion policy still requires user review. No new D approvals.

[Monitoring protocol](rsnn_performance_p2f_protocol.md), commit 4ac1603. New `scripts/research/rsnn_monitoring_probe.py`, commit 1dc3eaf, 13 top-level cases/device. FP32 CPU/CUDA, W1, all three modes. A19 synthetic middle-batch exception and NaN fault injection across five evaluator policies, actual binary network with NaN master; A26 actual separate prediction/trace forwards with no noise versus 30% nominal threshold noise, full/partial batch and late e-prop window, captured hashes/scores and predictions, actual circuit exporter on synthetic legacy NPZ keys (positive probability interpreted as event risk), refractory mask availability. A14 independent reporting formula demonstration and source crosswalk, not runtime debug-log check. DataLoader workers0 diagnostic, no throughput claim, no real held-out data or hardware operation, no full CLI invocation. Static review only, not executed here. Commands:

```bash
git pull --ff-only
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_monitoring_probe.py --device "$dev" --output "/tmp/rsnn_p2f_monitoring_${tag}.json"
done
zip -j /tmp/rsnn_p2f_monitoring.zip /tmp/rsnn_p2f_monitoring_cpu.json /tmp/rsnn_p2f_monitoring_cuda.json
mkdir -p results/rsnn_performance/p2f
cp --update=none /tmp/rsnn_p2f_monitoring_cpu.json /tmp/rsnn_p2f_monitoring_cuda.json /tmp/rsnn_p2f_monitoring.zip results/rsnn_performance/p2f/
```

No P2f closure, P2g or P3 authorization, production edits or R1 approval.


### P2f.3 monitoring evidence and final policy review (2026-12-15)

[Monitoring results and D26–D31 proposals](rsnn_performance_p2f_monitoring_results.md), commit 3e0282d; [correction register](rsnn_performance_p3_correction_register.md) update 9bafb8c. Uploaded archive read directly, SHA256 and member checksums recorded, integrity OK. Both COMPLETE, 26 top-level cases, no errors. 150 fault/control evaluations: 30 clean all correct, 96 faulty strict/expected/diagnostics raise, all24 faulty nonstrict return numeric accuracy including 100% on 3/5 samples after failed batch, .8 with readout NaN, 1 with hidden voltage/spike NaN. Actual binary network with NaN input master passes strict expected diagnostics all six cases (BPTT .25, e-prop0). A19 confirmed; finite outputs insufficient. All12 separate evaluation/trace pairs EXACT hashes, scores and predictions; expected fork_rng restores initial RNG, same batch order and deterministic ties, hence replay same noise realization in this fixture. Do not claim observed mismatch or general consistency. Carry non-forking/intervening RNG/independent-draw baseline before A26 correction. Actual e-prop output probability archive accepted by circuit exporter; 384 non-clock events for sample0 in all8 e-prop cases (64x6), versus 2/3 real BPTT events. A26 confirmed representation/export defect; no hardware failure claim. Hidden refractory masks available internally but not returned in six arrays. A14 formula fixture unweighted mean2 vs sample-weighted1.4; wrong debug axis [1,1] vs [1.5,1.5]; source shows unquantized post-update readout projection. Actual training-log baseline still needed before correction, don't alter batch-dependent regularizer objective.

Proposed D26 distinguish master/Q/active mask, active-only recurrent telemetry and explicit deployment connectivity; D27 all-mode failure handling and finite validation, FP32 standard with explicit FP64, reject pure FP16 training, safe count/score reductions and separate precision opt-ins; D28 versioned safe inference and warm-start format, saved scientific settings authoritative, runtime capacity/device adjustable, explicit identity/override/migration checks; D29 initially defer full continuation implementation, retain extensible schema and feasibility evidence, separate approval if in R1; D30 reporting axes/aggregation and pre-update effective projection without objective change; D31 same-realization predictions/activity, distinct probability vs emitted spike representation and reject unsupported readout spike export. All pending explicit user approval; detailed scope in results report. D01–D25 approved. Initial P2f measurements complete; P2f closure/P2g authorization pending. P2g realistic matched FP32 L0 profiles, A16 and A24 review, A14/A26 targeted runtime baselines as needed. No production edits or R1 approval.


### P2f closure and P2g authorization (2026-12-15)

User explicitly approved D26, D27, D28, D29, D30, D31 and requested P2f closure and P2g. D01–D31 approved. AGENTS 913609d, approved monitoring policy 78618be, correction register 6a4c650. D29 full interrupted-training continuation deferred until after R1. A07/A19/A20/A13/A28/A14/A26 requirements are mandatory and not implemented. P2g carries outstanding runtime baseline checks. No P3 authorization.

[P2g protocol](rsnn_performance_p2g_protocol.md), commit b6e9d99; new `scripts/research/rsnn_realistic_profile.py` commit d1eb6ef. Actual unchanged L0 train() with verified real G–L dataset, declared seed42 train840/validation240 only, exact P2e file hash and occupied bins enforced, legacy shifted FA/SA input retained. Chunked pre-split loader capture avoids rasterizing held-out records, test sentinel. FP32 B128/T3700/I24/H12/C6, 8bit, tau60ms, hard reset/clamp-1/ref3/noise0, matched CPU-generated masters, lr .07944159, BPTT L1=.0015/L2=.01, actual DataLoader4 workers, expected accuracy and strict training, telemetry on, interval0, two epochs. Graph-enabled native e-prop. Separate process per device/mode, native per-epoch timings, total synchronized wall time, callback memory and hashes, GPU before/after status, no statistical speedup claim. CPU/GPU BPTT linear first, then exponential/Bellec/Frenkel subject to recorded resource limits; no automatic OOM fallback. Static review only, not executed here. Initial commands:

```bash
git pull --ff-only
mkdir -p results/rsnn_performance/p2g
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_realistic_profile.py --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl --device "$dev" --mode bptt_linear --epochs 2 --output "/tmp/rsnn_p2g_bptt_linear_${tag}.json"
done
zip -j /tmp/rsnn_p2g_bptt_linear.zip /tmp/rsnn_p2g_bptt_linear_cpu.json /tmp/rsnn_p2g_bptt_linear_cuda.json
cp --update=none /tmp/rsnn_p2g_bptt_linear_cpu.json /tmp/rsnn_p2g_bptt_linear_cuda.json /tmp/rsnn_p2g_bptt_linear.zip results/rsnn_performance/p2g/
```

P2g remaining: synchronized phase/kernel profiling; A14 actual partial-batch training log and pre-update projection; A26 non-forking/intervening RNG discrimination; A16 synthetic HPO test-gating and A24 early-stop behavior review. See protocol. No real test evaluation, production edits or R1.


### P2g.1 realistic linear BPTT results (2026-12-15)

[Accepted baseline report](rsnn_performance_p2g_bptt_linear_results.md), commit 5cf47f1. User requested document and continue if accepted. Uploaded ZIP directly inspected, integrity and hashes recorded. Both COMPLETE, two epochs x seven updates/device, no errors, finite final masters. Exact matching dataset hash, train/validation ordered unique/disjoint membership, FP32 tensors, labels, occupied bins and initial master/Q hashes. Native CPU/CUDA total wall246.123/236.095s (1.04247x ratio), optimization239.340/206.349s, validation6.638/29.445s (CUDA4.43565x slower). CUDA epoch peak allocated375.132/375.787MiB, reserved484MiB both. Single trajectories, no statistical speedup claim. Epoch1 Q hashes match all three matrices despite different master hashes; epoch2 Q differ. CPU RNG differs after epoch1, batch order not recorded, do not attribute exclusively to numerical precision. CPU validation26.0417% both epochs, selects second on tie; CUDA26.0417/25.9722%, selects first. A14 actual runtime classification batch-mean vs sample-weighted online NLL discrepancy confirmed (CPU epoch2 9.610910 vs10.038220, CUDA10.817369 vs11.213289); debug axis/projection targeted baseline still needed. All prior policies remain mandatory; no production edits or R1 approval.

Next runs use unchanged harness, same data/weights/configuration except learning mode and its required decay; native e-prop graph, no automatic fallback. One mode/device per process, sequential laptop WSL. Commands:

```bash
git pull --ff-only
mkdir -p results/rsnn_performance/p2g
for mode in bptt_exponential bellec frenkel; do
    for dev in cpu cuda:0; do
        tag=${dev%%:*}
        poetry run python scripts/research/rsnn_realistic_profile.py --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl --device "$dev" --mode "$mode" --epochs 2 --output "/tmp/rsnn_p2g_${mode}_${tag}.json"
    done
done
zip -j /tmp/rsnn_p2g_remaining_modes.zip /tmp/rsnn_p2g_{bptt_exponential,bellec,frenkel}_{cpu,cuda}.json
cp --update=none /tmp/rsnn_p2g_{bptt_exponential,bellec,frenkel}_{cpu,cuda}.json /tmp/rsnn_p2g_remaining_modes.zip results/rsnn_performance/p2g/
```

If a configuration fails, retain its ERROR JSON and console error; do not silently reduce workload or disable autograd. No real held-out evaluation. P2g remains active; P3 separately gated.


### P2g.1 remaining mode results and final diagnostics (2026-12-15)

[Remaining mode results](rsnn_performance_p2g_remaining_modes_results.md), commit f2c8ec7. Uploaded ZIP directly inspected, integrity/hash checks recorded. All six remaining mode/device arms COMPLETE, 84 updates, finite final masters. Full ordered split records, input/label hashes and initial master/Q hashes match across six; P2e and linear baseline dataset/input identities match. Two-epoch wall CPU/CUDA: exp BPTT251.177/216.839s, Bellec51.323/124.764s, Frenkel42.245/123.280s; linear246.123/236.095s. GPU peak allocated exp375.79MiB, Bellec1902.34MiB, Frenkel1143.55MiB; all fit. CPU faster for e-prop, GPU validation slower in all four configurations. All epoch1 Q hashes match within modes across device despite differing masters; epoch2 differs except exp recurrent Q. CPU RNG differs after each epoch, individual order not recorded. No statistical speedup, causal attribution or learning-rule efficacy claim. A14 loss aggregation mismatch persists. Eight P2g.1 arms complete, accepted as descriptive baseline. No production edits.

Final executable protocol d1d6ae0; phase harness 47978a3, audit harness 85c23aa. Phase: one warmup, three matched fresh-state updates on first128 actual train records at T3700, sync timings forward/loss+gradient/optimizer, graph-enabled e-prop, separate matched unprofiled/profiled T256 prefix operator aggregates to bound cost. Isolated update helper, not full training-loop timing. Audit: actual debug logs vs independent correct pre-update projection and axes, expected replay control vs non-forking and intervening RNG for all modes, actual early-stop control flow with synthetic accuracy schedules, actual HPO aggregate test gating with synthetic metrics. No real held-out access or external experiment. Both new scripts statically reviewed, not run here. Commands:

```bash
git pull --ff-only
mkdir -p results/rsnn_performance/p2g
for mode in bptt_linear bptt_exponential bellec frenkel; do
    for dev in cpu cuda:0; do
        tag=${dev%%:*}
        poetry run python scripts/research/rsnn_phase_profile.py --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl --mode "$mode" --device "$dev" --output "/tmp/rsnn_p2g_phase_${mode}_${tag}.json"
    done
done
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_final_audit_probe.py --device "$dev" --output "/tmp/rsnn_p2g_audit_${tag}.json"
done
zip -j /tmp/rsnn_p2g_final.zip /tmp/rsnn_p2g_phase_{bptt_linear,bptt_exponential,bellec,frenkel}_{cpu,cuda}.json /tmp/rsnn_p2g_audit_{cpu,cuda}.json
cp --update=none /tmp/rsnn_p2g_phase_{bptt_linear,bptt_exponential,bellec,frenkel}_{cpu,cuda}.json /tmp/rsnn_p2g_audit_{cpu,cuda}.json /tmp/rsnn_p2g_final.zip results/rsnn_performance/p2g/
```

Retain unexpected error reports, no automatic fallback. P2g remains active; final A16/A24 decision review and explicit P3 authorization required. No additional full epochs planned absent new issue. No R1.


### Final P2 closure and first P3 correction (2026-12-15)

[Final phase and monitoring evidence](rsnn_performance_p2g_final_results.md), commit 1e5239c. Uploaded archive read directly, SHA256 and all ten member hashes recorded, integrity OK. All ten COMPLETE, no errors; all 48 phase updates finite, same-state repeats and matched prefix profile/control exactly reproduce all recorded scientific hashes and RNG within arm. Full-length medians and bounded 256-step operator counts in report. Adamax <2ms, recurrent forward/backward/eligibility dominate; GPU prefix 15180–23193 launches and 512–1024 stream syncs. A14 actual debug hidden mean wrong by factor16 on nonzero entries, pre-update quantized vs logged post-update master projection max difference .245742 both devices. A26 all six expected replay controls exact, all12 nonforking/intervening RNG arms differ in noise draws, output/hidden traces and at least one prediction. No claim of real dataset mismatch rate. User explicitly deferred A16 HPO and A24 early stopping to another work package; no changes or approval blockers for those here. P2 closed, P3 authorized conditional on readiness; evidence satisfies remaining scoped gate. AGENTS 320a427, correction register 3f3676b. D01–D31 approved, R1 not approved.

First correction D09/A04/A27: production commit a1b4ea2 (only utils/neuron_models.py), sign(v)*relu(abs(v)-delta), derivative zero at/inside dead zone, one outside; finite nonnegative linear decrement validation in both layer constructors. Exponential, noise, reset, refractory, quantizer and e-prop eligibility logic unchanged. Linear e-prop training still unsupported. Baselines P2c scalar/tangent, P2f.1b W1 precision, P2g real fixed batch. New independent regression tests 0fe00a2, corrected phase runner f0ca186 and precision runner 02fd9b9; exact implementation blob and scoped diff guards, historical harnesses unchanged. FP32 tiny tangent tolerances rtol3e-5/atol2e-6 and FP64 rtol1e-10/atol1e-12 specified before execution; discrete traces/masks and direct leak derivatives exact. Corrected phase timing uses same full B128/T3700 first128 train records, warmup/3 fresh-state repeats and T256 profiles; linear vs L0 and exponential unchanged control. Precision uses same W1 fixture, 3 updates FP32/64, both BPTT modes. No real test evaluation. Tests and scripts statically reviewed, not run in this environment; correction acceptance pending. Do not silently interpret legacy linear checkpoints with corrected semantics, D28 pending. Commands:

```bash
git pull --ff-only
mkdir -p results/rsnn_performance/p3/d09
set -o pipefail
poetry run python -m pytest scripts/tests/test_saturating_linear_decay.py -ra -vv 2>&1 | tee /tmp/rsnn_p3_d09_tests.txt
poetry run python -m pytest scripts/tests -ra -q 2>&1 | tee /tmp/rsnn_p3_d09_full_suite.txt
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_p3_decay_precision.py --device "$dev" --output "/tmp/rsnn_p3_d09_precision_${tag}.json"
    for mode in bptt_linear bptt_exponential; do
        poetry run python scripts/research/rsnn_p3_decay_profile.py --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl --mode "$mode" --device "$dev" --output "/tmp/rsnn_p3_d09_phase_${mode}_${tag}.json"
    done
done
zip -j /tmp/rsnn_p3_d09.zip /tmp/rsnn_p3_d09_{tests,full_suite}.txt /tmp/rsnn_p3_d09_precision_{cpu,cuda}.json /tmp/rsnn_p3_d09_phase_{bptt_linear,bptt_exponential}_{cpu,cuda}.json
cp --update=none /tmp/rsnn_p3_d09_{tests,full_suite}.txt /tmp/rsnn_p3_d09_precision_{cpu,cuda}.json /tmp/rsnn_p3_d09_phase_{bptt_linear,bptt_exponential}_{cpu,cuda}.json /tmp/rsnn_p3_d09.zip results/rsnn_performance/p3/d09/
```

Retain errors, do not relax tests to pass. Next after D09 acceptance: zero-based indexing and coordinated data corrections (D18–D22, D24). Other approved corrections remain mandatory. No merge or reference promotion.


### D09 validation results (2026-12-15)

[Detailed results and caveats](rsnn_performance_p3_d09_results.md), commit 94a1b38. Uploaded ZIP directly inspected, integrity and member checksums recorded. Dedicated 20/20 tests and full 228/228 suite pass. All six JSON reports COMPLETE, 24 finite W1 updates and 24 finite phase updates; exact repeat/prefix control within arms. Direct comparison with uploaded P2f/P2g archives: exponential unchanged across all recorded scientific fields, all 12 W1 optimizer updates and full-duration phase scientific hashes/RNG. Linear changes expected. W1 corrected FP32/64 all spikes identical but residual derivative boundary sensitivity (hidden post-reset states straddling decrement; CPU1/1/1, CUDA0/2/1 gates differ), final code mismatch12 on both devices, max gradient rel L2 .134894/.134873. Same-dtype FP32 CPU/CUDA exact discrete spikes and codes, max relative grad2.24827e-7; FP64 max8.702681e-4 vs L0 .806732514, final code mismatches2 vs62. Not cross-precision equivalence or universal numerical parity; no tolerance band or smoothing proposed. Linear full batch median L0->D09 CPU14.890602->18.341286s, CUDA14.869177->15.307930s; GPU peak306.354->403.887MiB. Exponential timing control also varies, no statistical performance claim; optimize after R1. Recommend D09 acceptance, not yet user-approved. D28 checkpoint semantics/version gate remains. Next after acceptance D18–D22/D24; no new production edits, no R1. A16/A24 deferred unchanged.


### D09 acceptance and data contract implementation (2026-12-15)

User explicitly accepted D09 with documented numerical caveats and authorized D18–D22/D24. D09 report d54f689; implementation and measured evidence unchanged. [Data contract candidate and executable validation protocol](rsnn_performance_p3_data_contract.md), commit 92b6279. Loader 7f21c19/e3b82f2/c1167a4; provenance helper 8cc5c89; producer updates 6f0b3d5/5d6a405/cab11c4/5c88205/174bcc8; CLI and NNI integration 7500db1/1d4eefa; builder 6de2fd6; metadata/monitor 154417b/a37d793. Versioned zero-based rows, explicit provenance-backed historical base, exact audited file hash exception, nested ON/OFF mapping/DataFrame/list support, half-open floor/ceil time grid, strict selection/stream validation, canonical empty row shapes, feature/copy/class identity, ordered source membership and per-repetition record-only manifests. Original files not overwritten. Checkpoint import temporarily fails closed pending D28 (no silent migration); D23 unchanged, HPO and early stopping redesign excluded. Tests ef3c17f/bd2a16e/60771c3, fixture declarations 8abdf5f/cdb6a70. Probe e33b2de/19c985c/5f4c1b0 verifies exact P2e coordinates and P2g membership/tensor hashes, matched same-D09 FP32 linear BPTT one epoch per data arm on CPU/CUDA with validation only. Previous P2e and P2g archives directly re-opened to verify expected identities. No new tests executed here, no acceptance boxes closed for data package, no R1. See protocol for commands and remaining constraints. Next after local validation and user acceptance: D01–D04/D10–D11.


### Data candidate results and regression gate (2026-12-15)

[Real-data validation report](rsnn_performance_p3_data_results.md), commit e1c8de5. Archive inspected directly, both JSON COMPLETE at e44f7ad, no errors. Exact 1080/1080 affected records, 11134 recovered occupied bins, 1773408 changed coordinates, no extra floor changes at 1ms, identical archived ordered membership and label/legacy tensor hashes, corrected tensor hashes match CPU/CUDA. All four D09 one-epoch arms finite, seven updates each, matched initial masters and within-device starting/ending RNG fingerprints. Online expected accuracy .163294 -> .172222; online silence .829762 -> .510714; validation chance .166667 and all output silent in all arms, no efficacy/convergence claim. CPU wall122.245->113.479s; CUDA117.685->120.127s, descriptive only. Dedicated pytest log missing file, zero tests ran; full suite 228 passed without HEAD evidence, cannot certify candidate's new tests. Remote test file exists at measured HEAD and branch, blob c51e5de194153c8f4bf7df178a21531fc2436152. Cause of local absence unverified. Rerun regression with checkout identity, no expensive training rerun if unchanged. No production changes, no acceptance of full data package, D09 accepted, D28 gate remains, HPO/early stop deferred.


### Data regression retry passed (2026-12-15)

[Updated data validation report](rsnn_performance_p3_data_results.md), commit 64f1d08. Retry ZIP integrity and member hashes verified; HEAD 5b02ace, test blob c51e5de, no short-status output. Commit comparison with real-data measured HEAD e44f7ad confirms exactly three documentation-only commits; production/test/harness unchanged. All 100 dedicated tests (95 new + 5 existing) pass in 6.42s; all 323 full-suite tests pass in 9.87s, no failures or skips reported. 36 marker/copy/projection and 18 independent boundary cases pass; current NNI producer schema/provenance, invalid records, split/identity and historical imports pass. Original missing-file cause unknown, regression blocker resolved. Real-data evidence remains applicable without rerun. Recommend acceptance of implemented D18–D22/D24 scope, pending explicit user acceptance. Historical standalone end-to-end execution, notebooks and external hardware protocol not certified; D28/D31 gates and prior silence/learning caveats retained. Next D01–D04/D10–D11 after acceptance. No production edit, no R1, HPO/early stopping deferred.


### Data acceptance and noisy dynamics candidate (2026-12-15)

User explicitly accepted D18–D22 and D24 with documented caveats and authorized D01–D04/D10–D11. [Data report](rsnn_performance_p3_data_results.md), acceptance 270c5c4. Seven decisions accepted (D09 plus six data decisions). All historical encoder/hardware/checkpoint and silent validation caveats retained. New [noisy dynamics protocol](rsnn_performance_p3_noise_protocol.md), commits 45bcb4d/d98008e. Production commits e0b8d06/00ae339 modify only utils/neuron_models.py; final blob f6c1954a72e7f3a94804ad365ce906ff639e400b. Validate percentage/std, None/zero no draw, one untruncated scalar CPU/default-dtype Gaussian per actual spiking layer/time, soft reset uses realized threshold with detached emitted spike. Hard reset, D09, clamp, synaptic and off-diagonal recurrent ordering and refractory semantics preserved. No e-prop manual gradient change; D12–D17/D23 still required. D03 seeded RNG progression intentionally changes; stream separation/copy D05–D07 outstanding. Regression scripts/tests/test_noisy_neuron_dynamics.py (56d1cc0/ad15aca/e4e1ddc/b045984), 142 expected cases plus existing 20 D09 tests, full expected 465; independent scalar/tangent oracle, RNG replay, nonpositive samples, exact state/refractory/partial batch. No runtime execution yet. Probe scripts/research/rsnn_p3_noise_probe.py (65e6559/0ad9393), pinned predecessor 2d1ee01, clean scoped diff, W1 48 paired updates per device (96 arms) across modes/dtypes/reset/noise, verify zero-noise scientific equality and RNG difference and hard-reset positive-noise equality, soft changes allowed; optional actual corrected first128 training records T3700, FP32 zero noise, four modes, one warmup plus three adjacent measured pairs, finite/repeat/hash checks and raw phase times. Manual e-prop regression not mathematical certification. No held-out evaluation, no HPO/early stop redesign, no R1. Commands and limitations in protocol. Next after passing evidence/user acceptance D05–D07.


### Noisy dynamics validation passed (2026-12-15)

[Complete results](rsnn_performance_p3_noise_results.md), commit 55efd03. Archive integrity and all member hashes verified, measured HEAD 6b3f1ee, neuron/test blobs match, both JSON COMPLETE with no errors. Compared pinned predecessor 2d1ee01 with measured HEAD: only production diff neuron_models.py. Dedicated 162/162 (142 new +20 D09) and full 465/465 pass, CPU/CUDA included, no skips. All 96 synthetic pairs and 32 full-duration pairs (including 8 warmups), 256 optimizer updates total finite. Independently rechecked stored equality flags and RNG/draw records. All 32 disabled, 32 zero, 16 positive hard-reset synthetic pairs scientific snapshots exact; zero legacy CPU RNG advances, corrected unchanged; all 16 noisy-soft pairs change intended scientific outputs with identical sampled draws and RNG progression. Noisy e-prop manual gradients not yet scientifically certified. All 32 real batch pairs exactly match scientific snapshots, corrected data and membership hashes equal accepted data results. Forward median decreases 7/8 arms, total decreases 5/8; total predecessor/corrected CPU linear15.993/14.819s, exponential13.429/13.456, Bellec1.661/1.718, Frenkel1.499/1.391; CUDA linear13.551/13.311, exponential12.886/12.378, Bellec7.327/7.061, Frenkel6.491/6.706. GPU peaks unchanged. Three measured pairs per arm, no robust general speedup claim. Recommend acceptance, pending user review; D05–D07 next, D12–D17/D23, D28/D31 and prior caveats remain. No production edit, R1 not approved, HPO/early stopping deferred.


### Noisy dynamics acceptance and copy/RNG candidate (2026-12-15)

User explicitly accepted D01–D04/D10–D11 with documented caveats and authorized D05–D07. [Noise report](rsnn_performance_p3_noise_results.md) acceptance 0ecf21f. Thirteen decisions accepted. [RNG protocol](rsnn_performance_p3_rng_protocol.md), commit 72a11c4; pinned predecessor f1cbb87. Scientific copy no constructor, independent leaf masters preserving trainability/noise, fresh runtime state; named initialization, sampler, worker and training noise generators, separate purpose-specific eval noise/tie/worker replay; default configured evaluation, explicit disabled and replay seed flags. Chosen fixed common-random-number validation schedule, per-repetition master/split seed derivation (explicit seeds retained), realized run seed recorded before training. JSON RNG manifests restore generator states only, no exact continuation or selected-epoch claim. All implementation commit crosswalk in protocol. Dedicated regression file fd50c41/b5c069d: 68 expected new tests, 533 expected full suite; actual training cadence invariance across modes/metric/dtype scope and additional diagnostics, global RNG draws, copy and flags, eval replay, state restoration. Harness 6af9997/3132bc0 loads pinned predecessor modules in memory, compares actual 3-epoch worker0 training cadence and corrected native four-worker controls, copy timing, optional full-duration corrected-data matched-draw phase comparison (same legacy CPU noise state vs private generator, exact scientific snapshots). No real held-out evaluation. All validation pending user-run WSL; no manual e-prop gradient correction or R1, HPO and early stop deferred. D28/D31 and prior caveats remain. Next after acceptance D12–D17/D23.


### Scientific copying and RNG independence validation passed (2026-12-15)

[Complete D05–D07 results](rsnn_performance_p3_rng_results.md), commit 850ba8f. Uploaded ZIP directly inspected, integrity and member hashes verified, both JSON COMPLETE with no errors, HEAD 874d1e4 and blob maps match intended candidate, predecessor f1cbb87 comparison confirms 26 commits ahead and scoped changes only. Dedicated 68/68 and full 533/533 pass without skips (23.70s/25.87s). All 42 predecessor copies advance device RNG and lose noise/flags, all 42 corrected copies preserve noise, trainability and RNG; same-seed forward replay exact corrected, not predecessor. Copy median CPU .152191->.024305ms (6.26x), CUDA .896864->.281410ms (3.19x), not end-to-end speedup. All 16 predecessor three-epoch cadence pairs change final masters, losses, accuracy and training noise; 63/96 matched input batch hashes and 64/96 threshold sequences differ. All 16 corrected worker0 and four corrected native four-worker pairs reproduce every stored scientific field and global torch RNG exactly; private generator state exact, selected noise/flags retained. Independent regression also stresses differing global seeds and unrelated draws, 0/20% noise. All32 full-duration matched-draw pairs exact scientifically, corrected global RNG unchanged and private noise state matches predecessor global CPU end state; 496 benchmark optimizer updates total finite per probe assertions. Data/membership hashes match accepted evidence. Median total CPU linear14.237/14.275s, exponential15.636/14.312, Bellec1.660/1.694, Frenkel1.486/1.447; CUDA linear13.899/14.118, exponential13.005/12.885, Bellec7.328/6.875, Frenkel6.618/6.603. GPU peak identical in all pairs. Small copy benchmark and three adjacent batch repeats not universal performance claim. Recommend acceptance, pending user review. Fixed evaluation replay, new unconfigured seed schedule, low-level unscoped calls and same-backend restoration caveats retained; D28/D29/D31 and D12–D17/D23 pending. No new production edit, no R1, HPO/early stopping deferred.


### RNG acceptance and mathematical e-prop candidate (2026-12-15)

User explicitly accepted D05–D07 with documented caveats and authorized D12–D17/D23. Acceptance ee9fe3f; 16 decisions accepted. [E-prop protocol](rsnn_performance_p3_eprop_protocol.md), commits b25b895/755b721. Immediate predecessor 874d1e4. Candidate records same-forward pre-clamp gate and realized threshold, uses c*(beta*a*epsilon+q), nominal-width realized-center surrogate, separate filtered Bellec and instantaneous Frenkel, factorized presynaptic traces only for soft reset/no clamp, frozen matrices skip eligibility and gradients, production manual e-prop no_grad, sums and layer multipliers preserved. BPTT remains unchanged except strict explicit window validation. D23 normalizes None/0 and validates 1..N, CLI e-prop-specific window, preserves programmatic explicit BPTT late loss, full histories, common train/validation classification window; normalized window and eligibility variant recorded. Independent tests 5e56245 (320 expected new cases, 853 full suite), RNG copy test updated only to account for reset-on-copy new traces 11af125. Probe 88f42b4 compares 36 synthetic pairs/device across modes/dtypes/frozen/clamp/noise/late/control and optional 16 full-duration pairs/device (two e-prop modes x two settings x warmup+3). Exact forward/RNG and control/active output-gradient equality required; hidden eligibility changes allowed and independently checked. Graph flags and memory/timing reported. No real held-out evaluation, no HPO or early stop redesign, no R1. Static review only; user-run validation pending. See protocol for commands, commit crosswalk, remaining D08/D25–D31 and prior caveats. Next after acceptance D25/D27.


### Mathematical e-prop validation passed (2026-12-15)

[Complete D12–D17/D23 results](rsnn_performance_p3_eprop_results.md), commit 0181cfc. ZIP and member hashes verified, both JSON COMPLETE/no errors, measured HEAD c2b9195, predecessor 874d1e4 comparison 29 ahead/0 behind with scoped changes only. Dedicated 336/336 (320 new +16 existing), full 853/853 passed without skips/failures (15.82s/32.32s). All 104 paired comparisons (208 optimizer updates) finite, exact initial/forward/loss/refractory/RNG hashes. 32 unclamped zero-noise control pairs, eight BPTT pairs and active gradients in 24 frozen cases exact including optimizer/Q; frozen master preserved, corrected frozen gradients absent in every case. All 40 discriminating pairs change input/recurrent gradients and masters, readout unchanged. Max synthetic relative L2 input/recurrent clamp .492348/.466448, noise .067671/.067811, late clamp/noise .445146/.436542. All96 corrected e-prop arms graph-free, predecessor graph-attached gradients in all96. Real-data non-timing identities match accepted evidence; first128 canonical train records, 3700 steps, FP32 8bit, controls soft/no clamp/zero/full versus extended hard/clamp-1/10%/K256, compare within each configuration only. All repeated scientific snapshots exact within revision and configuration. Extended gradient relative L2 input/recurrent Bellec ~.04823/.05341, Frenkel ~.06346/.05678. Median total CPU Bellec soft1.496/1.192s, extended1.245/1.207, Frenkel soft.968/.790, extended1.168/.950; CUDA6.642/5.735,5.498/4.713,6.176/5.109,5.430/4.249. 23/24 measured pairs faster; three repeats, no universal speedup claim. CUDA peak allocated MiB Bellec soft1107.561->175.396 (-84.16%), extended1089.432->180.816 (-83.40%), Frenkel soft348.511->175.396 (-49.67%), extended269.875->180.816 (-33.00%), constant per repeat. Fresh matched updates, not whole-training peak or individual ablation. Recommend acceptance, pending user review. D15 conservative factorization, unsupported linear/synaptic e-prop, caller-managed low-level graph context, preserved gradient sum and monitoring loss, D23 explicit BPTT late-loss and prior caveats remain. D08/D28, D29 deferred continuation, D25/D27, D26/D30/D31 outstanding. No production edit, no R1, HPO/early stopping deferred.


### E-prop acceptance and precision/integrity candidate (2026-12-15)

User explicitly accepted D12–D17/D23 with documented caveats and authorized D25/D27. [E-prop report](rsnn_performance_p3_eprop_results.md) acceptance d584741; 23 decisions accepted. [Precision and integrity protocol](rsnn_performance_p3_integrity_protocol.md), commit ee21f72, pinned predecessor c2b9195. Candidate FP32 default in both entrypoints/layer constructors/data loader/builder, explicit FP64 retained, native FP16/BF16 and autocast rejected; no quantizer/optimizer/TF32 arithmetic change. Mandatory finite input/all masters including frozen/masked, raw state/projections/histories, loss/scores/gradients and Adamax moment/state, complete sample counts and valid aggregate metrics. No partial numeric evaluation/zero-filled missing trace; data/training/evaluation/requested trace failures record exclusive failed_rep_<zero-based>.json and re-raise, no rollback. Legitimate undefined diagnostics preserved. New tests fd9de2a/a0fc112/a2e8b58: 312 expected cases, 1165 full expected; two older mocked evaluator fixtures updated to supply required complete histories, original assertions preserved. Matched native training probe 77f07ed: 8 synthetic pairs/device, 3 updates per arm across FP32/64 and four modes; exact within-dtype predecessor/current scientific fields, descriptive across-dtype differences with D09 caveat. Optional full-duration 16 pairs/device including warmups, FP32 canonical first128 train, native four workers, raw/adjusted wall and forward, memory and exact scientific controls. No real held-out evaluation. All validation pending user-run WSL. Per-step finite flags and duplicate boundary checks may cost performance; measure before R1, no optimization claim. Prior D28 checkpoint gate and D31 trace realization outstanding; D29 exact continuation deferred, HPO and early stop deferred. No R1. Next D08/D28–D29 after acceptance.


### Additional scientific decisions before R1 (2026-12-16)

D26/D30/D31 validated: 107 dedicated, 1361 full, eight exact matched and eight production cases, clean fe6265f. Evidence recorded in monitoring protocol. D32/D33 explicitly approved as scoped design decisions. [Model conventions](rsnn_model_conventions.md) derives autaptic local e-prop and explains retained LIF ordering with literature. D32 candidate supports default-off and opt-in topology end-to-end, checkpoint v1 compatibility/v2 explicit topology, connectivity v2, extended local eligibility when enabled. New runner preserves all evidence under results/rsnn_performance/p3/autapses. Next: local dedicated/full tests and CPU/CUDA probes, user review and acceptance; then P4 reference gate. No R1 yet, no optimization, HPO or early stop change.


### P3 closed / P4 opened — 2026-12-16

User explicitly accepted D26/D30/D31 and D32 with documented caveats and confirmed D33. All 33 decisions accepted. Final source e49821c, 275 dedicated and 1636 full tests, eight exact default-off matched comparisons, sixteen enabled production cases, CPU/CUDA COMPLETE. Prior monitoring retry passed 107/1361, eight exact matched and eight production cases. [Closure and archive checksums](rsnn_performance_p3_closure.md), commit 785f615; [P4 proposed specification](rsnn_performance_p4_reference.md), commit 58a162a. Historical entries above are retained as chronological records, not current gate status. No code change, fresh baseline or R1 promotion in closure. P5–P7 remain blocked; next review workload matrix and equivalence gates, implement pinned harness, preserve evidence and obtain explicit R1 approval.


### P4 specification approved / compact harness prepared — 2026-12-16

User approved exact-first scientific reference specification and staged W0–W2 methodology, requested resource/time efficiency. Pinned scientific source remains e49821c; verified-equivalent clean checkout only (docs/new harness diff allowlist), no production or dependency edits. [Execution protocol](rsnn_performance_p4_execution.md), probe scripts/research/rsnn_p4_reference_probe.py and runner scripts/research/run_rsnn_p4_reference_validation.sh. W0 full suite once, accepted P3 production evidence reused; W1 14 targeted cases/device x2 captures x3 native updates; W2 first128 audited train-only rows, 4 modes/device, one captured diagnostic + one warmup + three measured repetitions, selective five-repeat follow-up if justified. W2 final scientific replay exact, full forward hashes captured once; no real held-out rasterization/evaluation, W3–W6 or profiler campaign. All new evidence permanent results/rsnn_performance/p4/reference/run_*/ with report/CSV/ZIP/SHA. No local runtime executed in assistant environment; user-run validation pending. No R1 promotion, optimization, HPO/early stop change or remote jobs.


### P4 closure / P5 planning — 2026-12-16

R1 explicitly approved at e49821c; W0–W2 accepted with caveats; P4 closed. Measured equivalent clean aa4cbb1, archive run_20261216_113230_0MV8Dg.zip, checksum and exact records in [P4 results](rsnn_performance_p4_results.md). P5 plan proposed: explain equal whole-batch e-prop memory with persistent eligibility calculation, then selective phase diagnostics, refractory update, duplicate probability reuse, invariant Jacobian, contingent later candidates. No production code change, new benchmark, or tag created. SHA is authoritative. Earlier progress entries are historical.


### P5.0 diagnostic preparation — 2026-12-16

User approved phase-resolved Bellec/Frenkel memory diagnostics and resource-efficient screening methodology; explicitly requires review before P5a. New diagnostic harness and runner only, R1 and accepted P4 harness unchanged. Four CUDA cases (original W2 H12/T3700 and synthetic H50/T64, Bellec/Frenkel), one clean control plus one disjoint phase diagnostic per case; eight native updates, no repeated timings or full regression rerun. Actual allocation inventory, phase peaks, final exact replay and permanent evidence under results/rsnn_performance/p5/memory/. [Protocol](rsnn_performance_p5_memory_protocol.md). Local runtime pending; no optimization implemented.


### P5.0 accepted / P5a candidate / future streaming e-prop — 2026-12-16

User accepted phase memory attribution with caveats; original evidence run_20261216_120628_sECwkd.zip, checksum and results in [P5.0 protocol](rsnn_performance_p5_memory_protocol.md). Four exact clean/diagnostic comparisons, eight native updates, hidden eligibility allocations match theoretical 221184/1894400 byte differences. H12 forward determines both peaks; H50 Bellec gradients determine its peak; Frenkel additional gradient peak ~39–40% lower. No additional attribution needed. User authorized P5a; isolated two-helper fixed-shape counter candidate d3fcd76, new scalar tests, independent R1/candidate worker harness and [screening protocol](rsnn_performance_p5a_protocol.md), local runtime pending. User also independently proposed current-state-only online e-prop; [future streaming proposal](rsnn_streaming_eprop_research.md) records algorithm, memory scaling, exact-first hazards and validation plan. Separate approval required; no streaming code. R1 unchanged, no other optimization or HPO/early stop change. Preserve all prior evidence.


### P5a acceptance / P5b authorization — 2026-12-16

User explicitly accepted P5a with documented caveats and authorized P5b. Candidate 3a5c0600925f71ec98d19383847b262dbe5e82f9; R1 unchanged. Preserve all three local attempts under results/rsnn_performance/p5/p5a_refractory/: run_20261216_122213_BaiSrM (screen, 76 targeted tests, 22 exact W1 cases; CUDA paired reductions 14.65% BPTT exponential and 5.54% Frenkel), run_20261216_123515_LUoTWh (confirmation, 12 exact W1 cases, noisy CPU control, W0 deferred), run_20261216_124028_saJK2J (five-pair confirmation, 12 exact W1 cases, CPU paired reduction 1.53%, four of five faster, noise gate passed, 1712/1712 W0). Results as reported in prior archive reviews; raw capture audit and workstation preservation not independently repeated in this documentation step. No universal speedup or causal synchronization claim. P5b authorized: reuse same-forward e-prop probabilities, preserve integrity and public interfaces; exact comparisons against P5a and R1, CUDA Bellec/Frenkel screen and conditional confirmation. No P5c–e or streaming implementation authorized.


### Deferred maintainability work — semantic naming audit

User approved a post-optimization investigation of variable naming and readability. Audit tensor semantics, axes/shapes, units, zero-based indices, state/history distinctions, emitted spikes versus probabilities, learning-algorithm terminology, public APIs and serialized fields, and code/docstring consistency. Produce a prioritized inventory and compatibility-aware naming proposal before broad refactoring. Separate naming-only commits from scientific and performance changes; require regression and exact replay as appropriate. Preserve public signatures and artifact schemas unless migration is separately approved. No repository-wide rename during P5. Current P5b local readout naming cleanup explicitly approved; keep separate from probability reuse.


### P5b candidate and validation preparation

Naming-only commits 15007c2 and d2907a3 clarify local readout activity, probabilities and membrane history; public signatures and positional returns retained. Production commit 6c10b5c reuses same-forward probabilities in train_snn.train, with evaluation unchanged. Inspection found two additional probability recomputations in validate_snn.py (evaluation and optional capture); defer separately, preserve serialized spike/probability distinction. Proposed comparison: independently extracted immutable R1 and accepted P5a (3a5c0600925f71ec98d19383847b262dbe5e82f9) plus candidate, exact scientific replay against both, contemporaneous paired timing against P5a only for incremental attribution. CUDA Bellec/Frenkel, original W2 workload, three pairs, conditional CPU and full suite. No repeat R1 timing until cumulative review. Existing accepted harnesses immutable. Tests and new harness not yet implemented; no runtime validation or measured benefit. Do not launch until ready.


### P5b screening disposition and retention decision — 2026-12-16

User explicitly approved retaining P5b as a code simplification despite NO_CLEAR_BENEFIT, and proceeding to P5c after remaining validation. Screen archive run_20261216_132916_NfYop1.zip: reported 5/5 targeted tests, 28 three-revision W1 cases (56 exact pair comparisons), Bellec/Frenkel paired median runtime reductions 0.66%/4.41%, unchanged allocated/reserved peaks, neither mode qualifies. Retain all local evidence. No demonstrated performance benefit; no relaxation of scientific equivalence. CPU non-regression and full W0 remain required before predecessor acceptance. P5c authorized subject to that gate: reuse invariant local Jacobian within each timestep without changing recurrence arithmetic, frozen-family behavior, factorization, autapses or integrity checks. No other optimization or streaming implementation authorized.


### Independent P5a/P5b evidence re-audit — 2026-12-16

[Full audit, immutable source/ZIP registry and recomputed measurements](rsnn_performance_p5ab_evidence_audit.md), commit 5e6deb4. All six distinct ZIPs CRC/digests match, all 308 raw arms checked, 102 W1 exact pair comparisons (46 P5a including repeats, 56 P5b), 132 W2 raw records agree at recorded scientific boundaries, 19,560 tensor value snapshots rehashed without mismatch. All W2 final scientific records match within identical device/config across sessions. P5a acceptance upheld; 76 targeted, 1712 full, CUDA paired reductions 14.65%/5.54%, final CPU 1.53% with acceptable variability. P5b production pin 6c10b5c; 5 targeted, 1717 full, exact native replay; CUDA reductions 0.66%/4.41%, no allocated/reserved peak improvement. CPU initial and fixed-budget extended controls both remain INCONCLUSIVE_EXTEND_TARGETED (paired reductions 1.12%/0.34%, ranges 27.55/12.66% and 21.02/13.89%). User previously approved retention despite failed performance screen and independent W0; recommend closing as simplification with explicit residual CPU performance uncertainty, not claiming a passed timing gate or proven non-regression. No more short repeat campaigns recommended. P5c authorized subject to predecessor caveat review; no production edit during audit. P3/P4/P5.0 documented accepted scope unchanged; earlier raw ZIPs not available for fresh re-audit. Permanent workstation copy, backup and CI not independently verified. No matching performance PR located; PR #13 is unrelated. R1 immutable.


### P5b confirmation complete / P5c candidate — 2026-12-16

Latest P5b archive run_20261216_153244_nWgamc.zip, SHA256 feb5151a05166558b44ec8c87ac3350ccbf7adb08d4610526d15b206195d4e5a; 32 exact non-diagnostic records, captured comparison exact, 1717/1717 full tests, exit 0. CPU block paired reduction 8.40%, 3/3 faster, baseline/candidate ranges 8.60%/4.75%; gate passed in latest session, earlier inconclusive sessions retained, no universal speedup claim. [Audit update](rsnn_performance_p5ab_evidence_audit.md). P5b retention approved previously; remaining gates satisfied. P5c authorized candidate 42b4b41 shares receiver-specific local coefficient per timestep, unchanged scientific recurrence. New [protocol](rsnn_performance_p5c_protocol.md) and isolated pinned three-revision screen; local validation pending. No P5d–e or streaming implementation, no further P5b repeat.


### P5c retention decision — 2026-12-16

User explicitly approved retention as a mathematically clearer implementation, not a demonstrated acceleration. Archive run_20261216_154555_3iQ1C4.zip, SHA256 1575abf780ab03c9fc13dc166007d9cb751e6b74ed186bc6ebd7241c8348cb49; 595 targeted tests, 32 exact W1 pairs, 2 exact W2 diagnostic pairs and 16 exact final replays. CUDA paired reductions 0.8158%/1.0698%; unchanged peaks; Bellec candidate range 22.43%, screen INCONCLUSIVE_EXTEND_TARGETED retained. Controller bed23b1 permits only the hash-pinned approved historical screen for three five-update CPU Frenkel blocks per arm and conditional full 1717-test suite, without relaxing exact science, 10% range or 5% regression gates. No further CUDA screening. [P5c evidence and command](rsnn_performance_p5c_protocol.md). P5d preliminary design reviewed in [P5 plan](rsnn_performance_p5_plan.md): remove unused synaptic histories only with equivalent finite checking, retain requested histories and autograd. No P5d implementation yet.


### P5c final confirmation accepted scope — 2026-12-16

Previously approved retention gate complete. Archive run_20261216_161309_jiNCFr.zip, SHA256 af076b7ea9446521784527560e0eb9bc523694e7d25c0c06c3388744747ae8fa; 34 raw arms reviewed, diagnostic exact, 32 exact non-diagnostic replays, CPU paired reduction 0.100644%, ranges 2.99624/2.78702%, 1717/1717 full tests, exit 0. No demonstrated acceleration; preserve original inconclusive CUDA screen and failed obsolete-controller attempt. [Full evidence](rsnn_performance_p5c_protocol.md). P5c production pin 42b4b41 accepted as simplification; R1 frozen. P5d review only, awaiting authorization.


### P5d implementation authorized — 2026-12-16

User approved integrity-preserving elimination of unrequested synaptic histories, exact-first validation, nonfinite fault injection and bounded memory screening. Production pin 9e2961f1f86d21d337484a7c7b495a4bd90a561a modifies only both spiking-layer compute_activity methods. Requested histories unchanged; unfiltered feedforward checks input prefix, other unrequested paths record scalar finite flags and check at original final boundary. 116 new targeted tests, 40 three-revision W1 cases / 80 exact pair comparisons, 20 native CUDA W2 updates (12 measured) versus P5c; conditional CPU and 1833-test full suite after review. [Protocol](rsnn_performance_p5d_protocol.md). Local runtime pending; no measured memory or speed benefit. R1 frozen; P5e and streaming separately gated.


### P5d corrected screen / phase attribution authorized — 2026-12-16

Reviewed archive run_20261216_164040_1sRrXz.zip, SHA256 45ca5a319ddd2569df6da335c919916eea1e109bae8993bf46701cc899e5bb6f. 116 targeted tests passed, 80 exact W1 pairs, 2 captured W2 exact pairs, 16 exact non-diagnostic replays, exit 0. Both CUDA modes allocated peak reduced only 335872 bytes, stable paired runtime reductions 1.67%/1.48%, NO_CLEAR_BENEFIT. User authorized one captured Frenkel update per P5c/P5d with phase/stack counters and exact historical capture replay, no additional timing campaign. [P5d results and diagnostic](rsnn_performance_p5d_protocol.md). No production edits or acceptance; P5e separately gated.


### P5d retention approved / P5e source review — 2026-12-16

User explicitly approved retention for measured local hidden-phase allocated-peak reduction 38565888 bytes (36.779 MiB, 19.81%), original whole-training NO_CLEAR_BENEFIT disposition retained, CPU timing non-regression unverified by approved omission. Phase archive run_20261216_165331_BXtHLd.zip, SHA256 a707a3d52cb03791a545c39d8c4a28f9dd59cda3180204354a7dfdb262312d18; two exact new and historical captures, no new timings. Final W0-only runner ca62f43 checks immutable reports, unchanged production/test sources, CUDA, and 1833/1833 full tests with zero failures/errors/skips. Local execution pending; no further timing or memory experiments. [P5d final gate](rsnn_performance_p5d_protocol.md). P5e source review distinguishes same-forward mathematical weight reuse from expanded-input reuse; latter potentially extends tile lifetime and copies=1 allocates nothing. First proposed candidate quantization-only; no production P5e edits before P5d closure and explicit approval. [P5e review](rsnn_performance_p5_plan.md).


### P5d final closure — 2026-12-16

Final archive run_20261216_170141_nQZ3Nq.zip, SHA256 bc0f91ceeb3f08cbe8372c2ece04c9022ee3248ea5a8baf26ae232b030912adf; 1833 distinct tests, all 116 new P5d tests included, zero failures/errors/skips, exit 0, clean 3fbb27a start/end and pinned evidence preflight passed. P5d accepted per user-approved local-memory rationale (36.779 MiB/19.81% hidden-phase reduction); original whole-training NO_CLEAR_BENEFIT and unverified CPU timing caveats preserved. Production pin 9e2961f; R1 frozen unchanged. [Closure evidence](rsnn_performance_p5d_protocol.md). P5e source review complete; recommend separate same-forward mathematical weight reuse proposal before conditional multi-copy expansion investigation. No P5e implementation authorized yet.


### P5e.1 implementation authorized — 2026-12-16

User approved batch-scoped same-forward quantized mathematical weight reuse, preserving master gradient targets, exact semantics and stale-weight detection; expanded input reuse separate. Atomic production commit b9f5068dbe5c80b2faf5978c58590e772ede63f4 (utils/snn.py and utils/train_snn.py only). Fresh private single-forward sink, consumed and released before optimizer, no persistent cache; unquantized alias/master semantics unchanged, debug/BPTT/evaluation contracts retained. Targeted 50 tests, 28 independent three-revision W1 configurations / 56 exact pairs, one captured real CUDA Frenkel pair, conditional W0 1883 tests. No timing campaign or new speed/peak benefit claim. [P5e.1 protocol](rsnn_performance_p5e1_protocol.md). Local validation pending; P5e.2 and streaming separately gated.


### P5e.1 accepted / P5e.2 review — 2026-12-16

User accepted P5e.1 as verified redundant computation elimination, no measured timing or memory benefit or non-regression claim. Archive run_20261216_171221_FukK0N.zip SHA256 7b2dbba9f8700639e03b922a4b25a50a3d95cd3f66e15d20fa14bd6952693982; 50 targeted, 56 exact W1 pairs, one exact captured W2 pair, 1883 full tests, zero failures/errors/skips. Production pin b9f5068; R1 frozen unchanged. [P5e.1 closure](rsnn_performance_p5e1_protocol.md). P5e.2 source/config review found tracked historical configurations with 2/4/8 input copies, not verified execution history. Default and W2 use one copy, no tile. Forward already retains expanded_inputs until return; manual eprop_input local survives until rebound next batch, creating plausible overlap. Recommend bounded same-forward reuse with explicit release, width-aware exact fixtures and two-update copies=2 memory pilot if separately approved. No production edits or tests executed in review. [P5e.2 proposal](rsnn_performance_p5_plan.md). Cumulative comparison, naming audit and streaming separate.


### P5e.2 candidate and bounded validation authorized — 2026-12-16

User asked to start the reviewed P5e.2 work. Candidate bf71ca9397a97c00e30552bf85658324b04344da changes only utils/snn.py and utils/train_snn.py: separate same-forward input sink consumed once, expanded tensor released after manual gradients; mathematical weight sink unchanged. 52 targeted tests, 20 three-revision W1 configurations / 40 exact pairs, two native B64/T3700/H12/copies=2 CUDA Frenkel batches per P5e.1/candidate revision with disjoint allocation scopes, four total real training updates. B64 partitions audited first128 train rows in one epoch. No timings campaign or full suite yet; review actual allocation/lifetime and exact science before further validation. [Protocol](rsnn_performance_p5e2_protocol.md). R1 frozen; no cumulative P5 or P6 work authorized.


### P5e.2 diagnostic passed / final retention gate approved — 2026-12-16

User approved retention conditional on one clean two-batch comparison and 1935-test full regression. Reviewed archive run_20261216_173946_8Ff0VO.zip, SHA256 80d44a251bb63c90cb8c4678cb3375bdf8cc27b24832da10b48c59cb52bd077a; 52 targeted, 40 exact W1 pairs, exact two-batch W2 pair, instrumented allocated peak 241092096 to 194618880 bytes (19.276%, 44.320 MiB saving). Cross-batch tile retention eliminated. Final runner 8cce11f uses hash-pinned original ZIP, exact final replay against both original diagnostics and paired clean arms, 5% allocated-peak gate, conditional 1935/1935 W0. No extra timing campaign, no production changes, no automatic repeats. [Final protocol](rsnn_performance_p5e2_protocol.md). Local execution pending; R1 frozen and subsequent work separately gated.


### P5e.2 final closure — 2026-12-16

Final archive run_20261216_180451_1cCkhM.zip, SHA256 f231fde0e761d6251808f3437cdfec9f89dca35aaa06877cb9f3c558f6098db4; clean paired final scientific replay exact against each other and independently reopened historical captures; allocated peak 241092096 to 194618880 bytes, 19.276%/44.320 MiB reduction, identical to instrumented peaks. Full W0 1935 distinct tests, all 52 new P5e.2 cases included, zero failures/errors/skips, exit 0. Accepted under user-approved conditional retention; workload-specific two-copy CUDA Frenkel memory benefit only, no timing non-regression or broader peak claims. [Closure](rsnn_performance_p5e2_protocol.md). All individual P5 work packages accepted; cumulative assessment separately gated. R1 frozen unchanged.


## Cumulative P5 assessment — approved 2026-12-16

See the [fixed cumulative protocol](rsnn_performance_p5_cumulative_protocol.md). 28 exact short pairs, 10 exact real capture pairs before clean measurements, 24 timing pairs, two clean two-copy CUDA e-prop memory pairs. 144 training executions / 264 updates, conditional W0 only. R1 frozen; no automatic extensions or acceptance. Local results pending.


## Formal cumulative P5 closure — 2026-12-17

User accepted the cumulative assessment with all documented caveats. [Evidence register](rsnn_performance_p5_closure.md) and [post-P5 review](rsnn_post_p5_work_packages.md). 144 executions, 264 updates, 72 exact matched pairs, 1935 verified regression records; scoped CUDA BPTT and two-copy CUDA e-prop memory improvements. No additional experiments or P6 implementation; R1 and P5 pins unchanged. Historical status descriptions above are retained as chronological records.


## N1a static naming audit — 2026-12-17

[N1a audit](rsnn_n1a_semantic_naming_audit.md) documents the prioritized semantic inventory, glossary, caller/schema compatibility boundaries and one-identifier-at-a-time e-prop-first proposal. First candidate E01: pre -> state_derivative_traces inside grads_batch only. No production code, experiments, historical evidence or P6 implementation changed. Review each rename and agree validation budget separately.


## N1 naming implementation and documentation alignment — 2026-12-17

The E/F/D/C decisions are complete at the static verification level (802c237); [living inventory](rsnn_n1a_semantic_naming_audit.md) records the approved scope and local results. Use the [current code naming reference](rsnn_code_naming_reference.md) for actual identifiers, nine migrated `grads_batch` keywords, dimensions and unchanged persisted keys. The [bounded final exact-first protocol](rsnn_n1_validation_protocol.md) compares against accepted P5 and requires a fresh 1,935-test regression; evidence was subsequently reviewed and N1 accepted (see closure below). Current documentation uses the new vocabulary or a labeled crosswalk; historical roadmap entries, measured source anchors, equations and references are preserved. No additional production or experiment changes in the documentation review.


## Formal N1 closure — 2026-12-17

User explicitly approved N1 after independent evidence review. [N1 closure and evidence register](rsnn_n1_closure.md): 36/36 exact CPU/CUDA scientific pairs, 72 native executions, 216 updates and 1935 distinct passed tests (52.63 s); no failures, errors or skips. Static-verified candidate 802c237, validation checkout 13452c7. The documentation-only integration preserves the validated code and reference pins. Prepare PR to main; CI and separate merge approval remain required. P6 and streaming remain separate design decisions; HPO and early stopping deferred. No further training or timing campaign.
