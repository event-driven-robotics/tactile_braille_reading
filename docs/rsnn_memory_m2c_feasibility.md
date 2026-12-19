# M2c — independent direct boolean-history recording feasibility protocol

## Authorization and immutable reference (2026-12-19)

User accepted the read-only design assessment and approved preparation of executable research-only feasibility for independent R/F/C arms. **Execution not yet authorized; stop at executable protocol review.** Integrated PR31 main fa8f37fa2c6276ba4232b2eda0a1423b5ccd41f7, tree 5ccb6f3bab8cd68ef4126df7d56f6d7b9a9f240d; post-merge Health Check 50476564078 completed success including full regression and clamp-boundary gradient. 403 existing files unchanged, six research/documentation additions. Preserve 3005-test floor and qualified Python3.11.15/torch2.13.0+cu130/CUDA13/RTX3070 environment. Preserve prior M5b evidence, identities and branches: M5b.1 retained research candidate only; M5b.2 discontinued; M5b.3 deferred. No M2c.3, M2b, M3c, M5c, S4, offloading, recomputation or interleaving authorized.

## Scientific contract and design

Source review: utils/neuron_models.py _step_manual_recurrent (683–731), _record_direct_hidden_step (747–754), recurrent_layer.compute_activity (990–1218); utils/snn.py private paired handoffs (204–217); utils/train_snn.py native eligibility handoff (964–982), surrogate suppression (264–265), trace gating (1435–1436), grads_batch (1474–1559), copy_layers (1674–1675); utils/validate_snn.py trace capture (200–208). Public and external consumers retain existing attribute names, types and layout. Static inspection is not proof of no dynamic/external caller.

R = exact immutable current M2a-enabled recurrent method and original manual helper, including both scalar integrity lists and final decisions (no M5b activation). F = replace only enabled refractory list with private contiguous bool[B,T,H] destination at existing M2a direct-history initialization boundary; copy actual pre-update mask after original synaptic predicate at the original append point, reuse validated direct copy helper; publish destination instead of stack at original refractory assignment. No changed step signature or carried state. C = replace only enabled clamp list with independent private contiguous bool[B,T,H] destination; isolated exact clone of manual helper accepts timestep and replaces only original append with validated direct copy of the exact raw membrane >= float(lower_bound) detached mask before clamping, threshold draw, spike and counter operations. The C outer method selects the cloned helper only when active; all fallback calls use the original helper. No extra comparison, moving write after RNG, recomputation from clamped values or use of recording slice as recurrence state. No combined arm.

Both use original direct_history scope/identity/layout/manual-no-grad guards plus exact ordinary input Tensor FP32/64 and CUDA; research correctness only explicitly enables CPU. No change to existing M2a guard or fallback, BPTT, public, one-sink, debug, extended, diagnostics, linear/synapse, subclasses, noncontiguous or unsupported dtype routes. Disabled masks remain None. Original hidden and readout computations, actual weight/input handoffs, quantization, P5a counter update, RNG, threshold realization, all four ordered finite predicates, full element coverage and raw-first deferred rejection unchanged. Direct history copy never broadcasts/converts/coerces. Per-step source tensors remain separate; only destination buffer survives; no uninitialized read or public publication before completed checks. Published mask contiguous batch-major [B,T,H], bool, zero offset and standard stride (T*H,H,1). Training views time-major without materializing another history.

Old attributes stay attached through both original deferred checks. Success publishes refractory, clamp, threshold sequentially; no early deletion, no new atomic rollback promise, no counter/RNG rollback. Rejecting pre-publication leaves old attrs identical. Allocation moved earlier can change OOM timing; no promise of equivalent resource failure or failed-frame traceback lifetime. Original M1/M2a/M1b/M3b/M4b and S1/S2 preserved byte-identically.

## Motivation and limits

M5a B2 peak 156176896 bytes (148.94189453125 MiB), live after both checks 150493696, transient refractory assembly +5683200 bytes (5.419921875 MiB); earlier recurrence high-water 150535680 (~143.56 MiB). Removing assembly alone exposes about 3.61% conditional headroom, not measured candidate saving. Both mask lists logical/distinct storage 5683200 bytes at B128/T3700/H12. Old attrs retained through both checks and released sequentially. Original list of masks stays alive to method return; F/C remove only one list and its final stack, not persistent history volume. Earlier full destination allocation may expose a new peak; C alone does not eliminate refractory stack, but changes live list/assembly overlap at clamp publication. Each candidate adds T validated writes into generally strided [:,t,:] slices; removes one final stack, not guaranteed kernel reduction or time benefit. At larger H storage scales B*T*H bytes per history (H450: 213120000 bytes); no larger-H experiment authorized. Memory and computational time co-primary, no threshold change.

## Exact correctness gate (planned 125 cases, 375 arm executions)

| Group | Count | Coverage |
|---|---:|---|
| Native clean | 24 | Six covering configs x CPU/CUDA FP32/64, both reset modes, noise None/zero/nonzero, clamp/ref enabled/disabled, autapses on/off, T7/T1 |
| Native predicate faults | 32 | Eight patterns x device/dtype, first/middle/last, each operand, both temporal orders/same-step; clone only predicate input, not carried value |
| Clamp boundary | 4 | T1, exact nextafter below/equal/above, zero recurrent weights; expected false/true/true |
| Late threshold draw failure | 4 | First successful forward then third draw fails; C writes gate at original pre-draw site, F only two completed steps |
| Naturally nonfinite recurrence | 4 | NaN in projected input in second native forward; actual raw/syn predicate failures, original raw precedence |
| Late publication failure | 4 | Inject failure in threshold stack after both boolean publications; preserve new masks and old threshold, no atomic rollback |
| Native eligibility | 24 | Bellec/Frenkel x CPU/CUDA FP32/64 x none/1/8-bit quantization, same native run_snn handoffs; trainable/frozen recurrent family; two successive forwards, actual grads_batch and every _step_eprop trace |
| Excluded network | 20 | Ten original routes x devices, actual native BPTT/autograd where applicable |
| Excluded direct | 9 | CPU-disabled plus strided, layer subclass, wrong scope, unsupported FP16 on both devices |

For each native case compare full B2 then partial B1, exact output, all returned step values including carried reset/synaptic/raw/threshold relative, actual pre-counter mask, per-step counter state and gate, exact component predicate coverage/order, existing two M2a FP writes per step, candidate writes at correct point, distinct storage, source weakrefs and direct buffer identity at publication. Preserve old attrs on rejected forwards; compare successful publication sequence, exception class/message and explicit/global RNG. Correctness observers can hash/synchronize and recompute expected masks/boolean reductions outside the uninstrumented performance variants. The injected fault matrix is predicate-boundary coverage, not exhaustive natural trajectories. Evidence rows retain common scientific value hashes from each arm plus candidate activation/write observations; independent checker validates counts, hashes, ordering, selected expectations. Eligibility uses actual native forward/gradients/traces with no optimizer, no training or campaign. Tested grid is bounded; not exhaustive singleton H, arbitrary external hooks or resource-failure equivalence. Stop before performance on any mismatch.

## Bounded isolated native hidden-forward protocol (12 fresh serial measurement processes)

B128,T3700,H12 FP32 CUDA, exact deterministic projected input ((b+3*t+5*h)%17-8)/4, deterministic recurrent weights, beta=.5, soft reset, no autapses/no noise, refractory=2, lower=-.5, threshold=.75. Actual native hidden recurrence with existing M2a and four checks; no full network training or dataset, no HPO. Each process prepares identical fixture, runs one immutable R preconditioning forward outside measurement, discards FP outputs and retains its exact published old attributes. Then measures one second full native forward of its assigned arm. Exact old/new histories, outputs, input/master immutability and RNG evidence checked after timing/profiling; same inputs/initialization and prior/new science across all arms. Preconditioning is not another accepted measurement. No extra warmup or repetition.

- Allocation R/F/C: sync at entry, loop entry/complete, raw entry/accepted, both accepted, refractory/clamp/threshold publication, returned. Reset allocator peaks once before entry after preconditioning; record allocated/reserved, uninterrupted cumulative peaks and independent adjacent interval bounds. Actual storage inventory at loop entry/complete; verify old attributes and step-list lifetime via weakrefs, direct destination identity. No per-step observer and no runtime interpretation of synchronized instrumentation.
- Lightweight R/F/C round 1, C/F/R round 2: one synchronized second-forward wall/process CPU interval including buffer allocation, recurrence, original final checks and sequential publication. No hashing/profiling/per-step observation or additional sync inside interval except original decisions. Entry/exit live allocator values outside timing; two descriptive pairs, report raw times/median ratios without significance or whole-training claims.
- Profile R/F/C: one window each t1024..1055 inclusive, 32 consecutive native steps. CPU/CUDA activities with memory, no shape/stack recording. Unique plain per-step CPU labels (M5b demangling lesson); exact temporal coverage and four isfinite CPU events per step, all raw events with device identity and associated kernel fields, all device-qualified averages and profiler boundary costs. Save raw rows before annotation gates, 250000 events/32 MiB unchanged per-window cap; actual CUDA other records mandatory, distinguish named annotations. Whole-step counts of copies, slice/select, finite, stack, comparisons and CUDA runtime, not per-mask attribution or physical launch identity. Final deferred reductions and stacks outside detailed capture. Profile instrumentation diagnostic only. Failure stops, bounded partial capture preserved where available; no additional windows/repeats.

## Runner, gates and evidence

Runner requires explicit --prepare-only (static compile/environment/scope/source exports only) OR --execute-approved (only after separate user approval). Enforce exact baseline tree, six additions, 403 existing files identical including modes, source blobs for neuron_models/snn/train_snn/rsnn_integrity, qualified external environment, exact archived M5b environment SHA256 ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 and runtime/GPU SHA256 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42, no optimized assertions. Compile generated source and reverse exact text anchors before correctness. Execute correctness once, independent saved-record gate before performance, 12 fresh serial benchmark processes in fixed order with independent check after each. Record all JSONL, JSON, raw profiles, logs, source exports, candidate and baseline identities, resolved environment, original order, exit status, internal SHA256SUMS, external archive SHA256 even on failure. No automatic rerun. Scope/compile on qualified workstation still to be verified; no empirical results claimed during preparation.

Full cumulative 3005+ regression and native full-training memory/lightweight/diagnostic pairs required for any later approved production implementation. Existing >=5% whole-training allocated saving in at least one mode, neither >5% regression, and >5% median lightweight runtime regression review flag unchanged. Exact science mandatory. Isolated local measurements do not determine whole-training acceptance. Review independent F/C benefits and tradeoffs before considering production; combined M2c.3 unauthorized. **Stop now at executable feasibility protocol review; no measurements before separate approval.**


## Completed feasibility evidence and accepted dispositions — 2026-12-19

**Status: independent M2c feasibility complete and accepted; production adoption not authorized.** The preceding sections preserve the historical proposal and execution gate. The user subsequently authorized execution at the pinned research commit and accepted all 125 exact correctness cases and all twelve isolated performance measurements. This closure supersedes the earlier outstanding execution/review status without modifying the protocol or numerical evidence.

### Immutable evidence and execution identity

Preserve the original `feasibility_67c72mo7.zip` and `feasibility_67c72mo7.zip.sha256` unchanged, including all individual raw records, source exports, generated variants, logs, manifests and order. The archive is the external evidence bundle, not a new tracked repository artifact. Recorded identities:

| Evidence | Identity |
|---|---|
| Archive SHA256 | 6e6cc51d286b352de579af81c0f155cc79e36263778c0328eaacc599c373d540 |
| Internal SHA256SUMS SHA256 | cb3efca79d9da8a860c593b819ef62dfd6bb63615eba4cc6fef03e53bd1b74b6 |
| correctness.jsonl SHA256 | a94c97cb2db30fc45347e3b5b709a4981a61ad52150effbbd2c8d7d84170894d |
| m2c_summary.json SHA256 | 14019f47cb9cc4e0de9f198119db9ee7593bbe3b0f22d4a801dafe2cf429534e |
| environment.txt SHA256 | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| runtime.txt SHA256 | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| Executed research commit | e5ac88ec4f1208b3ea6d50d5d10b69aa1c64dace |
| Executed research tree | e7fc9fc5072138ad78ec874c7d38c8eefb199ad1 |
| Baseline commit/tree | fa8f37fa2c6276ba4232b2eda0a1423b5ccd41f7 / 5ccb6f3bab8cd68ef4126df7d56f6d7b9a9f240d |
| Exit status | 0 |

All 76 internal checksums and external checksum match. The manifest covers every file except itself, with no duplicate ZIP names; archive CRCs pass. Four exported production Git blob identities match: neuron_models.py be5c748572667f05556f48416232e8c7a7354b9c; snn.py e1440d40243cff8b8679a67ff3ee573203cebd68; train_snn.py 77291cea62f5529f720bc767f6ec2428217d67c7; rsnn_integrity.py 600aed2f03fa5a0aad5cd772268a26ac7b6d837d. Archived Python exports compile. Preserve all earlier M5b evidence and source identities independently.

125 unique case records and 375 recorded scientific arm hashes match. All nine planned groups complete (24 native clean, 32 predicate faults, 4 clamp boundary, 4 late draw, 4 natural nonfinite, 4 late publication, 24 eligibility, 20 excluded network, 9 excluded direct). Workstation correctness and independent checker logs pass. Scientific equivalence is limited to tested configurations, including chronological recurrence, full finite coverage, raw-first rejection, actual mask/gate semantics, per-step counters, Bellec/Frenkel eligibility/gradients, RNG, excluded routes, success and failure publication. The archived per-arm hashes establish exact recorded evidence, not a repeat execution or universal equivalence proof.

All 12 records independently rechecked against common reference inputs, initialization, prior records and returned scientific evidence, allocation bounds and ownership, positive timing fields and profile raw coverage. Recorded execution order: memory R/F/C; lightweight R/F/C round 1, C/F/R round 2; profile R/F/C. No additional runs.

### Exact allocation evidence (bytes)

| Boundary or peak | R | F | C |
|---|---:|---:|---:|
| Entry allocated | 43314688 | 43314688 | 43314688 |
| Loop entry | 88800768 | 95155712 | 95155712 |
| Loop complete | 103980544 | 104653824 | 104652288 |
| Both checks accepted | 103980544 | 104653824 | 104652288 |
| Refractory published | 103980544 | 98970624 | 104652288 |
| Clamp published | 103980544 | 98970624 | 98969088 |
| Threshold published | 103980544 | 98970624 | 98969088 |
| Returned | 88780288 | 89452032 | 89452032 |
| Whole isolated forward allocated peak | 109663744 | 104697344 | 110335488 |
| Peak increment above entry | 66349056 | 61382656 | 67020800 |
| Reserved peak | 130023424 | 130023424 | 130023424 |

R/F/C peaks 104.58349609375 / 99.84716796875 / 105.22412109375 MiB. F exact reduction 4966400 bytes = 4.736328125 MiB (4.736328 rounded), 4.528752912174875% of R local peak. C increases peak by 671744 bytes = 0.640625 MiB, 0.6125488475024161%. Both candidates add 6354944 bytes at loop entry relative to R; logical history unchanged at 5683200 bytes, distinct storage identical in size, with one destination rather than 3700 step tensors for the selected group. Returned allocated increases 671744 bytes in both candidates, consistent with allocator rounding of preallocation (not a measured allocation-block mechanism). Reserved peak unchanged at 124 MiB. Previous attribute identity/lifetime, sequential replacement, direct destination identity and step-list release checks pass.

R and C final high-water interval is checks_accepted -> refractory_published: +5683200 bytes above checks accepted, with surrounding live allocations unchanged. F final high-water is loop_entry -> loop_complete, not publication; R/F/C loop cumulative peaks 104022528 / 104697344 / 104694272 bytes. Other interval peaks remain bounded where cumulative high-water does not increase; no exact isolated stack-kernel attribution. F saving is ~3.18% of the earlier M5a whole-training peak (156176896 bytes) solely as scale comparison, not a predicted or measured whole-training gain. This deterministic hidden-forward study cannot assess actual whole-training practical screen, larger H, other environments or resource-failure equivalence.

### Raw lightweight times (seconds)

| Arm | Wall round 1 | Wall round 2 | CPU round 1 | CPU round 2 |
|---|---:|---:|---:|---:|
| R | 4.082467830998212 | 4.649698807999812 | 4.080762400000001 | 4.606002999999999 |
| F | 4.792231997998897 | 4.461602036000841 | 4.7033171 | 4.436779899999999 |
| C | 4.672827710999627 | 4.1901148929991905 | 4.643139 | 4.237372499999999 |

Median local wall seconds R 4.366083319499012, F 4.626917016999869, C 4.431471301999409. Paired F change +17.385664661248267%, -4.04535389852243%; C +14.460858099574182%, -9.884165275606815%. Ratio of medians F +5.9740888666959036%, C +1.4976347842097448%. Opposite signs between rounds, no statistically established speedup, regression or non-regression. F raises a runtime concern but the existing >5% review flag is a whole-training criterion, not a local feasibility rejection gate. No further timing repetitions authorized.

### Bounded raw operator evidence

| Arm | Total events | CPU events | CUDA events | CUDA named annotations | CUDA other records | Raw JSON bytes |
|---|---:|---:|---:|---:|---:|---:|
| R | 7074 | 5634 | 1440 | 32 | 1408 | 4153728 |
| F | 7234 | 5762 | 1472 | 32 | 1440 | 4277937 |
| C | 7234 | 5762 | 1472 | 32 | 1440 | 4274840 |

Raw operator SHA256: R 753fffd7c4457ce91fe0cdb0bae394bca2e39b1741c9b7a2949d75ce325cbeb8; F 25f65ed28547564c3cb3fd052e7d1daef02db918bca59b9e7f2eef652edfd8a8; C e7ac8b68e19d48ac62b7f4b31ce1ae771ee67cd92f8eb10b90996decae2acbfa.

All profiles cover exactly t1024..1055, 32 unique chronological CPU step annotations and four CPU isfinite events inside each (128 per profile, 384 total). Device-qualified raw records and caps pass; no unresolved annotation issue. Counts:

| CPU operator/runtime | R | F | C |
|---|---:|---:|---:|
| aten::isfinite | 128 | 128 | 128 |
| aten::all | 160 | 160 | 160 |
| aten::stack | 32 | 32 | 32 |
| aten::copy_ | 128 | 160 | 160 |
| aten::select | 96 | 128 | 128 |
| aten::slice | 0 | 0 | 0 |
| aten::gt | 128 | 128 | 128 |
| aten::ge | 32 | 32 | 32 |
| cudaLaunchKernel | 1376 | 1408 | 1408 |
| cudaMemcpyAsync | 32 | 32 | 32 |
| cudaDeviceSynchronize | 1 | 1 | 1 |

Independent comparison of CUDA non-annotation event-name counts: reference 22 categories; both candidates retain each reference category and add 32 records of the boolean direct_copy_kernel_cuda elementwise kernel (one new category), no removed category. CPU launch count increases 32/1376 (~2.33%) in the sampled window, one extra kernel record per sampled timestep. Extrapolation to 3700 additional launches over T3700 is conditional on unchanged behavior; final stacks and deferred reductions excluded, not a measured total-forward launch increase. No observed extra per-step device-wide synchronization; the one synchronization may be a profiler boundary effect. Whole-step diagnostic profile, not isolated per-mask timing or primary runtime comparison.

### Accepted dispositions and closure

- **M2c.1 (F): retain as a scientifically verified research candidate only.** Exact 4.736328125 MiB local allocated-peak benefit and peak relocation confirmed; increased persistent allocator cost, additional per-step dispatch and uncertain runtime cost documented. Larger-H opportunity unverified. No production adoption or performance-screen waiver. Separate approval and native whole-training validation/full cumulative regression required for any future implementation.
- **M2c.2 (C): discontinue as an independent optimization candidate on current evidence.** Exact scientific equivalence within test grid, but measured local allocated peak increases 0.640625 MiB and no computational benefit established; preserve historical implementation and evidence. No further C measurements or adoption authorized.
- **M2c.3 remains deferred.** No combined recording or combined M2c/M5b candidate authorized. M5b.1 retained independently; M5b.2 discontinued; M5b.3 deferred. All other deferred packages remain unauthorized (M2b, M3c, M5c, S4, offloading, recomputation, interleaving).

Preserve production science, four original finite predicates, full coverage, rejection precedence, recording ownership/publication, RNG, previous optimizations, dependencies, existing 3005-test floor and unchanged memory/runtime acceptance thresholds (>=5% whole-training allocated saving in one mode, neither >5% regression; >5% median lightweight whole-training runtime regression triggers explicit review). Local results do not determine whole-training acceptance. No additional experiments or next optimization authorized.

**Stop at accepted M2c closure review.** Documentation-only commit on research branch; main remains unchanged; no merge or production implementation authorized. Retain the executed commit and original archives unchanged, do not use the documentation closure as a new measurement identity.
