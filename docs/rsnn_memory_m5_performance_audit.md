# M5 — hidden computation and eligibility performance audit

## Status and immutable reference

Read-only audit authorized after M4b integration. No production modification, executable research probe, numerical experiment or timing campaign is authorized by this document. Integrated PR29 commit 64ebb7a1ced1fdc20a89d13c3dd2ed28ca9d8020, tree 177a56125fbb66cef478bae6f0a34d1a1df23cf6, parents 914338dd5909836ffc747d62aff59e14c50e2e60 and cff2492c75a2f5c43917f51329d7c7ce7cb55fde. PR-specific Health Check 50467030003 passed; post-merge run 50467323180 pending at audit preparation. Preserve implementation branch and all historical evidence. Require post-merge CI success before subsequent executable work.

Reviewed immutable source blobs:
- utils/neuron_models.py be5c748572667f05556f48416232e8c7a7354b9c
- utils/snn.py e1440d40243cff8b8679a67ff3ee573203cebd68
- utils/train_snn.py 77291cea62f5529f720bc767f6ec2428217d67c7
- utils/rsnn_integrity.py 600aed2f03fa5a0aad5cd772268a26ac7b6d837d

Preserve M1/M2a/M1b/M3b/M4b, S1/S2, 3005 existing tests, exact scientific comparisons, qualified external environment ($HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv; Python3.11.15, torch2.13.0+cu130, CUDA13, RTX3070), and both practical screens. Memory >=5% whole-train allocated reduction at least one mode, neither >5% regression; runtime >5% median lightweight wall-time increase in either mode triggers review. No tolerance changes. M3c/M2b/M2c/S4/offloading/recomputation/interleaving deferred unless separately approved.

## Evidence and scope of inference

Accepted M4b representative workload B128/T3700/I24/H12/C6 FP32 Q8 hard reset/clamp/refractory, one input copy, two full batches/one epoch, no eval, Bellec/Frenkel. Whole allocated 156176896 bytes (148.94189453125 MiB), reserved 169869312 (162 MiB). First hidden peak 150460928 (143.49072265625 MiB); second exact peak 156176896, difference 5715968 (5.451171875 MiB). Second hidden entry live 89156096 bytes and exit live 135293440 bytes. The baseline second hidden peak was bounded, not exact. M4b removed monitoring as dominant peak, not necessarily increased hidden memory. A further reduction of 5.451 MiB alone is only 3.66% of current whole peak, below practical screen; both batches and other phases matter.

M4b lightweight wall time Bellec 18.846500789 -> 19.531092994 s (+3.632% rounded), Frenkel 19.063079466 -> 18.543235845 s (-2.727%). Single paired samples, no reproducible speedup or statistical non-regression claim. Candidate diagnostic wall time Bellec 20.223886410 s, Frenkel 18.604884175 s; forward CUDA stream elapsed 9.85528/9.07069 s, eligibility 8.73603/8.0352 s, sum approximately 92% of diagnostic wall time. These are elapsed stream times, not summed GPU kernel activity or proof of host/device bottleneck. Forward includes input/readout projections, recurrent/readout loops and internal activity check; do not identify hidden recurrence time with entire forward. No H450 experiment or performance extrapolation. Raw evidence in docs/rsnn_memory_m4b_validation.md and retained archives.

## Hidden computation ownership and operation inventory

neuron_models.py:683-731 manual recurrent step; :928-954 counter update; :994-1213 recurrent compute_activity. snn.py:186-275 native call and handoff. Current route uses two preallocated contiguous FP histories, original carried membrane/spike tensors, writes once per observation; no recurrence driven by history slices. Input projection survives through hidden call. Old layer masks remain until sequential assignment after deferred integrity checks.

Let V=B*T*H*s bytes (s=4 or 8), M=B*T*H bytes for one bool history, P=B*H*s per carried FP step. H12 FP32 V=22732800 (21.6796875 MiB), M=5683200 (5.419921875 MiB), P=6144. H50 M=23680000 (22.5830078125 MiB); H450 M=213120000 (203.2470703125 MiB). Two previous masks + two new lists can coexist (4M logical before stacks); a stack creates another M before assigning the corresponding attr, and old attr release depends on other owners. Lists of new step tensors remain live until return; do not assume immediate old storage release or sum each intermediate as simultaneous. At H12, two FP histories + projection =3V=65.0390625 MiB, plus input 43.359375 MiB, old/new masks, scalar records, other owners. The observed 5.451 MiB second-batch difference resembles one M but is not attribution.

| Operation | Source count for 2 full batches | Investigation |
|---|---:|---|
| recurrent contraction | 7400 | stride/layout, dispatch and launch overhead |
| strict threshold indexed assignment | 7400 | possible dynamic-index overhead, profile actual dispatch |
| refractory suppression and counter update (enabled) | 7400 each | shape fixed but several comparisons, conversion and mutation |
| raw membrane/threshold difference/reset finite predicates | 22200 | retained scalar aggregate each timestep |
| synaptic drive finite predicate | 7400 | retained scalar each timestep |
| direct history copy calls | 14800 | strided batch-major destinations; preserve carried values |
| clamp and refractory step records (enabled) | 14800 combined | final stack allocation and previous attrs |
| CPU scalar threshold records | 7400 | actual threshold sampling only if configured and enabled |
| deferred final scalar flag reductions | 4 combined | two per hidden forward, distinct failure priority |

Counts are source calls, not GPU kernels or synchronization count. Readout and eligibility calls excluded. Two lists of T device scalar bool flags have 2T logical bytes=7400 per batch, but each individually allocated scalar can have larger allocator rounding; Python objects and CPU metadata not captured by CUDA allocation counters. Distinguish scalar tensor count, logical bytes, distinct storage and allocator live bytes; never estimate actual allocator footprint by assuming a rounding quantum. Keep all four predicates, per-timestep ordering and two deferred failure boundaries (raw/threshold/reset before synaptic); no per-step bool/item, short-circuit, caching or validation removal.

### Candidate ranking (hypotheses only)

1. M5a localization: measure hidden initialization, recording allocation, recurrence body, loop completion, deferred finite reduction, each mask/threshold stack and publication separately. Inventory previous masks via weakrefs and metadata; distinguish old attrs from new list elements. No early deletion. Preserve sequential publication (refractory then clamp then threshold) and existing rejection semantics; prior attrs preserved before publication, not atomic rollback after publication begins.
2. Fixed-shape spike generation: compare cost of zeros_like plus boolean indexed assignment versus possible strict comparison-to-dtype in isolated future exactness study. Do not assume boolean assignment necessarily uses nonzero or synchronizes on this backend. Preserve strict >0 (including signed zero, nonfinite rejection), dtype/layout, reset/refractory/counter mutation order, RNG, direct recording and public/excluded paths. P5a counter update already uses fixed-shape operations; do not duplicate.
3. Deferred flag representation: possible bounded/preallocated device records or aggregation, only after allocation/dispatch evidence. Must retain exact coverage and failure order; added per-step writes/reductions may offset memory savings. No production proposal yet.
4. Boolean mask assembly (M2c) potential larger-H opportunity, not authorized. Preserve actual raw-clamp gate >=, pre-step refractory mask, shape/dtype/layout, old layer attrs until original publication points. New recording must not be used as carried recurrence state.
5. Threshold scalar preparation/noise: one CPU shared scalar per timestep; no RNG for None/zero or disabled noise. No pre-generation, resampling, cast or change to actual realized threshold used for reset. Investigate host cost only.
6. Readout loop and projection time are within forward but separate from hidden. Keep original full einsums and whole softmax; earlier S3 exactness failures rule out assuming blocked projections equivalent. M2b remains deferred.

## Eligibility audit

train_snn.py:237-265 surrogate derivative, :1368-1571 state initialization, step/finalization and grads_batch. Existing S1 chronological carried state and P5c shared receiver coefficient; same-forward mathematical matrices, no full time-resolved eligibility tensors. Factorized trace route iff soft reset, no clamp and no autapses; frozen families not allocated and grad None. Preserve full temporal recurrence from t=0 even when delayed supervision skips earlier gradient additions.

For both hidden families trainable with receiver-specific traces, E=B*H*(I+H)*s. Frenkel persistent derivative traces E, Bellec E+E filtered. FP32 B128/I24: H12 .2109375/.421875 MiB; H50 1.806640625/3.61328125 MiB; H450 104.150390625/208.30078125 MiB. Factorized derivative storage B*(I+H)*s, Bellec still carries receiver-specific filtered traces. Excludes small carried spikes, psi, gradients, weights, arithmetic temporaries/workspace. Extended update has multiply then add, optional full trace gate multiply; Bellec also kappa*filtered plus psi*derivative. Old/new and intermediate tensors may overlap within a family update; actual peak and launch count unmeasured.

| Candidate | Potential | Contract / risk |
|---|---|---|
| batch-invariant scalar preparation | host dispatch reduction | grads_batch already validates nominal threshold and converts beta/kappa/multipliers; per-step derivative repeats nominal validation and gamma or dampening scaling. Preserve public helper and validation/fault precedence, scalar types and operation ordering; params mutation/custom call compatibility must be assessed |
| local trace temporaries | larger H memory and launch pressure | preserve recurrence arithmetic and rounding; no FMA or addcmul substitution without exactness |
| clamp gating | large trace temporary | preserve gating of entire recurrence, including direct input; 0*nonfinite behavior not interchangeable with masking |
| contractions | per-step launch/layout cost | 1 hidden feedback + 2 hidden gradient + 1 readout gradient contractions per supervised timestep with all families active; no changed summation order or time batching without exact evidence |
| surrogate arithmetic | repeated small kernels | exact support center from realized threshold, normalization by nominal, Bellec vs Frenkel scale, refractory zeroing; no approximate derivative |
| gradient accumulation | repeated arithmetic | preserve additive masters, per-family multipliers, delayed loss, frozen None, final structural diagonal clear, one Adamax update per batch |

Numerical contract: previous-spike hard reset factor or soft reset identity plus optional local autaptic Jacobian; current pre-clamp gate gates full trace; Bellec filters psi*state derivative, Frenkel uses instantaneous eligibility; readout filtered spikes, class error p-Y; no changed operation order, reduction order, TF32/autocast policy, precision or RNG. Source-level candidates are not verified improvements.

## Proposed M5a measurement-only protocol (separate approval required)

Use verified integrated M4b source exports and qualified fixture. Proposed initial campaign capped at six fresh serial arms, one per mode per protocol, no optimized candidate: (1) lightweight native timing control with raw native fields, (2) coarse hidden/eligibility memory localization with full scientific objects, (3) bounded operator profiling and coarse diagnostic timings. Two full batches each, same seed/fixture, no eval. Do not launch until exact protocol and runner authorized; do not repeat past M4b campaign or perform large-H training. If profiling unavailable in qualified environment, report blocker rather than install/change dependencies. Single samples descriptive, not acceptance screens for a non-optimization.

Memory instrumentation: exact reversible observation insertions only in isolated reference functions, AST identity after removing observer statements; verify all on-disk files unchanged. Need compile globals after nested observers installed. Measure hidden entry; state/counter init; direct history allocation; loop entry/exit; deferred raw and synaptic check boundaries; before/after each mask and threshold publication; hidden exit. Record live allocated/reserved, uninterrupted cumulative peaks, separate previous/current weakrefs and logical/distinct storage without keeping tensor references. For eligibility, measure initialization, loop entry/exit, finalization and completion; inspect representative early/middle/late steps via metadata if useful, not per-timestep synchronization. Report adjacent bounds lower=max endpoint live, upper=exit high-water, exact if new high-water or bounds coincide. Never reset peaks inside primary memory arm. Separate evidence hashing from scientific phase boundaries, compare complete evidence to accepted M4b objects. No forced reclamation, no mutated layer attrs, no new tensor copies except existing evidence capture. If prior peak not reproduced, distinguish instrumentation effect from scientific source behavior.

Timing: lightweight primary native wall/CPU/throughput and raw per-batch/epoch fields separate from scientific equality. Coarse CUDA events for input projection, hidden init/loop/aggregation/publication, readout projection/recurrence/softmax, activity, eligibility init/loop/finalize and outer transaction; retrieve after completion, no per-step sync. Bounded torch.profiler CPU/CUDA capture of at most 32 consecutive timesteps in one selected batch for hidden and eligibility separately, if supported; collect operator counts, CPU dispatch, actual CUDA kernel time, launches, synchronization and memory events as available. Profiled ranges clearly distinguished from normal lightweight times; instrumentation overhead and startup effects documented. Do not use inclusive operator times as additive totals or infer whole-train speedup from small sampled windows. Profile data must not include private real datasets, only synthetic fixture. Prefer metadata and operator summaries over enormous traces; cap trace size and retain failure artifacts. No additional runs if evidence insufficient without separate approval.

Gates: exact source identity, static scope/compile/observer reversal, scientific equality between diagnostic arms and accepted reference (full evidence for memory; final subset for lightweight/profiling), actual M2a writes, M3b coverage, M4b ownership, same RNG. Verify phase coverage and allocator bounds, preserve raw timing/event counts and environment. Report phase attribution and rank candidates by measured allocation/time, complexity and scientific risk. Do not change production or select a numerical alternative automatically. Future production candidates need full cumulative regression and independent memory/lightweight/diagnostic timing pairs, existing screens, exact replay and failure-path tests.

Stop at audit review. M5a measurement package and any executions require explicit subsequent approval. M5b eligibility optimization and M5c operation alternatives remain proposals only; M2c and all other deferred packages remain unauthorized.
