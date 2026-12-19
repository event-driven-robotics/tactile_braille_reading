# M5c — independent eligibility computation and temporary allocation feasibility

## Authorization and immutable reference (2026-12-19)

User accepted the read-only design assessment and authorized preparation only of M5c.1 contraction lowering, M5c.2 private fresh-result clamp gating, and M5c.3 batch-invariant scalar preparation/shared views. **No correctness or performance measurements before separate executable protocol approval.** Integrated PR32 main 119188a15f8e7207940805d23fba62b81cc59877, tree 5894d68bd2ec0b548f6a0d5f66bc7ac2d2aee604; post-merge Health Check 50479603299 passed full regression and clamp-boundary check. Existing 409 files unchanged; six research/documentation additions only. Preserve qualified external Python3.11.15/torch2.13.0+cu130/CUDA13/RTX3070 environment, 3005-test floor and all scientific/integrity contracts. M2c.1 and M5b.1 remain independent research candidates, not activated; M2c.2 and M5b.2 discontinued; M2c.3/M5b.3/M5c.4/M5c.5/M2b/M3c/S4/offloading/recomputation/interleaving and other deferred work remain unauthorized.

## Evidence and scope

Accepted M5a B128/T3700/I24/H12/C6 FP32 Q8 hard-reset/clamp/refractory anchor, two modes: sampled 32-step eligibility gradient region 27.353/27.407 ms, traces 17.827/11.320 ms, surrogate 11.606/11.152 ms, state 5.062/5.598 ms (Bellec/Frenkel). Per window einsum/bmm 128 each, mul 448/352, add 160/96, launch 1152/992. Named host-region diagnostic timings, not GPU busy time or representative whole-training speed; no new measurement. Existing P5c shares Jacobian, S1 carries chronological state, factorization already limited to soft/no-clamp/no-autapse, frozen families avoid allocations. Same-forward mathematical weights/expanded inputs, delayed supervision, full trace recurrence, readout learning signal and structural diagonal finalization retained. Previous M5a whole peak 156176896 bytes at hidden publication, not eligibility; local temporary savings cannot establish whole-training benefit. For both hidden families active, extended E=B*H*(I+H)*s and Bellec additionally E filtered; H450/B128/I24 FP32 theoretical 104.150390625/208.30078125 MiB, excluding temporaries. No larger-H measurement authorized.

Reference source utils/train_snn.py: _eprop_spike_derivative, _init_eprop_state, _step_eprop, _finalize_eprop, grads_batch; authoritative actual function definitions. Existing independent oracles scripts/tests/test_rsnn_streaming_s1.py and test_corrected_eprop.py; preserve existing tolerance for scalar/finite-sum independent comparison only, exact candidate/reference scientific bytes mandatory. No source mutation on disk, public dispatch or dependencies changed. Reversible exact text edits in isolated compiled functions, original grads_batch byte-identical including decorator and all validation, state initialization/finalization unchanged. All variants bind before timing. R original, L/G/V independent (never combine).

| Arm | Candidate | Exact scope |
|---|---|---|
| R | Immutable reference | Original step and surrogate; existing grads_batch, init/finalize |
| L | M5c.1 lowering | Six source contraction sites, six equation alternatives including both factorized expressions; explicit bmm/views only |
| G | M5c.2 gate reuse | Only original full clamp multiplication destination changes to mul_ on newly computed private trace result |
| V | M5c.3 scalar/view preparation | Lazy one-per-call amplitude calculation at first original scale site; omit redundant nominal validation only in isolated helper after unchanged grads_batch validation; share clamp/psi broadcast views within step at first original use |

L: feedback bmm([1,B,C],[1,C,H]).squeeze(0), outer/factorized/readout bmm([1,H,B],[1,B,I]).squeeze(0) (class/output widths as appropriate), receiver-specific bmm([H,1,B],[H,B,D]).squeeze(1). Same batch reduction dimensions; backend, stride, singleton behavior, reduction order and exact bits are hypotheses requiring validation. No fused accumulation, multiplier movement, combined contractions, time batching, precision policy or backend flags. Source-level Python helper call overhead included in local timing; no guaranteed GPU kernel reduction. Isolated contraction tests first, before native replay. Exact mismatch fails closed, not a tolerance exception; stop campaign for review before any further measurement.

G: preserve multiply, add, then gate multiply (including direct input and 0*nonfinite behavior). Never mask with where, clamp after a different arithmetic stage, mutate previous carried state, history, target or mathematical weight. Only fresh trace is in-place modified; source identity, version increments and prior trace immutability checked. Preserve normal chronological update/failure visibility; resource-allocation failure timing and tensor version difference of private newly produced tensor are intentional limits, no new rollback promise.

V: retain original arithmetic support center/normalization, scale multiplication and refractory masked fill. Same Python scalar operations, lazily performed at first actual original use (no eager gamma conversion or empty/all-frozen error). Reset cache each eligibility call; no mutation of params, no global cache or reuse across batches. Batch-invariant plain dictionary and builtin numeric gamma on controlled serial research route only; arbitrary live parameter mutation, dynamic hooks or custom numeric objects are not certified. Original public surrogate helper remains unchanged. Shared views created lazily at the original arithmetic operand sites, no early read of an unused gate or surrogate. No skipping previously evaluated unused history indexing in this first study. V tests grouped scalar/view preparation as one arm; individual benefits within V cannot be attributed separately without subsequent study.

Guarded candidate dispatch exists only inside research harness. CUDA FP32/64 ordinary strided tensors/leaf gradient targets, consistent shapes/dtypes/devices, ordinary dict, no autocast or inference mode, G only with supplied clamp gate; correctness explicitly enables CPU. Unsupported input/target types and layouts or V custom gamma fall back to immutable R. Public/production/BPTT routes not changed or patched. Research functions assume complete normal kwargs, no concurrent mutation and no user hooks; no guarantee for arbitrary invalid external invocation of this private research wrapper. Maintain original validation precedence, frozen None, existing grad identity, both target selection paths, final diagonal clearing only after successful full loop, RNG and forward handoff identity.

## Exact-first correctness campaign (planned 540 unique cases)

| Group | Count | Scope |
|---|---:|---|
| Contraction L vs R | 192 | Six equations x CPU/CUDA FP32/64 x four B/H/I/C shapes (singleton, two non-square small, anchor dimensions) x contiguous/strided operands; deterministic non-dyadic and signed-zero values, exact result bytes, operand/RNG immutability and output stride evidence |
| Standalone eligibility replay | 256 | Four accepted S1 reset/clamp/autapse configurations x 8 trainability masks x devices/dtypes x modes; preexisting grad, both implicit/explicit targets, exact every carried state and gradient prefix, final layout/identity, delayed supervision |
| Native forward/eligibility replay | 24 | Actual native run_snn same-forward handoffs x devices/dtypes x modes x none/1/8-bit; two successive full/partial forwards, frozen/trainable recurrent families, actual gradients, all states and RNG |
| Failure/fallback | 60 | Seven cases x devices/dtypes/modes plus four CPU-disabled cases; invalid nominal threshold, autapses, missing gate, invalid gamma, injected late step, all-frozen precedence and custom params |
| Nonfinite recurrence | 8 | CPU/CUDA FP32/64 both modes, inf/-inf/NaN/signed-zero inputs and false gates, exact raw scientific hashes and nonfinite gradient counts, no new finite check |

192 isolated pairs = 384 arm records; 348 four-arm cases = 1392 records; total 1776 scientific arm hashes (not a count of individual timestep or forward invocations). Every completed case must match R exactly, including tensor shapes/dtypes/devices/strides/storage offsets and bytes for carried state and gradients; isolated contraction intermediates may have different stride, which is recorded, not silently equated. Oracle pass on 32 all-trainable S1 configurations per arm (128 oracle comparisons) using unchanged explicit trace and finite-sum oracle implementations and their existing FP32 rtol3e-5/atol3e-6 and FP64 rtol1e-10/atol1e-12; archive actual/expected numeric pairs for independent residual verification, no relaxed exactness requirement. Correctness observers retain old references and capture CPU hashes only outside performance; old trace immutability, fresh G version, scale preparation count, exact partial gradients on rejected steps, frozen targets and RNG. No full training, optimizer or dataset evaluation. Synthetic grid is bounded, not universal scientific equivalence or resource failure proof. A failed gate stops the entire campaign with saved partial evidence, including mismatching completed record and case identity where possible; no automatic continuation, repetition or substitution. Candidate independence means no combined edits, not permission to bypass failed exactness.

## Bounded isolated eligibility performance protocol — 32 fresh serial measured processes

Each mode independently: four arms R/L/G/V, one allocation, two lightweight timing rounds (forward/reverse arm order) and one operator profile each. Total 8 allocation + 16 lightweight + 8 profile = 32 measured processes. Order all memory (Bellec then Frenkel), all lightweight (per mode R/L/G/V then V/G/L/R), all profile (Bellec then Frenkel). One unchanged native forward on deterministic synthetic first B128 samples from accepted M4b fixture generator (T3700/I24/H12/C6 FP32 Q8, hard reset/clamp/refractory, threshold noise configured, all families trainable, full supervision). Explicit initialization/noise seeds 3071/1317; fresh fixture, not a reproduction of historical M5a training state. No optimizer, real data, epochs, validation or HPO. Native weight/input handoffs, actual masks/realized thresholds and strided time-major views. Drop unused readout membrane; retain layer-owned recordings. Exactly one unmeasured R eligibility call on same histories per process, capture reference gradients and clear only target gradients to None before assigned measured call. Include original grads_batch validation, state init, all chronological steps and finalization; candidate dispatch/first lazy prep included. Source compilation/binding, forward, warmup, hashing outside measured interval. Verify actual inputs/masters/recordings, noise/global RNG, gradients and no state release regressions. Independent checker after each arm, cross-arm exact evidence for each mode.

Allocation: sync entry, init-entry, initialized, loop complete, finalized and return; one reset after warmup and before entry, uninterrupted cumulative allocated/reserved peaks; independent adjacent bounds. Coarse state metadata only; no per-step observation, distinguish logical storage/backing views and allocator high-water, weakref state released after call. Primary local peak and increment over entry; no whole-training peak prediction. Lightweight: one synchronized wall/process CPU interval including entire eligibility call, no additional internal synchronization or per-step instrumentation; preserve raw two rounds and descriptive paired ratios/medians, no significance claim. Reserved/allocated entry/exit outside timing. Profiling: one window per arm/mode, t1024..1055 inclusive (32 consecutive steps); 8 windows, 256 sampled steps total. CPU/CUDA memory-enabled events, no shapes/stacks; plain unique M5c_step_t* labels; use prior M2c bounded raw-capture mechanism. Retain raw before annotation gates, <=250000 events/32MiB per window, partial evidence on failure where available. CPU/CUDA records separated, require actual CUDA other events; check exact CPU scope chronology, four bmm per step and original four einsum per step except L zero, G additional mul_ records. Report counts for views/copies/mul/add/launch/sync; no inference that event count equals physical kernel launches or whole-step inclusive times sum to GPU busy time. Profiled wall time not primary. No extra windows, repetitions, larger H or whole training authorized.

## Runner and review gate

Runner pins baseline ancestry/tree, all 409 existing blobs/modes, exactly six new files, four production source exports and both unchanged oracle exports. Reuses accepted M2c environment verifier: Python3.11.15, torch2.13.0+cu130, CUDA13, RTX3070, exact environment SHA256 ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 and runtime/GPU SHA256 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42, pip check and profiler capability. Compile scripts and generated reversible variants, no optimized assertions. Separate --prepare-only or --execute-approved (requires subsequent approval). Execute correctness once, independent saved-record verification before performance, 32 serial processes with check after each, final summary, archive all source/identity/environment/JSON/JSONL/raw profiles/logs/order/status with internal and external SHA256 even on failure. No automatic retry. Preparation source-reviewed through connector; qualified workstation compilation/runtime pending. No new correctness or performance data claimed.

Keep memory/time co-primary, exact science mandatory. Existing practical screen >=5% whole-training allocated reduction at least one mode, neither >5% regression; >5% median lightweight whole-training runtime regression triggers review. Preserve 3005 cumulative tests. Local evidence not automatic adoption; later production candidate requires separate approval, full cumulative regression and independent native whole-training validation. **Stop now at executable feasibility protocol review.**


## Completed feasibility evidence and accepted dispositions — 2026-12-19

**Status: independent M5c feasibility completed and accepted; production adoption not authorized.** The earlier sections are preserved as the historical preparation protocol. The user subsequently authorized execution at the pinned research commit and accepted all 540 exact correctness cases, 1,776 scientific evidence hashes, 128 independent oracle comparisons and 32 isolated performance measurements. This closure supersedes the earlier outstanding execution/review status without modifying the protocol or numerical evidence.

### Immutable evidence and execution identity

Preserve the original `feasibility_9cs2rba_.zip` and `feasibility_9cs2rba_.zip.sha256` unchanged under the original M5c worktree's results/rsnn_memory_m5c directory. The archive is an external evidence artifact, not a newly tracked Git artifact. Preserve the full raw files, generated variants, logs, manifests, prior archives and historical references.

| Evidence | Identity |
|---|---|
| Archive SHA256 | bf98f135c77f19729d6ac1b3cffc78b5592d4c22fa458cc0810d2e6bdbce4ee5 |
| Internal SHA256SUMS SHA256 | 1ae4151515fa1ad25ba8fe16b330458bfe954193868ce355bcafac7859872c4d |
| correctness.jsonl SHA256 | 4530fbd0af7328c35078c7dc054303c8627f46acd8f4b82ba17b4843140fd09a |
| m5c_summary.json SHA256 | e85d75dfdfc3a9bc4c89eebf8d16bd9ac9972484beb3efbafa18ff90dfcf41fb |
| environment.txt SHA256 | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| runtime.txt SHA256 | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| Executed research commit | 5a723c3543f9482a931784f7cc1be76efb312d90 |
| Executed research tree | bb3278c9944ba5b748b1e0d45497ba665863a494 |
| Baseline commit | 119188a15f8e7207940805d23fba62b81cc59877 |
| Baseline tree | 5894d68bd2ec0b548f6a0d5f66bc7ac2d2aee604 |
| Exit status | 0 |

External sidecar matches; 147 unique ZIP members, all CRCs pass, 146 internal SHA256 entries exactly cover the remaining members. Six exported production/oracle Git blob identities independently recomputed: neuron_models.py be5c748572667f05556f48416232e8c7a7354b9c; snn.py e1440d40243cff8b8679a67ff3ee573203cebd68; train_snn.py 77291cea62f5529f720bc767f6ec2428217d67c7; rsnn_integrity.py 600aed2f03fa5a0aad5cd772268a26ac7b6d837d; test_corrected_eprop.py 989689d9e8207e370bc84a967c82910304d92dfb; test_rsnn_streaming_s1.py a0a1264aab3fd7323f2ac90235bc51f2afcf2ade. Archived Python exports compile. Original execution identity and qualified environment retained.

### Exact scientific and independent oracle evidence

540 unique saved case records: 192 isolated contraction comparisons (R/L), 256 standalone eligibility replays, 24 native forward/eligibility replays, 60 failure/fallback cases, 8 nonfinite recurrence cases. All 1,776 recorded scientific arm hashes recomputed against the archived common reference values and matched; workstation correctness and independent checker passed. Original chronological arithmetic, carried state, cumulative gradients, gradient identity, private trace ownership, all trainability combinations, quantization, autapses, delayed supervision, failure order, nonfinite behavior and RNG exact within tested configurations. No numerical experiment repeated during evidence review. Recorded hashes verify the archived evidence, not universal bitwise equivalence or resource failure equivalence.

128 independent oracle comparisons across 32 all-trainable configurations and four arms; 4,224 actual/expected array pairs containing 26,112 scalar comparisons independently checked. Maximum normalized residual abs(actual-expected)/(atol+rtol*abs(expected)) = 0.005117237833940132, about 0.512% of allowed tolerance. All existing FP32 and FP64 independent oracle tolerances unchanged; exact reference comparison remains mandatory.

All 32 authorized performance records completed. Order: memory Bellec R/L/G/V then Frenkel R/L/G/V; lightweight Bellec R/L/G/V then V/G/L/R, followed by Frenkel in the same round order; profile Bellec R/L/G/V then Frenkel R/L/G/V. One unchanged native forward and one unmeasured R eligibility warmup per process, one measured assigned eligibility call. No optimizer, training campaign, additional repetition or larger-H test.

### Exact allocation evidence (bytes)

| Measurement | Bellec R/L/G/V | Frenkel R/L/G/V |
|---|---:|---:|
| Entry allocated | 123899392 | 123899392 |
| Returned allocated | 123902464 | 123902464 |
| Allocated peak | 124820992 | 124452352 |
| Allocated peak increment | 921600 | 552960 |
| Reserved peak | 169869312 | 169869312 |

All four arms identical for each mode; all state release checks and interval bounds pass. No local measured peak reduction for any candidate; 162 MiB reserved peak unchanged. Allocation accounting below is cumulative operator-level accounting, not simultaneous live memory or allocator peak, nor a measured larger-H or whole-training gain.

### Raw lightweight times (seconds)

| Mode | Arm | Wall round 1 | Wall round 2 | CPU round 1 | CPU round 2 |
|---|---|---:|---:|---:|---:|
| Bellec | R | 4.197111782999855 | 4.2701396600004955 | 4.191102599999997 | 4.263964600000001 |
| Bellec | L | 3.746433895001246 | 4.192375959999481 | 3.7404557 | 4.189129300000001 |
| Bellec | G | 3.9897211309998966 | 4.05479599300088 | 3.9832914000000006 | 4.051187399999998 |
| Bellec | V | 4.347716184000092 | 4.259281622998969 | 4.339537799999999 | 4.2518053999999985 |
| Frenkel | R | 4.088358830000288 | 4.206741202000558 | 4.0847318 | 4.2059292 |
| Frenkel | L | 3.7174492239992105 | 4.174922983000215 | 3.711547600000001 | 4.159008899999998 |
| Frenkel | G | 3.826099823001641 | 3.8161940169993613 | 3.8232301 | 3.809388499999999 |
| Frenkel | V | 4.357571602999087 | 3.8536947419997887 | 4.351698600000001 | 3.8516613000000017 |

| Mode | Arm | Median wall seconds | Paired change round 1 (%) | Paired change round 2 (%) | Ratio-of-medians change (%) |
|---|---|---:|---:|---:|---:|
| Bellec | R | 4.233625721500175 | 0 | 0 | 0 |
| Bellec | L | 3.9694049275003636 | -10.73780998218946 | -1.8211043711157116 | -6.241005024558133 |
| Bellec | G | 4.022258562000388 | -4.941270633772044 | -5.043012269991898 | -4.9925801996707815 |
| Bellec | V | 4.303498903499531 | 3.5882866310649852 | -0.2542782640866825 | 1.6504336140181097 |
| Frenkel | R | 4.147550016000423 | 0 | 0 | 0 |
| Frenkel | L | 3.9461861034997128 | -9.072334925186876 | -0.7563626444434313 | -4.855008661110494 |
| Frenkel | G | 3.8211469200005013 | -6.4147746786362365 | -9.283841487930555 | -7.8697808282172215 |
| Frenkel | V | 4.105633172499438 | 6.584861657037577 | -8.392397893002645 | -1.0106410613320738 |

Negative change is faster. L and G faster in all four descriptive pairs, V faster in two. G more consistent in magnitude than L. Only two timing pairs per mode at one H12 workload; no statistical significance or whole-training acceleration/non-regression claim, no automatic repetition.

### Bounded raw operator evidence

| Mode/arm | Raw events | CPU events | CUDA records | CUDA named annotations | CUDA other records | Raw JSON bytes |
|---|---:|---:|---:|---:|---:|---:|
| Bellec R | 7778 | 6530 | 1248 | 32 | 1216 | 4324812 |
| Bellec L | 6178 | 4930 | 1248 | 32 | 1216 | 3648723 |
| Bellec G | 7778 | 6530 | 1248 | 32 | 1216 | 4324337 |
| Bellec V | 7586 | 6338 | 1248 | 32 | 1216 | 4241290 |
| Frenkel R | 7170 | 6082 | 1088 | 32 | 1056 | 3934127 |
| Frenkel L | 5570 | 4482 | 1088 | 32 | 1056 | 3256502 |
| Frenkel G | 7170 | 6082 | 1088 | 32 | 1056 | 3933987 |
| Frenkel V | 7042 | 5954 | 1088 | 32 | 1056 | 3880142 |

Raw profile SHA256 (files profile_<mode>_<arm>_operators.json):
- Bellec R ea5ca69c4bb5856cd9d5533bc7334359a7bb1b3b1c0152a6a534ba2f530f774d
- Bellec L 86cc2a9c68f1f9c5352769bb4df3b35f033a50e4684667f71c07b91c19ee1632
- Bellec G afe76922a4fe1915dadc4754802e4ae4d0cc10bbddd4a59b251cb642cc740405
- Bellec V 0ca2022f8bfb7749e80af126dbfaac32110dc4e28bb87251010653d85003fb58
- Frenkel R 17d23f13b417a21db3a2d0cf85653693546a165f5821c5259a6f38030d82593c
- Frenkel L ec748058568460f57ce2e61f9b4408f381547ca2f7046839c8d1dd825e640272
- Frenkel G 151bf455d8dfeb20644693cdde518b5755aca497732a68231501e38c82859fd7
- Frenkel V 73d94420b72ee705449c045bf5ac8c50cf7a9b9b90b17629b590ef58af342521

All eight windows cover t1024..1055, exact 32 chronological CPU step annotations per window, four bmm per step (1024 total), raw event and byte caps passed, actual CUDA records present. CPU operator/runtime counts per 32 steps:

| Operator | Bellec R | L | G | V | Frenkel R | L | G | V |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| aten::einsum | 128 | 0 | 128 | 128 | 128 | 0 | 128 | 128 |
| aten::bmm | 128 | 128 | 128 | 128 | 128 | 128 | 128 | 128 |
| aten::mul | 448 | 448 | 384 | 448 | 352 | 352 | 288 | 352 |
| aten::mul_ | 0 | 0 | 64 | 0 | 0 | 0 | 64 | 0 |
| aten::add | 160 | 160 | 160 | 160 | 96 | 96 | 96 | 96 |
| aten::add_ | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 96 |
| aten::unsqueeze | 416 | 416 | 416 | 352 | 352 | 352 | 352 | 320 |
| aten::permute | 640 | 64 | 640 | 640 | 640 | 64 | 640 | 640 |
| aten::transpose | 0 | 96 | 0 | 0 | 0 | 96 | 0 | 0 |
| aten::reshape | 256 | 0 | 256 | 256 | 256 | 0 | 256 | 256 |
| aten::view | 352 | 0 | 352 | 352 | 352 | 0 | 352 | 352 |
| aten::select | 256 | 256 | 256 | 224 | 256 | 256 | 256 | 224 |
| aten::copy_ | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 96 |
| aten::clone | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 96 |
| aten::contiguous | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cudaLaunchKernel | 1152 | 1152 | 1152 | 1152 | 992 | 992 | 992 | 992 |
| cudaMemcpyAsync | 32 | 32 | 32 | 32 | 32 | 32 | 32 | 32 |
| cudaDeviceSynchronize | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

Independent raw CUDA non-annotation event-name counts equal across all arms within each mode (Bellec 17 categories, 1216 records; Frenkel 18 categories, 1056 records). Do not equate annotation records or all CUDA events with physical kernel launches; one synchronization may be a profiler boundary effect. No measured additional sampled launches or copies. Detailed operator profiles are diagnostic, not primary timing or proof of unchanged dispatch in every workload.

L removes 1600 CPU events per window in both modes (24.50% Bellec, 26.31% Frenkel rounded), removes einsum and most layout preparation, preserves all four underlying bmm contractions and observed copies/clones. G replaces exactly 64 out-of-place gate multiplications with private fresh-result in-place multiplications. CPU aten::mul device-memory accounting Bellec R 28999680 -> G 21921792 bytes; Frenkel R 15040512 -> G 7962624 bytes. G aten::mul_ device-memory accounting zero. Exact cumulative reduction in each 32-step window 7077888 bytes = 6.75 MiB = 221184 bytes per sampled timestep = B*H*(I+H)*4 at B128/H12/I24. This confirms removal of two full gate-result allocations per sampled step, not a measured reduction in peak or physical memory traffic. V removes 192/128 CPU events per window (Bellec/Frenkel) and prepares amplitude once per eligibility call on the qualified path, but no consistent speed benefit; grouped scalar/view contribution not individually attributable.

### Accepted dispositions and closure

- **M5c.1 (L): retain as a scientifically verified independent research candidate.** Document exact contraction lowering, reduced host dispatch, unchanged sampled GPU operation counts and 4/4 faster descriptive timing pairs. No peak-memory gain demonstrated. Separate production scope and native whole-training validation required.
- **M5c.2 (G): retain as a scientifically verified independent research candidate, highest priority for subsequent production implementation assessment.** Small isolated transformation, exact private fresh-result ownership and arithmetic, verified temporary-allocation elimination, unchanged measured peak and sampled GPU counts, 4/4 faster descriptive pairs. Larger-H benefit remains unverified. No production authorization or practical-screen waiver.
- **M5c.3 (V): discontinue as currently designed.** Scientifically exact and fewer redundant host/view operations, but 2/4 faster pairs and inconsistent timing; additional cache/view complexity not justified on current evidence. Preserve historical implementation and evidence; no additional V experiments authorized.
- Retain M2c.1 and M5b.1 independently as verified research candidates; preserve M2c.2/M5b.2 discontinued, M2c.3/M5b.3 deferred. No combined L/G or other candidate combinations; M5c.4/M5c.5 and all other deferred packages remain unauthorized.

Preserve exact scientific arithmetic, chronological recurrence, gradient targets, ownership, failure semantics, RNG, all original integrity checks, previous optimizations, dependencies and the 3005-test cumulative floor. Existing thresholds unchanged: at least 5% whole-training allocated saving in one mode, neither above 5% regression; greater than 5% median lightweight whole-training runtime regression triggers review. Local feasibility is not whole-training acceptance. Any later production implementation assessment, full native validation or exception requires separate approval. No additional experiments or advance to production implementation before closure review.

**Stop at accepted M5c closure review.** Documentation-only commit on research branch; main remains unchanged; no integration PR, merge or production implementation authorized. Retain the original execution commit and archives unchanged; closure documentation is not a new numerical execution identity.
