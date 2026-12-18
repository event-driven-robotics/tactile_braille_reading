# M1b — forward-local tensor lifetime reduction

## Reference and scope

Approved after PR24 integration. Integrated M2a reference 89a6016a1388763a5d0e529775fc9e83cbf36ce6, tree 1b211284346f9d65f30290719d660c30ce3fa0ba, parents 99ee952b299eef1e6d49642a4a6b1a32a3661ee8 and 881659755a9161ec087451016f05f4c22d64a59c; PR Health Check 50385898806 passed. Preserve M2a branch, historical references and accepted M1/M2a limitations. Immutable snn.py blob 1e299a066cd811f267b681fddfd257783e53ed8a; neuron_models.py be5c748572667f05556f48416232e8c7a7354b9c; train_snn.py b65cda49ef117c167b5a78b27a8fe27cd56c934d; integrity 113c2b1566501abab919f841c3e8a606e26c3ba6. M2a validated 2757 tests and reduced local hidden allocated/reserved memory but not whole-train allocated peak (210.615 MiB).

Only snn.run_snn production ownership changes. Reuse exactly the M2a private selection predicate (both empty private sinks, no debug, no extended histories, no diagnostics); prior sink validation guarantees manual no-grad. Other private callers supplying both participate in this contract. Do not change public signature, selection for M2a hidden recording, BPTT, public/evaluation, debug, diagnostic or extended paths. This is safe for ordinary manual fallback as well: no autograd and no promised drive history. No new tensor copies, kernels, synchronization, GC, empty_cache, persistent layer state, or numerical changes. External instrumentation may retain its own tensors; weakrefs demonstrate object ownership, not a universal proof of allocator release.

## Downstream ownership and last consumers (integrated M2a snn.py)

| Local | Last consumer | M1b disposition |
|---|---|---|
| inputs | network integrity check and original caller | retain |
| expanded_inputs | input projection and same-forward eligibility handoff | retain (P5 contract) |
| mathematical weight proxies | input/recurrent/readout contractions, same-forward weight handoff | retain |
| input_projection | input finite check, hidden recurrent call and M2a recording context | release immediately after successful scope exit, before readout einsum |
| hidden_spike_history | readout einsum, network integrity, returned history, eligibility and monitoring | retain |
| hidden_pre_reset_membrane_history | network integrity, returned history, eligibility | retain |
| layer-owned clamp/ref/threshold/counters | publication, eligibility and diagnostics | retain |
| readout_projection | finite check, optional diagnostic clone, recurrence; extended drive history | release after last readout step, before stack; never bind ordinary drive alias |
| readout_membrane_steps | stack | release after successful stack, before softmax |
| readout_membrane_state | recurrence and final list entry | release together with list |
| readout_membrane_history | whole softmax, integrity, public result | retain |
| readout_activity | network integrity, result, score and eligibility consumers | retain |
| readout_drive_history | extended return only (alias of projection, not separate allocation) | do not create on ordinary route; other routes unchanged |
| auxiliary_histories / sinks | publication after original check_activity | retain exact order and identities |
| diagnostic clones, BPTT/synaptic histories | eager diagnostics or autograd | excluded |
| readout scalar settings, loop index | small scalar metadata | unchanged |

Original batched einsum shapes and operands, recurrent and readout transitions, list/stack operation, whole-sequence softmax, activity checks (including second native check), flag grouping and failure precedence unchanged. No cleanup on failed frames beyond releases already completed at a successful last-consumer boundary; traceback ownership not a contract. Allocation-failure timing may differ. No fallback/replay or substituted integrity checks. Preserve RNG, layer recording publication, no handoffs before accepted network activity, M1 batch-end cleanup and optimizer.

## Logical memory opportunity

FP32 B128 T3700 I24 C6: input projection = B*T*H*4 bytes; readout projection and complete list of readout step tensors = B*T*C*4 each. At H12 combined 45,465,600 bytes = 43.359375 MiB (21.6796875 + 10.83984375 + 10.83984375). H50 112.01171875 MiB, H450 834.66796875 MiB (theoretical). FP64 doubles these volumes. Aliases do not add storage. Do not sum to predict allocator peaks; step list becomes dead only after assembly, so its overlap during stack is retained. The whole returned history volume is unchanged. M2a first hidden allocated peak 143.491 MiB, complete first-forward 210.615 MiB, exit 128.995 MiB; downstream peak operation unmeasured. Logical finite-mask temporary for [B,T,H] is B*T*H bytes, sequential by tensor; implementation-specific temporary allocations unknown. Retain both network and native training checks. M2b direct readout recording deferred until last-consumer improvement assessed; M2c primarily hidden phase and deferred; no S4, offloading, replay or interleaving.

## Validation

Static allowlist, exact forward and reverse source restoration, source blobs for M2a, M1/S1 and integrity, unchanged public signature/readout helper, Python compile. Qualified runner preserves seven exported source blobs and four historical baseline identities, verifies Python 3.11.15 / torch 2.13.0+cu130 / CUDA13 and pip check. No local execution claimed during preparation.

70 focused cases: 24 exact network forward lifetime comparisons (CPU/CUDA FP32/64, Bellec/Frenkel, unquantized/binary/Q8, full/partial batch); 16 excluded route comparisons (public, single sinks, debug, diagnostics, extended, grad-enabled and BPTT); 14 failure cases (input check, hidden threshold, readout check, late recurrence, stack, softmax, post-activity check); 16 actual pinned-M2a native replay cases reusing accepted M1 training transaction checks (two epochs, full/partial batches, evaluation, monitoring, RNG, optimizer and prior-batch release). Exact reference is exported integrated M2a run_snn, same unchanged M2a hidden and training; CI may reconstruct source by reversing the reviewed edits and must verify Git blob hash before executing. No new tolerance. Observe projection references from actual finite checks, assert input dead before readout einsum and readout projection dead at stack entry, individual step tensors alive during assembly and dead at softmax and activity entry. Verify previous carried state is same actual object, returned assembled history and handoffs exact objects, excluded and baseline lifetimes unchanged. Instrumentation stores weakrefs/value hashes only, no frame-local snapshots. Failure comparisons require exact error/order, RNG/counters, prior or newly published attrs, empty handoffs; no cleanup guarantee for traceback frames. Existing independent S1/S2/M2a oracles and previous 2757 tests unchanged; cumulative 2827, zero failures/errors/skips on qualified machine.

## Bounded memory protocol

After static/focused/full gates only. Same M1/M2a synthetic B128 T3700 I24 H12 C6 FP32 Q8 hard reset/clamp/refractory, one epoch two full batches no evaluation, four serial fresh processes (one baseline/candidate per Bellec and Frenkel). Both execute M2a hidden recording (7400 writes per batch) and M1 cleanup. Exact scientific objects per mode (returned histories/layouts, handoffs, layer records, gradients, masters, Adamax, metrics and RNG), zero prior forward weakrefs at next entry. Keep scientific hashing outside measured consumer calls in memory arms. Record logical and deduplicated storage, live allocated/reserved and uninterrupted train-scope peaks. Synchronize at identical consumer boundaries in both arms, never per timestep; final recurrence step only. Samples: forward entry, input projection checked, hidden entry/exit, readout projection entry/completion/checked, final readout transition, stack entry/completion, softmax entry/completion, activity entry/accepted and forward exit. Adjacent phase peak lower/upper bounds derived from uninterrupted high-water marks: exact when new peak reached or bounds coincide; otherwise report interval. Boundary deltas are not necessarily phase peak deltas. Allocation sampling overhead and synchronization differ from uninstrumented runtime; no timing claim. Retain existing prospective screen >=5% lower whole-train allocated peak in one mode and neither >5% higher; report local/reserved results even if screen fails, review required. One pair per mode descriptive, no H450, no repeated runs or research training. Stop at M1b acceptance gate.


## Reviewed M1b acceptance — 2026-12-18

User accepted M1b within the documented scientific, environmental and performance limitations. Validated candidate 0409b47f527e4beebd78e42b36195c87f388ef6f, tree fdcd29bf75d098e2654dc5dea28cdbd4e6c7dd35, production snn.py blob dd11e3473a7c865ad58023500b90de16835f818a. Integrated M2a baseline and prior references above. PR24 post-merge Health Check 50386550342 passed. Acceptance changes this document only; validated source, tests and runner unchanged. Preserve implementation branch and all historical references. Require unchanged base/head, verified scope, successful PR-specific CI and mergeability before merge commit.

Evidence archive results/rsnn_memory_m1b/validation_20261218T210012Z_0qZGND.zip, retained locally and uploaded. Independently computed SHA256 5b7c126e4199f8e1c02c3b60c635c45e960fb71f56c9631cb4253c560efa22a3; ZIP CRC passed, 35/35 SHA256SUMS entries reverified. External sidecar not supplied. Exit 0; practical_screen_pass=true.

| File | SHA256 |
|---|---|
| baseline_identity.txt | adbd19e9ef0dfb97a71d0cbe32ea996aaec19feb0b35fef185658a352c143507 |
| candidate_identity.txt | 73c8a695c69d03a04198e3c998ac0e61aa23988d53f954428e1a7dc88f1c7b44 |
| delta.txt | 149ea3f8bd0601e1713ccee23b88c444927eb24ae04ae81ab4f0229159a5528b |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa |
| m1_baseline_identity.txt | b168c354cc4e42d52f1991926140950fae4766fa5217de8ffb90e1594ea15b58 |
| m2a_baseline_identity.txt | 417cf485d21bad2b737dfc4d1f4f4b0402b8dbefad2664c0e7b9cc633fb00c72 |
| s1_baseline_identity.txt | d9696178f6a25d54462747f16a609a0d411cc6919969ff2dfec5573a244ba5ea |
| s2_baseline_identity.txt | 9406669132ebc0e90baa2100cdebc680678c1959846874f598071afd49af6bfb |
| full_count.log | 0eeddc1b1d3a3dbaac97c17219a3944dda333c2d192aba5420024b5a2f0dd58e |
| full_regression.log | ac8d9be7e4ae1b870efdf2531512cea2bce67868eef8ce2c098eeddc68781fe2 |
| m1b_count.log | 1c1c9e6295f6ddc6ae5d0c8fa4d93e2f7abb9d330b858a1708532e1466191caf |
| m1b_focused.log | 74000e786f0ea0d0604527aa4c84fed5f37144d789e0756ac8f552280627a631 |
| memory_bellec_baseline.log | 8b8d7b83c3c0b9f00d8ba26ace0ea06bf9bb5592cb496318d267f4ae883040f5 |
| memory_bellec_candidate.log | 5d0a7b3382e7f1050711020c9b2e62fd632e8de1520a1dbe8bb39491ba19b448 |
| memory_frenkel_baseline.log | e8e97956348f716ff32180ef4f0494b5ba77ab0ddca63544ac4dffb4357cfb80 |
| memory_frenkel_candidate.log | 4daa39c38b19dd4a40e04bc430f5091d831a1a819781480c631891edd72c789c |
| memory_summary.log | c68c03059366601667a90cb09a96107b3f3ac143b18346992e69b43a4140714e |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| static.log | 13b5e3021c8652067dad475f60025cc42b59d8384866afb9ef6459a3e677850c |
| baseline_m1_train_snn.py | 7eff8de03218d7b8643fe0f61a72f7613a6e846dce6cf2629ad487edb51e4452 |
| baseline_m1b_snn.py | 92674015c9624e24534c36fa09747c33547556d3accc0d3a5783de7fb4f2d08d |
| baseline_m2a_neuron_models.py | 0ac4b1d21b46fdd29bd6d90ba330bc2be86237cb9b94e8e95cf4a13274dc22f7 |
| baseline_m2a_snn.py | 94a87c39cb0baeafdbd6a68832264af646d984e9293d3fb419407b8c34a10785 |
| baseline_neuron_models.py | 8437403e79933ff63db896a677e2be9bfeb04224dbdfb10b32697beef0785270 |
| baseline_snn.py | e95dd8c701b8c9507dcaad049d7b423cd4539b51c826baa428e84511369ea38e |
| baseline_train_snn.py | e3d9b519bf11a2aa88b4f046a05349a6453fe2311fb373847da235ba8b336244 |
| full_regression.xml | ab353c6ef2fdd2c68dfd2c380ce89c3f6d84adbcb9b45fdab3dc261b13ffc59a |
| m1b_focused.xml | 46d378b4ed63d6bc2aec283cbc0594b4219613d6512fe2b3bbad1e06fdd0bca1 |
| memory_bellec_baseline.json | 4cb6a15cd673b9493d833ceef7cf02dac9a3e94d8c92810d1b8b46cb34655f94 |
| memory_bellec_candidate.json | 54b7e92c8b11234f3b389b8627cb4d5390473659f4d774a2c1f386de3ce3211b |
| memory_frenkel_baseline.json | 5f27ee18409bdbe7fc69f98288bbb7dee0d37768929db52dbf35b90462a36b70 |
| memory_frenkel_candidate.json | 546a64e587a64178ad338e88826de147706e7933b6cb18b0bccd6feb7fb94445 |
| memory_summary.json | c68c03059366601667a90cb09a96107b3f3ac143b18346992e69b43a4140714e |

Seven independently recomputed reference Git blob hashes: baseline_m1_train_snn.py c3f126333a94f0992c3bd8934a02c485f3784ae0; baseline_m1b_snn.py 1e299a066cd811f267b681fddfd257783e53ed8a; baseline_m2a_neuron_models.py a390ba10ea0a60e4c9fdcf77c729c76165598033; baseline_m2a_snn.py 380f4d1b212a80457226cbcefe226643bae92ee3; baseline_neuron_models.py eb69f863221ff937ca9bcbb70b5c350ee37df642; baseline_snn.py 8743141870e4cc4dcf7d7314f04dab7455161ab1; baseline_train_snn.py c7ce2319108529041aff9affa52ce57083c924f0. Static 14/14; focused 70/70 (24 forward, 16 excluded, 14 failure, 16 native replay), cumulative 2827/2827; both JUnit reports independently checked unique identities and zero failures/errors/skips. Previous 300 S1, 128 S2, 44 M1, 182 M2a tests included; existing 20 warnings. Incidental 14.86 s focused and 179.21 s cumulative, not benchmarks. Qualified external environment $HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv; Python 3.11.15, torch 2.13.0+cu130, CUDA13, RTX3070 CC8.6; pip check passed. All four fresh-process arms completed; complete scientific JSON objects compared independently, exact per mode: returned history bytes/layouts, layer recordings, same-forward handoffs, gradients, masters, Adamax, metrics and RNG. No tolerances added.

### Measured allocator evidence

Identical Bellec and Frenkel results, two synthetic batches B128 T3700 I24 H12 C6 FP32 Q8 hard reset/clamp/refractory. Raw bytes, not theoretical logical sizes:

| First-batch boundary | M2a allocated | M1b allocated |
|---|---:|---:|
| forward entry | 46150656 | 46150656 |
| input projection checked / hidden entry | 77406208 | 77406208 |
| hidden exit | 135260672 | 135260672 |
| readout projection entry | 135260672 | 112527872 |
| readout projection complete / checked | 146627072 | 123894272 |
| recurrence complete | 157993472 | 135260672 |
| history stack entry | 157993472 | 123894272 |
| history stack complete | 169359872 | 135260672 |
| softmax entry | 169359872 | 123894272 |
| softmax complete / activity entry / accepted | 180726272 | 135260672 |
| forward exit | 135260672 | 135260672 |

M1b.1 removes 22732800 bytes (21.6796875 MiB) at first readout projection entry; M1b.2 adds 11366400 bytes (10.83984375 MiB) saving at stack entry; M1b.3 adds 11366400 bytes at softmax entry. Combined 45465600 bytes (43.359375 MiB) persists through activity acceptance. Second batch corresponding cumulative savings 23068672 / 34435072 / 45801472 bytes; final combined 43.6796875 MiB, extra 0.3203125 MiB beyond logical opportunity not assigned to a specific allocation. Both arms converge at forward exit each batch; second forward entry 66084352 bytes both; train exit 19928576 bytes both. Logical and distinct returned histories unchanged 68198400 bytes = 65.0390625 MiB. Both retain 7400 direct hidden writes per batch and zero of four prior forward weakrefs alive at second entry.

First hidden allocated peak identical 150460928 bytes (143.49072265625 MiB). First activity check exact allocated peaks 220845568 -> 175379968 bytes (210.61474609375 -> 167.25537109375 MiB); additional above entry identical 40119296 bytes (38.2607421875 MiB). The activity phase reaches the whole-train peak in both arms; underlying internal operation not isolated. Second activity allocated peak intervals [180423168,220845568] and [134621696,175379968] bytes, not exact local peaks. Whole-train allocated reduction 45465600 bytes (43.359375 MiB, 20.5870556569195%); reserved peak 276824064 -> 251658240 bytes (264 -> 240 MiB, 9.090909% reduction). First forward reserved peak 239075328 -> 213909504 bytes (228 -> 204 MiB). Practical screen passed both modes. Descriptive cumulative comparison to pre-M1 294759936 allocated / 367001600 reserved bytes: allocated reduction 113.849609375 MiB (~40.50%), reserved reduction 110 MiB (~31.43%); different instrumentation across campaigns, corresponding baselines reproduced previous peaks.

Accept within qualified environment and tested H12 workload only; one pair per mode, no universal or larger-H result, runtime non-regression unresolved. No repeat campaign. Preserve both existing activity checks, all scientific operations and historical branches. M3 read-only design review only; no implementation or experiments; defer M2b/M2c, S4, offloading, recomputation and interleaving.
