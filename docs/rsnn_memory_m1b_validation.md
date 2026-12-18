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
