# M2a — direct allocation of hidden floating-point histories

## Scope and immutable reference

User approved M2a only after M1 integration. Integrated M1: 99ee952b299eef1e6d49642a4a6b1a32a3661ee8, tree 88f9faf3aa506305b75c457f52c8ca5b3228643d; PR23 head e7bc5c9c194ab66446229a6e406af3ce15ad0fa3 preserved. PR Health Check 50379559492 and post-merge Health Check 50380398060 succeeded. Immediate reference blobs: neuron_models.py a390ba10ea0a60e4c9fdcf77c729c76165598033, snn.py 380f4d1b212a80457226cbcefe226643bae92ee3, train_snn.py b65cda49ef117c167b5a78b27a8fe27cd56c934d. Retain all historical S1/S2/M1 exports and earlier R1/P5/N1/RI/CI02/S3 evidence. Do not promote numerical references.

Only ordinary native no-grad manual exponential hidden dynamics without synaptic filtering, debug, extended histories or forward diagnostics are eligible. Both existing private same-forward sinks must be supplied (other private callers supplying both participate in that contract). A private context manager in snn.run_snn scopes selection to the exact recurrent instance and input projection, and resets its ContextVar on every exit. The actual public recurrent call is preserved, including instrumentation; public signatures unchanged. Direct low-level/public calls, evaluation, trace capture, BPTT, grad-enabled manual, linear, synapse, subclasses and unsupported projection dimensions/dtype/device/layout/counter capacity retain eager list-and-stack. No new public flag, layer attribute or dependency. No replay or dynamic conversion after failure.

## Recording and lifetime contract

Allocate two final [B,T,H] contiguous tensors using carried spike dtype/device, after original counter initialization and connectivity mask setup, before the chronological loop. Same S2 transition, actual emitted spikes and reset tensors carried unchanged; recording only copies membrane and spikes into [:,t,:]. Require exact expected shape, dtype, device and contiguous strided source; do not allow copy_ broadcasting or conversion. Every normal completed step writes once to each buffer; no partial buffer is returned or published. The original bool clamp/refractory lists, CPU threshold scalars, synaptic finite flags, raw/threshold/reset finite flags, readout membrane list/stack and complete probability softmax are unchanged. Preserve chronological flag computation, deferred finite checks, prior attrs on rejected hidden forward, sequential recording publication, counters and RNG. Readout failure occurs after hidden publication and before handoffs as before. Ordinary unsupported inputs use original eager route before dynamics; unexpected malformed injected observations reject explicitly rather than silently coerce, potentially earlier than eager stack failure. Allocation/OOM timing can differ. These are explicit limitations, not evidence of universal error equivalence.

Preserve original full batched input and readout einsums, whole-sequence softmax, eligibility recurrence and M1 end-of-successful-batch release. No M2b/M2c, offload, replay, S4 or interleaving. The recording path is not a new numerical kernel for recurrence or projection.

## Theoretical storage

For B128 T3700 FP32 H12, two hidden histories = 45,465,600 bytes = 43.359375 MiB, unchanged logical returned storage; each is 21.6796875 MiB. H50: 180.664 MiB together; H450: 1625.977 MiB together (theoretical only). Eager stacking retains individual timestep tensors until each stack replaces its list; do not assume both entire histories simultaneously duplicated. Direct allocation removes retained earlier timestep membrane/spike objects and the final two stack allocations, but full buffers are live earlier and new copy kernels are introduced. Peak savings may shift to other phases, and runtime non-regression is not established. M1 measured 220845568-byte whole-train peak in earlier separate protocol, not a fixed expected peak under new instrumentation.

## Validation gate

Static script restores the two reviewed source deltas exactly against integrated M1, checks public signatures, unchanged S2 transition/readout helper, original call/carried state and unchanged train_snn.py, compiles all changed Python sources. Runner verifies clean pinned scope, six reference source blob hashes, qualified Python/PyTorch/CUDA and pip check. No local execution claimed when preparing the package.

Focused 182 tests: 16 independent scalar oracle direct-history cases, 64 exact pinned direct traces (four noise settings, four reset/clamp/autapse/ref configs, full/partial batch), 16 singleton/layout/ownership cases with original carried tensor identities and dead older observations, 14 direct numerical/invalid-grid failure cases, 2 explicit malformed-observation rejections, 2 noncontiguous projection fallbacks, 24 actual network handoffs/projection comparisons (three weight bit settings and two modes), 20 excluded routes, 4 rejected network handoffs, 16 exact native replay cases reusing accepted M1 lifetime and transaction assertions, 4 signed-zero recording comparisons. CPU/CUDA, FP32/64 as appropriate. Actual route counts required, no fallback accepted as positive direct evidence. Exact tensor bytes and metadata, reference oracle where applicable, no new tolerances. Pinned eager source used when exported; CI comparator uses actual unscoped eager route, not a claimed pinned replay. Full 2757 cases (2575 prior +182), no skips/errors/failures on qualified HomeStation. Existing tests unchanged. All scientific gates before memory arms.

## Bounded memory assessment

Use same synthetic workload as M1: B128 T3700 I24 H12 C6 FP32 Q8 hard reset/clamp/refractory, two full batches, one epoch, no evaluation, one fresh serial baseline/candidate process per Bellec and Frenkel (four arms, eight synthetic batch updates). Both arms execute integrated M1 train and cleanup; baseline uses pinned integrated M1 hidden/network functions, candidate uses direct native path. Require zero previous-batch forward weakrefs alive in both, exactly 7400 direct writes per candidate hidden phase and zero for eager, identical distinct and logical returned storage. Compare complete recorded scientific objects across arms, including exact history hashes/layouts, layer recording state, handoffs, gradients, masters, Adamax state, loss/accuracy, metrics and RNG. No broad timing campaign.

Synchronize at native train, forward and hidden phase boundaries equally for both arms. Reset allocator peak once immediately before native train; never reset inside train. Record allocated/reserved memory at each boundary, uninterrupted whole-training peaks, and hidden-phase peak bounds. A new cumulative peak during a hidden phase is the exact phase peak; if an earlier phase already dominates, report the interval from max(entry,exit) to cumulative peak, not an invented exact local peak. Measure logical and unique underlying history storage separately from allocated/reserved memory. Compare first/second hidden phase and whole-training peaks. Prospective practical screen: >=5% reduction in whole-train allocated peak in at least one mode with neither mode >5% higher; report local savings even if screen fails. One pair per mode is descriptive, not replicated significance, universal memory benefit or runtime claim. No H450 or repeat runs authorized. Review at M2a acceptance gate.


## Reviewed M2a acceptance — 2026-12-18

User explicitly accepted scientific validation and retained M2a for demonstrated local allocated-memory and reserved-memory benefits despite the failed prospective whole-training allocated-peak screen. Validated candidate 290e69e2764e4dc60462ae753cf43026c596924b, tree a965619b7c8e4be75f20512b91f37e2182e8fca9; production blobs neuron_models.py be5c748572667f05556f48416232e8c7a7354b9c and snn.py 1e299a066cd811f267b681fddfd257783e53ed8a; train_snn.py unchanged. Acceptance commit is documentation-only; preserve implementation branch and all historical references. Require unchanged base/head, verified scope and successful PR-specific CI before merge commit.

Evidence: results/rsnn_memory_m2a/validation_20261218T204212Z_h6mHry.zip, retained locally and uploaded. Computed archive SHA256 5ee991a8cb439551706007ee8cd3bdeba286d369347c568c4b3e484d1ee15f9b, CRC passed and all 33 internal SHA256SUMS entries independently verified. External sidecar not supplied. Exit 0; practical_screen_pass=false. Evidence identities:

| File | SHA256 |
|---|---|
| baseline_identity.txt | 417cf485d21bad2b737dfc4d1f4f4b0402b8dbefad2664c0e7b9cc633fb00c72 |
| candidate_identity.txt | 7d90b3b3d03f002bce720827e4e6963bb5e882a3d06f27ece2d9d9bc890220c3 |
| delta.txt | 7e05f0c91c1519a01a6ad0e8fb34f0ce18ec2e863b89163b966b6a9b6e721878 |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa |
| m1_baseline_identity.txt | b168c354cc4e42d52f1991926140950fae4766fa5217de8ffb90e1594ea15b58 |
| s1_baseline_identity.txt | d9696178f6a25d54462747f16a609a0d411cc6919969ff2dfec5573a244ba5ea |
| s2_baseline_identity.txt | 9406669132ebc0e90baa2100cdebc680678c1959846874f598071afd49af6bfb |
| full_count.log | 5261b80d26038dc65b143af59a80c5dbaed52e6ff5abcec22d210f0172d7fd78 |
| full_regression.log | 4ce872a86eaa1d107d08f036e468d1e662edaf3d2192c0dcbc35c38de1104f75 |
| m2a_count.log | bf615be25791b882ca29f4ee6ee39edcfea9ec5fee5a33a8e6ffcfaa21240a69 |
| m2a_focused.log | 6ffdc296c6ed5e1e3fc18cbc3f7b55fdd30dc432ff22149f926f2c840c63eb25 |
| memory_bellec_baseline.log | 47901d5d7a89e52c9a74b20411ab191ce589c5aee38a991c7649ca95b221e9e0 |
| memory_bellec_candidate.log | e41ff8934567d21c7d2fdd2fc122949bcf5f46d1af7d3e528b12bd81a2ba1837 |
| memory_frenkel_baseline.log | 6730dee94600f750fd1b1e136ba92434f7198e1600deac78b19699ea0f5bc4df |
| memory_frenkel_candidate.log | 500ae2c4a47bdde6cf150a712361245209373b23636cf942daf2427be3875843 |
| memory_summary.log | 01958216e7a26396d48860b6ce4fdd67544570efe6b891e7b5bfff73936866a3 |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| static.log | 56c742ff4051324eca38aaa85aab82a68b44bc5bb5b8123ecdffa807717891b9 |
| baseline_m1_train_snn.py | 7eff8de03218d7b8643fe0f61a72f7613a6e846dce6cf2629ad487edb51e4452 |
| baseline_m2a_neuron_models.py | 0ac4b1d21b46fdd29bd6d90ba330bc2be86237cb9b94e8e95cf4a13274dc22f7 |
| baseline_m2a_snn.py | 94a87c39cb0baeafdbd6a68832264af646d984e9293d3fb419407b8c34a10785 |
| baseline_neuron_models.py | 8437403e79933ff63db896a677e2be9bfeb04224dbdfb10b32697beef0785270 |
| baseline_snn.py | e95dd8c701b8c9507dcaad049d7b423cd4539b51c826baa428e84511369ea38e |
| baseline_train_snn.py | e3d9b519bf11a2aa88b4f046a05349a6453fe2311fb373847da235ba8b336244 |
| full_regression.xml | c9e4a34d3a5d6d085dc0d61cc82a038d8efcef6bd348d8011235cbbd28b35d78 |
| m2a_focused.xml | 6da90a72c826e17aeb20b083ca2f09a06380e2f924de904196b160ff376c1b7b |
| memory_bellec_baseline.json | df5e838c545b22dbebfa5c797a34bc2229cc5e0c89be88a030825193d919c66a |
| memory_bellec_candidate.json | bc3e3cb12952740e936587d2b0f7aa78b02685fb69442dd54cdd223a5fe6b949 |
| memory_frenkel_baseline.json | 7cd8b4aa361c3b920d850bd31e27746891f294886621ea649072c55da2fd3f16 |
| memory_frenkel_candidate.json | 5011d7683ece5515533d5a451223a56e54ec9c515e4fd5fcedff12278dc7852d |
| memory_summary.json | 01958216e7a26396d48860b6ce4fdd67544570efe6b891e7b5bfff73936866a3 |

Six independently recomputed reference Git blob hashes: baseline_m1_train_snn.py c3f126333a94f0992c3bd8934a02c485f3784ae0; baseline_m2a_neuron_models.py a390ba10ea0a60e4c9fdcf77c729c76165598033; baseline_m2a_snn.py 380f4d1b212a80457226cbcefe226643bae92ee3; baseline_neuron_models.py eb69f863221ff937ca9bcbb70b5c350ee37df642; baseline_snn.py 8743141870e4cc4dcf7d7314f04dab7455161ab1; baseline_train_snn.py c7ce2319108529041aff9affa52ce57083c924f0. Static 23/23, focused 182/182 in 21.38 s, cumulative 2757/2757 in 171.42 s, zero failures/errors/skips and unique JUnit identities. All previously accepted S1/S2/M1 tests included; existing 20 warnings; incidental times not benchmarks. Qualified external environment $HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv; Python 3.11.15, torch 2.13.0+cu130, CUDA13, RTX3070 CC8.6; pip check passed. All four memory arms completed; independently compared complete scientific evidence objects per mode, exact including history byte hashes/layouts, layer recordings, same-forward handoffs, gradients, masters, Adamax, metrics and RNG. No new tolerances.

### Accepted measured memory results

Both Bellec and Frenkel have identical recorded allocator values, B128 T3700 I24 H12 C6 FP32 Q8 hard reset/clamp/refractory, two batches, one fresh-process pair per mode. Raw bytes:

| Measurement | M1 | M2a |
|---|---:|---:|
| First hidden entry allocated | 77406208 | 77406208 |
| First hidden exit allocated | 135260672 | 135260672 |
| First hidden peak allocated (exact) | 161806336 | 150460928 |
| First hidden peak reserved (exact) | 213909504 | 169869312 |
| First forward exit allocated | 135260672 | 135260672 |
| First forward peak reserved | 283115520 | 239075328 |
| Second forward entry allocated | 66084352 | 66084352 |
| Second hidden entry allocated | 89156096 | 89156096 |
| Second hidden exit allocated | 134957568 | 134957568 |
| Second hidden peak allocated lower bound | 134957568 | 134957568 |
| Second hidden peak allocated upper bound | 220845568 | 220845568 |
| Second hidden peak reserved (exact) | 320864256 | 276824064 |
| Whole-train peak allocated | 220845568 | 220845568 |
| Whole-train peak reserved | 320864256 | 276824064 |
| Train exit allocated | 19928576 | 19928576 |

First hidden allocated peak decreases 11345408 bytes = 10.81982421875 MiB (7.011720480463756%); reserved peak decreases 44040192 bytes = 42 MiB (13.72549019607843% whole training). Whole-training allocated peak unchanged at 210.61474609375 MiB. Second hidden allocated peak is bounded, not exact: [128.70556640625,210.61474609375] MiB for both. Logical and distinct hidden history storage unchanged 45465600 bytes = 43.359375 MiB; four returned histories 68198400 bytes = 65.0390625 MiB. Zero prior forward weakrefs alive at second entry in both arms. Candidate 7400 direct writes per batch, baseline zero. Practical screen failed (0% whole allocated reduction); explicit retention for verified local/reserved benefit, not a retroactive change to the threshold. No runtime non-regression, larger-H extrapolation, universal memory benefit or replicated significance claim. No repeated validation. Remaining first-forward peak occurs after first hidden phase; precise operation unmeasured. Read-only downstream allocation/lifetime audit authorized; M2b/M2c and further production work remain unauthorized.
