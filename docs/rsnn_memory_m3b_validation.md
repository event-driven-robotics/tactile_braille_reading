# M3b — native bounded integrity-validation allocation reduction

## Reference and scope

Approved after PR26 integration. Integrated M3a c8c9ec16d8d8b3a3521c116b2f4d35afd7b48637, tree 36d27326b70fc0dd620f1cd870ba76aa38f9e4e5; parents fdc220c75520903a9e489fbe4778bb3a6b0b1efd and d5059ac4f802af8f43d2fb2c278c971f476e3b1a. PR26 Health Check 50391162744 successful. Preserve feasibility branch and all historical references. Immediate production blobs integrity 113c2b1566501abab919f841c3e8a606e26c3ba6, snn dd11e3473a7c865ad58023500b90de16835f818a, train b65cda49ef117c167b5a78b27a8fe27cd56c934d. M3a exact 250/250, six isolated arms; K1048576 selected, K262144 remains research alternative.

Only three production files modified. Private ContextVar boolean scoped to actual existing check_activity calls, reset in finally, no tensor references; stage must be "network activity". Internal run_snn uses existing M1b release_forward_locals predicate (both private handoffs, no debug, extended or diagnostics, prior handoff validation requires manual no-grad). Native train second check executes outside forward no-grad; select via eprop and no debug/extended, preserve ambient grad mode and original detach/no_grad inside finite_tensors. No shared cached result or change to check_activity function itself. Other callers deliberately providing both private handoffs participate in native contract. Public interfaces unchanged. CPU, small, noncontiguous, nonstrided, expanded, unsupported dtype, subclass, conjugate/negative view fall back; bounded only CUDA exact torch.Tensor contiguous strided FP32/64 >1048576. Offset contiguous slices use view(-1), no copy. All regions processed, scalar logical_and_ on device, no short circuit or explicit host transfer; preserve outer validation, grouping, rejection, message, precedence, failure-only diagnostics. Existing checks remain in same position; no change to other finite stages, projection, eligibility, optimizer, M1/M2a/M1b, evaluation, debug, extended, BPTT. No new public setting or research instrumentation in production. Allocation-failure timing can differ; actual backend synchronization not profiled.

## Validation

Static exact forward/reverse transformation of three production sources, same signatures and all unrelated functions, unchanged neuron source, compile and no full copy/host scalar transfer in bounded predicate. One existing test file changes only its CI historical reconstruction adapter: reverse M3b edits, verify exact integrated M1b blob, then reverse M1b edits to existing pinned M2a blob; original assertions, case count and exported reference route retained. No numerical baseline rebasing. Runner exports and verifies ten immutable reference source blobs including historical S1/S2/M1/M2a/M1b and immediate M3b, qualified Python3.11.15/torch2.13.0+cu130/CUDA13/RTX3070 and pip check. No local execution claimed during preparation.

130 focused cases planned: 30 actual K boundary special-value cases, 20 clean CPU/CUDA FP32/64 dispatch sizes, 22 excluded layout/dtype cases, 2 offset/multiple group cases, 5 mixed-device cases, 1 scope/stage restoration, 18 actual forward dispatch routes, 8 internal rejection/precedence cases, 16 exact native replay, 4 returned-activity failure, 4 excluded native replay. Independent expected exceptions/coverage; actual torch.isfinite region metadata observed without retaining tensors. Test-only K16 on small native/forward fixtures to force actual bounded dispatch without huge simulations; actual production K used on large predicate and memory arms. Both existing activity calls observed, native second ambient grad enabled, internal no-grad; faults before first handoffs and second after accepted forward, no optimizer update for rejected batch; exact error, recording/RNG and native transaction comparisons. Pinned reference functions compiled from verified immutable source (or exact reverse source reconstruction in CI); actual unchanged helpers retained. Cumulative 2957 = 2827+130, zero errors/failures/skips on qualified machine. Prior test fixtures unchanged except reconstruction adapter. No new tolerances.

## Bounded memory assessment

Only after static, focused and full gates. Same synthetic B128 T3700 I24 H12 C6 FP32 Q8 hard reset/clamp/refractory two batches, one epoch, no evaluation, four serial fresh processes, one pair Bellec/Frenkel. Both arms use M1, M2a (7400 writes per batch), M1b (last-consumer weakrefs); pinned M1b run_snn/train baseline versus actual M3b. Both existing activity checks observed separately, candidate four large tensor checks (two B*T*H, two B*T*C) each boundary, actual K regions, baseline zero scoped calls. Preserve entire scientific object equality including returned histories/layouts, handoffs, layer records, gradients, masters, Adamax, metrics and RNG. Zero prior forward weakrefs at next entry. No extra training or optimizer action.

Use prior forward-phase observer plus entry/exit of native returned-activity check. Synchronized matched boundaries, no per-chunk sync; reset allocator peak once before train. Report live allocated/reserved, uninterrupted cumulative peaks, adjacent phase peak bounds (exact only if new high-water or bounds coincide), logical/distinct returned storage. Native second check measured independently as a phase interval, not resetting cumulative peak. Scientific hashing outside consumer calls; instrumentation may affect allocator, compare new baseline independently. Isolated M3a overhead 38.261->7.002 MiB FP32; theoretical native headroom 23.765 MiB before existing hidden peak, not guarantee. Practical screen unchanged >=5% whole-train allocated reduction at least one mode, neither >5% regression. One pair/mode descriptive, no runtime claim, no wider-H or repeat campaign. Stop at M3b acceptance gate; M3c/M2b/M2c/S4/replay/offload/interleave deferred.


## Reviewed M3b acceptance — 2026-12-18

User accepted scientific validation and explicitly retained K1048576 despite the failed prospective 5% whole-training allocated-memory screen, for measured local and whole-training benefits. Validated candidate 997663529d1526f4caa6933d40d681f26fba89ad, tree c85d8518d2ecf27f88d8c20bd063216029d324a1; production blobs integrity 600aed2f03fa5a0aad5cd772268a26ac7b6d837d, snn e1440d40243cff8b8679a67ff3ee573203cebd68, train d45488ee265915cdbcfc3d9f29d50f4a66419163. PR26 post-merge Health Check 50391920123 passed. Acceptance changes documentation only; preserve all historical references and implementation branch. No redefinition of practical threshold. Require verified unchanged base/head, scope, PR-specific successful CI and mergeability before merge commit.

Evidence archive results/rsnn_memory_m3b/validation_20261218T214924Z_kCZ3wM.zip, 255450 bytes, SHA256 27980e9cf0ac6804266f263202bd4be9e70f31f2b6dc0a30985842fc3a5cd164; CRC passed, 40/40 internal checksums independently verified, external sidecar not supplied. Exit 0; practical_screen_pass=false. Qualified external environment $HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv; Python 3.11.15, torch 2.13.0+cu130, CUDA13, RTX3070; pip check passed.

| Evidence file | SHA256 |
|---|---|
| baseline_identity.txt | 8469a88b6e82672b96cc9bb66903a646302d2dfd288cc298df34d3c7ec5da162 |
| candidate_identity.txt | 5cd7cfc434f92ad36c19bce94940d38b2a51ef2046609af5d3fafc78020bd829 |
| delta.txt | 92e6374e2847c018448b1013af5b0aa773f06919bc85399e411c8ad05cd18264 |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa |
| m1_baseline_identity.txt | b168c354cc4e42d52f1991926140950fae4766fa5217de8ffb90e1594ea15b58 |
| m1b_baseline_identity.txt | adbd19e9ef0dfb97a71d0cbe32ea996aaec19feb0b35fef185658a352c143507 |
| m2a_baseline_identity.txt | 417cf485d21bad2b737dfc4d1f4f4b0402b8dbefad2664c0e7b9cc633fb00c72 |
| m3a_baseline_identity.txt | a39afe4315aade10436aba7b75bdf3a93a2616dafcb68122258c3bf6e0042604 |
| s1_baseline_identity.txt | d9696178f6a25d54462747f16a609a0d411cc6919969ff2dfec5573a244ba5ea |
| s2_baseline_identity.txt | 9406669132ebc0e90baa2100cdebc680678c1959846874f598071afd49af6bfb |
| full_count.log | 749bbd513e002367f6f9ca1cb18bb646e95b800228d48c5ba0e278081e8b9b47 |
| full_regression.log | fbb91f0de50ad97518e5beccb3b69c6800cb2eeb58d0bb662a2a6bff80795515 |
| m3b_count.log | 75e24261df74f5b0ec3b12f921b25a85b656bb37e783cd2cc95ebac9dc6a7a62 |
| m3b_focused.log | d8ee9328637dc26b4091c146854de38cd229dee7c2f3c859bacf4c02696d8c1e |
| memory_bellec_baseline.log | 8e319de9fb058eadc74616c352f1228ffef39adaecb75c5baa4213f879e6575f |
| memory_bellec_candidate.log | 09eb639116a214cd85215fe0320b38c61ee3b836d454dd9ec338a585b3104b0b |
| memory_frenkel_baseline.log | a7a5f39ca61779b9e5e57d77961d68599d4f2ff5519ad9962e98c530bde63650 |
| memory_frenkel_candidate.log | d0f5a52267e03e801b455618bf07198f84ffa38add5ff7e09626a5deefc885ba |
| memory_summary.log | aa22844cee1ef8bc8e872207c147cdc0b7974a2346e1ebb934d8512a62d73e7a |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| static.log | 486d3688a9d5e26c8e9c7ef59f2faef100312ca3b2cfb20265adbea65c4e8981 |
| baseline_m1_train_snn.py | 7eff8de03218d7b8643fe0f61a72f7613a6e846dce6cf2629ad487edb51e4452 |
| baseline_m1b_snn.py | 92674015c9624e24534c36fa09747c33547556d3accc0d3a5783de7fb4f2d08d |
| baseline_m2a_neuron_models.py | 0ac4b1d21b46fdd29bd6d90ba330bc2be86237cb9b94e8e95cf4a13274dc22f7 |
| baseline_m2a_snn.py | 94a87c39cb0baeafdbd6a68832264af646d984e9293d3fb419407b8c34a10785 |
| baseline_m3b_rsnn_integrity.py | 497426ee31644af78c6bdd7b9adf9695134cd2c7ca0aeaaefaa1a8f1fe502669 |
| baseline_m3b_snn.py | bc2e72310e4e2bc2cd54cefaca66af8241ad40c653728f3cb11f408167b5dd02 |
| baseline_m3b_train_snn.py | c13f619c0bded23981db6382770614c78a73d6d0efe32471ca52914f70a62395 |
| baseline_neuron_models.py | 8437403e79933ff63db896a677e2be9bfeb04224dbdfb10b32697beef0785270 |
| baseline_snn.py | e95dd8c701b8c9507dcaad049d7b423cd4539b51c826baa428e84511369ea38e |
| baseline_train_snn.py | e3d9b519bf11a2aa88b4f046a05349a6453fe2311fb373847da235ba8b336244 |
| full_regression.xml | e82dccacecddcc897e869096a2055dea8e6c20b23821769013cac9276b4b2bba |
| m3b_focused.xml | a6c6c93b16a170d30721596635996a14ebeed9b3b26b56b253aa5e0d6022c1a0 |
| memory_bellec_baseline.json | 996b5abd18527ebc0f743b6441c74d26e7012cbdcb3ab95bab0e10ee7819cd21 |
| memory_bellec_candidate.json | 1bfb0228ec50128c5ebce01b1365b20164ff2f3c8b40b8662886bd31ed18d4d3 |
| memory_frenkel_baseline.json | 44c64a26790b576bf5100719d95feffed2de878d0b6a849ce3023190b02181b7 |
| memory_frenkel_candidate.json | 56e2abbddb13961c03715371befee2c6b9ad5f51108b8f896a25ba9fc5b8bc54 |
| memory_summary.json | aa22844cee1ef8bc8e872207c147cdc0b7974a2346e1ebb934d8512a62d73e7a |

Ten reference Git blobs: baseline_m1_train_snn.py c3f126333a94f0992c3bd8934a02c485f3784ae0; baseline_m1b_snn.py 1e299a066cd811f267b681fddfd257783e53ed8a; baseline_m2a_neuron_models.py a390ba10ea0a60e4c9fdcf77c729c76165598033; baseline_m2a_snn.py 380f4d1b212a80457226cbcefe226643bae92ee3; baseline_m3b_rsnn_integrity.py 113c2b1566501abab919f841c3e8a606e26c3ba6; baseline_m3b_snn.py dd11e3473a7c865ad58023500b90de16835f818a; baseline_m3b_train_snn.py b65cda49ef117c167b5a78b27a8fe27cd56c934d; baseline_neuron_models.py eb69f863221ff937ca9bcbb70b5c350ee37df642; baseline_snn.py 8743141870e4cc4dcf7d7314f04dab7455161ab1; baseline_train_snn.py c7ce2319108529041aff9affa52ce57083c924f0. Static 19/19, focused 130/130, cumulative 2957/2957, unique JUnit identities, zero failures/errors/skips, 20 existing warnings. Incidental 17.86 s focused and 192.25 s full, not runtime benchmarks. All four fresh-process arms completed; exact scientific objects per mode including histories/layouts, handoffs, layer recordings, gradients, masters, Adamax, metrics and RNG. No tolerances added.

### Measured memory and bounded coverage

Identical Bellec and Frenkel allocator results (two batches B128/T3700/I24/H12/C6 FP32 Q8). Raw bytes:

| Measurement | M1b | M3b |
|---|---:|---:|
| First-forward peak allocated | 175379968 | 150460928 |
| First-forward peak reserved | 213909504 | 169869312 |
| Whole-train peak allocated | 175379968 | 171467776 |
| Whole-train peak reserved | 251658240 | 245366784 |
| First hidden phase peak allocated | 150460928 | 150460928 |
| First activity entry allocated | 135260672 | 135260672 |
| First internal activity phase allocated peak bounds | [175379968,175379968] | [135260672,150460928] |
| First returned activity phase allocated peak bounds | [135260672,175379968] | [135260672,150460928] |
| Second forward entry allocated | 66084352 | 66084352 |
| Second hidden phase allocated peak bounds | [134957568,175379968] | [134621696,171467776] |
| Second internal activity phase allocated peak bounds | [134621696,175379968] | [134285824,171467776] |
| Second returned activity phase allocated peak bounds | [134621696,175379968] | [134285824,171467776] |
| First internal and returned activity reserved peak (exact) | 213909504 | 169869312 |
| Second hidden/internal/returned activity reserved peak (exact) | 251658240 | 207618048 |
| Logical and distinct returned histories | 68198400 | 68198400 |
| Train exit allocated | 19928576 | 19928576 |

First-forward reduction 24919040 bytes = 23.7646484375 MiB (14.209% rounded), reserved 44040192 bytes = 42 MiB. Whole-train reduction 3912192 bytes = 3.73095703125 MiB (2.231% rounded), reserved 6291456 bytes = 6 MiB. Candidate first internal activity peak is bounded, not exact; at least 23.764648 MiB reduction relative to exact baseline. All phase bounds and actual boundary samples retained in per-arm JSON and summary. Candidate first returned activity accepted cumulative allocated peak 150460928 bytes; second-forward entry cumulative peak 171467776 bytes, unchanged through train exit. Therefore remaining 163.5244140625 MiB peak first reached between these boundaries; operation not isolated. Both arms preserve 7400 direct hidden writes per batch, last-consumer release assertions and zero of four previous forward weakrefs alive at second entry. No claim that prior isolated 7.002 MiB overhead is exact native overhead.

Actual K1048576 coverage at both existing independent checks: per candidate batch per check two hidden tensors 5683200 elements (6 regions each), two readout tensors 2841600 (3 each), threshold 3700, hidden refractory 1536, readout refractory 768 (one whole check each). Across both modes/two batches/two checks: eight activity checks, 32 large bounded named tensors, 144 bounded regions, 24 small whole checks, 168 predicate calls. Region offsets/lengths complete, no overlap/gap/oversize; original baseline zero scoped calls. Preserve original explicit host synchronization and failure aggregation, no backend profiler claim. Scientific and local benefits accepted despite failed practical screen; runtime non-regression, larger-H generalization unresolved. One pair per mode, no repeat.

M4 read-only audit authorized: eligibility, monitoring, optimizer, M1 cleanup, next-batch transfer and input integrity. No production modification or experiment authorized; M3c/M2b/M2c/S4/offloading/recomputation/interleaving deferred.
