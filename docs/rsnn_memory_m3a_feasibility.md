# M3a — bounded integrity-validation feasibility (research only)

## Reference and scope

Approved after PR25 integration. Integrated M1b fdc220c75520903a9e489fbe4778bb3a6b0b1efd, tree e7699924b1e61f5e21f768dc8f139de1318ea0b7; merge parents 89a6016a1388763a5d0e529775fc9e83cbf36ce6 and 8a6203bfc08fb12a8f8afa0915ea346249129170, PR Health Check 50389368096 successful. Preserve M1b branch, all historical references and qualified environment. Immutable integrity blob 113c2b1566501abab919f841c3e8a606e26c3ba6. M1b measured 167.255 MiB whole-train allocated peak, first hidden peak 143.491 MiB, first activity entry 128.995 MiB and exact phase peak 167.255 MiB, additional 38.261 MiB; internal kernel allocation not isolated. Both network and native training activity checks required. No production changes, training, additional projection search, M3b or other optimizations.

## Exactness design

Use the exported integrated M1b integrity source, verify Git blob and replace exactly the single expression torch.isfinite(t).all() with a private bounded scalar predicate in a separate namespace; reverse replacement must reproduce source exactly. Original function and all production imports untouched. Original grouping, detaching, no_grad, named-tensor validation, per-device reduction, successful host bool conversion, failure-only CPU transfer, exception and reporting order retained verbatim. CPU and CUDA contiguous dense exact torch.Tensor FP32/64 with more than K elements are eligible in this research probe; possible production scope remains CUDA only and requires separate approval. K=262144 and 1048576. Use view(-1), slices, per-chunk isfinite().all() and device bool logical_and_; no full flatten copy, no short circuit or host scalar conversion inside loop. Empty/scalar/small, noncontiguous, zero-stride, channels-last, narrow/complex/integer/bool, tensor subclass and sparse fall back to original predicate. Offset contiguous slices retain original storage and cover only logical view. No new dtype certification or universal unsupported-layout claim. Allocation/OOM timing can differ. No actual synchronization profiler claim: static source preserves explicit boundaries; backend internals not measured.

250 comparisons, 125 per K. Each CPU/CUDA x FP32/64: six clean sizes 0,1,K-1,K,K+1,2K+17; 15 single faults at first, before/after boundary, first partial-tail element and last element with NaN/+inf/-inf; multiple failures across chunks/tensors with repeated name and clean control; storage-offset view with nonfinite values outside view and grad-enabled caller; contiguous rank2 tail. 96 cases per K. Eleven excluded-route fixtures per device: transpose, stride2, expanded, channels-last, FP16, BF16, complex64, bool, int64, scalar and plain subclass (22). One CPU sparse fallback comparing exact original success/error (no new sparse capability asserted). Five mixed-device cases including interleaved clean, both first-group failure orders, second-group failure and missing-tensor precedence; empty collection (6). Compare exact outcome, exception type and complete message; independent expected results for all except sparse reference-only; record actual candidate route, chunk offset/length, complete coverage and device-group visitation where relevant. Check input metadata/version unchanged. Fail-fast archive retains first discrepancy and partial evidence. No numerical tolerance. No training or full regression rerun: every existing file byte-identical; 2827 accepted test floor remains for any future production adoption.

## Isolated allocation screen

Only after all 250 unique comparisons pass. Six fresh serial processes: whole, K262144 and K1048576 for each FP32/64, CUDA H12/B128/T3700/C6. One synthetic clean group mirroring first network activity check: readout and readout history [B,T,C], two hidden histories [B,T,H], threshold [T], integer refractory [B,H]. No model, optimizer, RNG or training. Allocate before resetting peak counters once; synchronize at matching entry/exit only, record live allocated/reserved, uninterrupted isolated peak allocated/reserved, peak increment above entry, logical/distinct input storage, maximum logical boolean output and predicate count. Candidate regions recorded without retaining tensors; whole reference regions are theoretical based on source. Logical largest output 5683200 bytes (5.419922 MiB) vs 262144/1048576 bytes for bounded. Whole-group calls 6, K262144 68 and K1048576 20 (two hidden, two readout, two small). Backend temporaries and allocator rounding unknown. FP64 doubles floating input storage but not boolean mask. Report both sizes and dtypes even if one yields no allocation benefit; no automatic size selection or whole-training 5% claim from isolated probe. One sample per arm, no runtime benchmark, no H450, no repeated runs. Scientific exactness before memory. Recommend later selection based on observed extra allocated peak and predicate count; full native integration, failure injection, regression and resource validation need separate approval.

## Execution

Qualified external Python 3.11.15 / torch 2.13.0+cu130 / CUDA13, no dependency change. Runner pins source and tree, requires clean worktree and exact three-file addition scope, static compile, checksums all evidence and archives on exit. Exit 0 means complete feasibility assessment, not production acceptance; any other exit inspect evidence. No numerical execution performed at preparation. Stop at M3a feasibility acceptance gate.


## Reviewed M3a acceptance — 2026-12-18

User accepted both bounded chunk sizes within the tested scientific and environmental scope, selected K1048576 for a subsequently authorized M3b native integration and retained K262144 as a validated research alternative. Validated candidate 2d774d156fb6193e3226f6052d746d12acbbab6c, tree d229668ca8ce26a5e62b8af1ae5f846a5756d01d; integrated M1b base and immutable integrity blob above. PR25 post-merge Health Check 50389855188 passed. This acceptance changes documentation only; preserve feasibility branch, all historical references and the accepted 2827-test regression floor. No production modification, repeat experiment, runtime claim or whole-training improvement claim. Research integration requires exact scope, verified base/head, successful PR-specific CI and mergeability before merge commit.

Evidence archive results/rsnn_memory_m3a/feasibility_20261218T211842Z_3M46Oh.zip, retained locally and uploaded. SHA256 a69af0963cf49117ac225d51f9f8c20f56edd69089cbf7ba225563157f776e53; ZIP CRC passed, 27/27 internal checksums independently verified; external sidecar not supplied. Exit 0. Reference source Git blob independently recomputed 113c2b1566501abab919f841c3e8a606e26c3ba6. Qualified external environment $HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv; Python 3.11.15, torch 2.13.0+cu130, CUDA13, RTX3070 CC8.6; pip check passed. All static checks passed.

| Evidence file | SHA256 |
|---|---|
| baseline_identity.txt | a39afe4315aade10436aba7b75bdf3a93a2616dafcb68122258c3bf6e0042604 |
| candidate_identity.txt | f636547713325a3bb50dc7125b1db205cfeee4df14c5a1a51a787d517f496524 |
| delta.txt | b41399e821e6486555975afcabbdca1294f9a32b1eb48f0a9e0b50b00c01a915 |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa |
| exactness.log | 9a6bd69bcd081741469d75c3cb50773faa341e01db7b2dcdade7958366a37109 |
| exactness_count.log | 2e318b3cf632295d0bc0bb4f8a47468e4af1291666b653267b0e926d4cc35da1 |
| memory_float32_1048576.log | 50d852b70308506e5e4d98b275370962551da988df2a59bdbb435d9e3e6367f6 |
| memory_float32_262144.log | 179d17b01ec3225d30b6ee0579d6b3e1e2449c7ad1270c9d0eebaa3cd2bfca55 |
| memory_float32_whole.log | 1a9c3ee625941fbe736ba4c44ddee120c286e1e041c03198f21e66a6fb82abbb |
| memory_float64_1048576.log | 01d54e5a869f6a8c70bd553cf51dc4d700417fa737355d2f768cf43882076b11 |
| memory_float64_262144.log | 6fdea294032f2ab20b6d49c6b16674fd8f1f049c24278533e5982d850e73bdb3 |
| memory_float64_whole.log | fbbb1ed28937fddb65b3a5a117368b0306f283da362e526f7dfa935f203da8ea |
| memory_summary.log | b69a9400646087cebf6a117fbe24399f24fb3a6a4689fe5bef12035cfc9c26da |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| static.log | d3c55b812525dd12c62c949f5a9c8a0f95c59bd45c6c25b27e650b3514739c57 |
| baseline_rsnn_integrity.py | 497426ee31644af78c6bdd7b9adf9695134cd2c7ca0aeaaefaa1a8f1fe502669 |
| exactness_summary.json | 21bebe6d60e9901d242fabeaec35d631d36000d1291dc53fa69ec213aea758cb |
| memory_float32_1048576.json | a1e58480e9e02a9332ccd19cbf73468122e5cbc92754d682191b9b3693dba2c7 |
| memory_float32_262144.json | 6131a5c3e8154a16d182b9fbcf5f9f0c2f40a82638a07b235812d28bc2be85e9 |
| memory_float32_whole.json | f9f2b30ee2623c920fc61b4144fd5d4327c27fbd1faf18f4d74759929eb7ff86 |
| memory_float64_1048576.json | e8c8b2fb4b23794f17b30d1b911566555615af5ad628e22faecb096911f0cabc |
| memory_float64_262144.json | 0a99acd65cd8ca3b4164a7de7a852d6a1823a6905c70d29b3ba1b25842649e03 |
| memory_float64_whole.json | f52c9e28e84010ef8d9854e082006fdc27e7167862029a32e800242cd59d271c |
| memory_summary.json | b69a9400646087cebf6a117fbe24399f24fb3a6a4689fe5bef12035cfc9c26da |
| exactness.jsonl | 70aa546f4933c0a05ef0edc3c23f81d4a477cdbb34d0e3eaec716421e7402b14 |

### Exactness and coverage

All 250 unique comparisons exact, 125/125 per K. The full per-case record with expected and observed exceptions, tensor metadata, dispatch and regions is retained in exactness.jsonl (hash above). Per K: 24 clean sizes, 60 boundary nonfinite cases, 4 multiple/repeated names, 4 offset/grad, 4 rank2, 22 excluded routes, 1 sparse, 5 mixed-device, 1 empty collection. 84 comparisons exercise bounded execution, 41 do not. 98 bounded named-tensor checks (49 CPU,49 CUDA) and 260 bounded regions per K. Independently reconstructed all recorded region offsets/lengths and matched each expected complete nonoverlapping coverage including partial tails; no region exceeds K. Outcomes per K: 36 accepted,87 FloatingPointError,1 TypeError,1 NotImplementedError (original unsupported sparse predicate, exact reference exception/message, not newly certified). All supported boundary positions detect NaN,+inf,-inf. Offset view excludes surrounding nonfinite storage; input metadata/version unchanged. Excluded transpose, stride2, expanded zero-stride, channels-last, narrow float, complex, bool/int64, scalar, subclass, sparse, small/empty retain original predicate. Mixed groups preserve first device occurrence and name order: CPU first reports c,c2; CUDA first g,g2; second group c; missing tensor precedes numerical checks; clean mixed accepted. No later device group executed after first failing group. Explicit synchronization structure unchanged at source level, no backend profiler claim.

### Six isolated CUDA arms

All six completed, one fresh process per arm, B128/T3700/H12/C6 plus threshold and int refractory, no training or optimizer. Raw allocator bytes; entry and exit allocated equal within each arm.

| Dtype | Arm | Entry/exit allocated | Peak allocated | Extra allocated | Entry reserved | Peak/exit reserved | Extra reserved | Predicate calls | Max logical bool bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | whole | 68891136 | 109010432 | 40119296 | 73400320 | 130023424 | 56623104 | 6 | 5683200 |
| FP32 | 262144 | 68891136 | 70728704 | 1837568 | 73400320 | 73400320 | 0 | 68 | 262144 |
| FP32 | 1048576 | 68891136 | 76233728 | 7342592 | 73400320 | 98566144 | 25165824 | 20 | 1048576 |
| FP64 | whole | 138447872 | 201635840 | 63187968 | 140509184 | 230686720 | 90177536 | 6 | 5683200 |
| FP64 | 262144 | 138447872 | 141334016 | 2886144 | 140509184 | 161480704 | 20971520 | 68 | 262144 |
| FP64 | 1048576 | 138447872 | 149984768 | 11536896 | 140509184 | 165675008 | 25165824 | 20 | 1048576 |

FP32 whole incremental peak 40119296 bytes (38.2607421875 MiB) exactly reproduces M1b native first activity-check overhead. Internal kernel allocation sequence not isolated. FP32 additional peak decreases 38281728 bytes (K262144) and 32776704 bytes (K1048576); FP64 decreases 60301824 and 51651072 bytes respectively. Logical and distinct input storage identical within dtype; maximum logical boolean output distinct from measured backend temporaries. All arms return to entry allocated level. K1048576 uses 20 predicate calls versus 68 (70.588% fewer) and 6 whole; selected for proposed native integration, not because runtime measured. FP32 incremental peak 7.002441 MiB versus 38.260742; smaller candidate 1.752441 MiB. On M1b measured entry 128.994629 MiB, estimated bounded activity peaks 135.997070 and 130.747070 MiB, both below measured hidden phase 143.490723 MiB. This extrapolation is not native evidence: other phases may dominate; theoretical headroom 23.764648 MiB (~14.21%) only under unchanged surrounding allocations. No runtime, general workload, universal backend or whole-training claim. One sample/arm, no repeat.

M3b requires separate user approval: CUDA-only supported contiguous FP32/64 >1048576 elements at both existing native activity checks, all other checks unchanged. Design review only. M2b/M2c, S4, replay, offloading and interleaving remain deferred.
