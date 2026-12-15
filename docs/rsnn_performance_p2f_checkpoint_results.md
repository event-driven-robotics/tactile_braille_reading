# P2f.2 checkpoint compatibility and continuation evidence

2026-12-15. L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; measured HEAD 39f8e3fdf6f796a56dbaf50f996c7c14db6349f9; harness SHA256 df1fd89b7a68ea248d4b74fa8f8e5e90c1f52f03ae893fd64d8241f9f92e994e. Archive rsnn_p2f_checkpoint.zip SHA256 f800eaede7cacd2ad1138858388b66209de07901565fb10334dc7ad243382e0e, ZIP integrity OK. Members:
- rsnn_p2f_checkpoint_cpu.json 8fbc71974a1bf7505e2c252199c903a8bfcdf15707737940bc7315d4277ace9a
- rsnn_p2f_checkpoint_cuda.json e57bc0b60f07c001feee62e3e51afc56e37f1108223464456e9c77b38c2699a0
Both COMPLETE, 14 cases each, no top-level errors. Python3.11.15, Torch2.13.0+cu130, NumPy2.4.6, WSL, CPU and RTX A500 Laptop GPU, two threads. W1 B4/T64/H12/I24/C6, 8-bit, seed42. FP32/64, exponential BPTT, Bellec, Frenkel. All checkpoints self-generated, no real data or held-out access.

## A09/A13 legacy persistence
All 12 default inference-helper calls fail UnpicklingError. Explicit trusted diagnostic scoped to each self-generated file (not production fallback) then exercises actual downstream helper. All 12 matching reloads reproduce all baseline trace hashes and scores exactly, with same seed and saved noise; all weight-only extractions preserve masters. All 12 selected copy snapshots preserve master values but lose noise (.1 -> None) and mark every weight requires_grad=False, confirming previous A01/D05 findings; inference detachment is acceptable only if separate original trainability metadata survives for resumed learning.

Seven trusted variants per case (84 total):
| Variant | Forward success | Full baseline trace hashes equal |
|---|---:|---:|
| Matching | 12/12 | 12/12 |
| Batch4 ->2 | 12/12 | not comparable, changed batch shape |
| Batch4 ->5 | 0/12 | not comparable |
| Dynamics override | 12/12 | 4/12 (BPTT) |
| Explicit dtype override | 12/12 | 0/12 (hash includes dtype representation; scores equal4/12) |
| 8-bit -> binary | 12/12 | 0/12 |
| Algorithm override | 12/12 | 0/12 |

Larger batch loads successfully but forward throws tensor size mismatch 4 vs5 in every case; saved capacity remains 4. Smaller batch succeeds; no equivalence claim to larger original batch, shapes differ. Conflicting requested threshold .5, gamma2, hard reset, ref1, zero noise, beta .5 retains saved threshold1.25, gamma15, soft reset, ref3, noise .1 and beta exp(-.001/.06) in both layer objects. BPTT traces/scores exactly unchanged; e-prop traces differ because run_snn consumes requested readout beta while hidden dynamics remain saved. Mixed configuration, not coherent override. Explicit dtype casts both weights/layer dtype, all forward success, not a proof of cross-precision equivalence. Quantization and algorithm switches change traces; layer eprop flag remains saved while run_snn chooses requested algorithm branch, inconsistent configuration. No real full CLI execution; actual helper tested.

## Feature/class identity and finite validation
Four map cases (both dtype/device). All 8 same-shape incompatible feature-map applications (legacy shifted and reordered x4), all 4 reversed class-order cases accepted and preserve master arrays; matching canonical accepts 4/4. Wrong shapes rejected ValueError 4/4. All 4 NaN master injections accepted, leaving nonfinite weights. Independent marker of physical taxel1 mapped to canonical feature1 versus shifted feature0 gives differing hidden projections in all 4 cases (max absolute difference .77165356 FP32, .7716535433 FP64). This does not measure real checkpoint accuracy. Shape checks cannot certify semantic identity. A28 mandatory: explicit ordered feature and class maps, preprocessing/version/legacy semantics, reject unknown/mismatch unless explicit validated migration; never silently reinterpret legacy weights. A19 finite master checks required.

## Safe tensor/config feasibility and warm start
All 12 research tensor/config payloads loaded with weights_only=True. After one real update, save masters, Adamax state, CPU/active CUDA RNG and update index; reconstruct model at matching configuration, restore states, next update matches uninterrupted exactly for every recorded field: order, loss, output/traces, gradients, masters, effective weights, optimizer tensor hashes, finiteness and RNG. All 12 warm-start controls reproduce order/forward/gradients/loss/RNG but produce different masters, effective weights and optimizer state with fresh Adamax. All 48 recorded updates across first/uninterrupted/continued/warm arms finite. Legacy files 9021–12935 bytes; experimental continuation payloads 16878–23345 bytes; differing contents, not a meaningful storage comparison. No performance claim. Same device/environment, synthetic repeated batch with explicit permuted order, update boundary only; no full iterator/epoch/multi-worker/multi-GPU exact resume guarantee. Metadata roundtrip not schema validator. No automatic unsafe fallback; weights_only reduces arbitrary object deserialization risk, does not certify arbitrary untrusted artifacts.

## Proposed policy review (not approved beyond D05/D08/D25/D18)
- Distinguish model/inference snapshot, weights-only warm start and optional exact continuation checkpoint; never label warm start as continuation.
- Versioned tensor/primitive config with complete scientific config, ordered feature/class map, preprocessing and precision identity, original trainability, immutable record-only provenance. Inference defaults to saved scientific settings; batch capacity and device are runtime choices, explicitly reconstruct/reset counters. Reject conflicting scientific settings unless explicit supported override/migration with coherent all-layer resolution and recorded changed model semantics. Explicit dtype conversion only; FP32 default applies to fresh runs, not silent conversion of historical FP64.
- Trusted historical objects only through explicit import opt-in under D08, no unsafe automatic fallback; preserve original artifacts, reject incompatible/unknown feature maps unless explicitly verified. Validate finite master tensors, shapes and schema before use. Exact continuation optional scope needs separate approval: save optimizer/epoch/batch/sampler/RNG and selection/early-stop/metric state as applicable, test uninterrupted vs resumed full training; same-device/environment constraints explicit.
- A07 distinct master/codebook/active connectivity, A19 finite checks, A26 prediction/trace consistency to review after P2f.3. All P2f.2 initial measurements complete; no production edit, new D approval or R1.
