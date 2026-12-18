# S3a/S3b readout kernel-shape feasibility — exact-first

Authorized after PR21 integration. Immutable baseline 91858600f7addf0ab1698cc34a5de5ced303b75a, tree 1636682216bc5c0a0385d3c2665a15eb5a7ac4ce. PR21 Health Check 50349685035 succeeded, merge parents 3d744700818b87180de984a0be6a34cc0b9c9c57 and 8693977d68a6b0128d7f30b3c97db0962f340d1b verified. S2 validated candidate 15c460db583c606157465c08782e1e05386be785 remains historical evidence; do not promote or replace R1/P5/N1/RI/CI02/S1/S2. No production, existing test, dependency or workflow changes.

## Separate gates

S3a/S04: reference actual S2 whole-history readout einsum "abc,cd->abd" on [B,T,H] and mathematical readout transpose, verified against original forward diagnostics. P1 "ab,bc->ac" on [B,H], P2 original three-dimensional einsum on [B,1,H] and squeeze. Both actual emitted tensors (captured by temporary test-process wrapper, no clone) and strided slices of the stacked history. Compare raw reconstructed projection first; separately propagate each alternative through unchanged multiply/add/add readout step with its actual timestep layout and full-history softmax. No singleton softmax in this gate.

S3b/S05: use identical accepted S2 readout membrane values (not P1/P2 outcomes). Compare full probability_softmax on [B,T,C] against probability_softmax on [B,1,C] then squeeze, both actual unstacked readout states and slices. Separate synthetic near ties, equal logits, large finite magnitudes, separated logits, negative and signed-zero values. No projection change in this gate.

Bitwise comparison on host integer representation includes signed zeros, exact dtype/device/shape, counts and first divergent index, values and raw bits; record strides, storage offsets, operand vectors and max absolute differences only as diagnostics. Nonfinite values are never accepted. No numerical tolerance. Score diagnostics preserve classification_window and temporal_sum, full and final three steps, winner masks, expected correctness, monitoring NLL, class-error values and representative hidden feedback/readout contraction at first affected supervised timestep (unit readout multiplier; no full gradient acceptance). No optimizer, training loop, sampled tie winner, dataset or HPO. No timing claims. A difference in projection may or may not propagate to probability or scores; downstream exactness cannot waive an earlier failed gate.

## Fixed resource budget

Seven synthetic actual S2 network fixtures for each CPU/CUDA and FP32/64 combination (28 forwards, one at a time): tiny B2/T8/H2/C3 none; native B4/T8/H3/C3 1-bit; full B128/T64/H12/C6 none and 8-bit; partial B17 of capacity128/T64/H12/C6 8-bit; wide B128/T64/H50/C6 none; long B128/T3700/H12/C6 8-bit. I=8, actual binary spikes from accepted recurrent transition, mixed-sign actual same-forward readout matrices, fixed local initialization/input/noise seeds, nonzero bias. Actual hidden and readout helper calls, math-weight identity and stacked reconstruction checked; no new dependencies or precision policy. Four additional projection-only binary cancellation fixtures B4/T8/H50/C6 with mixed weights in [-1,1], small residuals; four softmax-only synthetic logit cases B17/T64/C6. Synthetic "emitted" layout denotes contiguous analogue, not actual neurons. Total 36 cases, 128 projection comparisons (32 cases x 2 arms x 2 layouts), 64 softmax comparisons (32 x 2 layouts). Finite, nontrivial binary actual-spike fixtures required. No H450, chunk search, repeated timings or full regression rerun for this isolated research-only package.

## Execution and decision

Runner uses qualified external environment, checks integrated tree, clean worktree, exact three-file additions and original forward blobs, pip check, compilation and GPU availability. Stores per-case and per-gate JSONL, exact/failed arms, first divergence and downstream records, runtime precision settings and environment, checksummed archive even on failure. Exit 0 all cases exact; 2 complete matrix with at least one divergent comparison (review, not accepted); other nonzero setup/runtime/incomplete. Both gates run independently despite numerical divergence; runtime errors stop the runner. Counts and unique keys checked. No automatically selected arm: report exact arms by layout and failed arms; both actual and stress evidence matter, no universal equivalence claim. If a candidate differs, retain existing batched reference and discuss before trying chunked or alternate kernels. S3c and all later work remain unauthorized. No numerical execution performed when preparing this package.


## Reviewed feasibility disposition — 2026-12-18

User accepted S3b singleton-time softmax within the tested scope and rejected both S3a P1/P2 timestep projection alternatives under the unchanged exactness contract. No production dispatch or numerical policy change. Validated probe 328cdfbecddc59ef34e93f5936ee32721c5c4e8a, tree 4d902da69d88601ea24d04c661c6d89897d49d11; immutable integrated S2 baseline and tree above. Post-merge Health Check 50350340642 succeeded. This documentation-only commit does not alter the probe or runner. Preserve all earlier references and the research branch; no S3c authorization.

Evidence: results/rsnn_streaming_s3ab/feasibility_20261218T173846Z_A3ZYDz.zip, retained locally and uploaded for review. Computed archive SHA256 450f0a1d15b4f5bbdac5d850992826a1e65243550122b4bf37e20a53d7e9e582; ZIP CRC and all 14 SHA256SUMS entries reverified; external sidecar not supplied. Exit 2 signifies completed divergent matrix, not a setup failure. 36 unique cases (28 actual S2 synthetic forwards, eight stress cases), 128 unique projection and 64 unique softmax comparisons. Static compile/scope passed. No nonfinite values in compared results.

| Evidence file | SHA256 |
|---|---|
| baseline_identity.txt | 599357ef714dce76016beb0407a3bf2ff4a049a593246b9a070860105fff3b41 |
| candidate_identity.txt | 2d974704bf78507d804295c98c809ca6dcb5e28dcf4424d54f6b54060349434c |
| delta.txt | 9dd7e1f61f65cf7da213be6014db6f9a0112fd657ab63b6452ae16cf1212e8f7 |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 53c234e5e8472b6ac51c1ae1cab3fe06fad053beb8ebfd8977b010655bfdd3c3 |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| probe.log | 4511bbff5fbab1e89392ff60d8290dce96e529deb68f884960d9395ef646f559 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| static.log | be7b42bd32ba1d8e238ce43b4c7994f70fcb7cbfd5cac946bea92210b0b654d3 |
| kernel_environment.json | 8350262eade8ccdd1653622bfacaae39b3f1f425c567ddcdfe7c175ac11a69a3 |
| summary.json | f33a71a39eefd91f5d2469ba13bd91253d415dc3e2eab4ae3222d0364990b9f2 |
| cases.jsonl | fb312eb63ce40b2a664fc0a2befbe9838bff4785b46b4be854e4ffa3ec80d07c |
| projection.jsonl | 0eab214d4267edd0aee08f28c63f5ef2269b0a6d2eb5ba27551aac047d5a6a32 |
| softmax.jsonl | 9c0551032eb6141dfa6d67183e09d9169e7300d8152b37f177a2a7daf6eb9d87 |

Qualified external environment $HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv; Python 3.11.15, torch 2.13.0+cu130, CUDA 13.0, RTX 3070 CC 8.6; pip check passed. Highest FP32 matmul precision, TF32 disabled, default FP32, eight CPU threads, deterministic algorithms disabled. No environment changes. No full regression rerun because all 350 original files were unchanged.

### S3a negative and positive results

Each of the four arm/layout combinations (P1/P2 x actual emitted/history slice) passed 25/32 and failed the same seven cases. Overall 100/128 exact, 28/128 divergent. The complete configuration matrix below applies to all four arms; E = exact, D = divergent.

| Fixture | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---|---|---|---|
| tiny | E | E | E | E |
| native_binary | E | E | E | E |
| full_float | E | D | E | E |
| full_q8 | E | D | E | E |
| partial_q8 | E | E | E | E |
| wide_float | E | D | D | E |
| long_q8 | E | D | E | E |
| synthetic_cancellation | E | D | D | E |

All four arms have matching first divergence, bit counts and values per failed case. Zero-based [batch,time,class]; maximum absolute discrepancy is a diagnostic only, never a tolerance.

| Configuration | First index | Reference -> candidate value | Reference -> candidate bits (hex) | Differing / total | Max abs |
|---|---|---|---|---|---|
| CPU FP64 full_float | [47,63,5] | -2.442637787018529 -> -2.4426377870185285 | c0038a85ae19bf46 -> c0038a85ae19bf45 | 1/49152 | 4.440892098500626e-16 |
| CPU FP64 full_q8 | [30,46,0] | -0.06299212598425208 -> -0.06299212598425197 | bfb0204081020410 -> bfb0204081020408 | 31/49152 | 4.440892098500626e-16 |
| CPU FP64 wide_float | [0,0,1] | -2.03764298604435 -> -2.0376429860443506 | c0004d17c40fdfc8 -> c0004d17c40fdfc9 | 5027/49152 | 3.552713678800501e-15 |
| CPU FP64 long_q8 | [47,3618,1] | 0.6692913385826771 -> 0.6692913385826772 | 3fe56ad5ab56ad5a -> 3fe56ad5ab56ad5b | 2004/2841600 | 4.440892098500626e-16 |
| CPU FP64 synthetic_cancellation | [3,6,1] | 1.0 -> 0.9999999999999999 | 3ff0000000000000 -> 3fefffffffffffff | 4/192 | 2.220446049250313e-16 |
| CUDA FP32 wide_float | [0,0,1] | -2.673062324523926 -> -2.6730620861053467 | c02b1374 -> c02b1373 | 8704/49152 | 1.430511474609375e-6 |
| CUDA FP32 synthetic_cancellation | [0,0,3] | 0.9999999403953552 -> 1.0 | 3f7fffff -> 3f800000 | 52/192 | 2.384185791015625e-7 |

Propagation counts among all 128 comparisons: 28 projection, 24 readout membrane, 20 probability divergences. Full / last-three supervision: scores 16/20, class errors 20/20, hidden learning signals 20/16, winner masks 4/4, expected correctness 4/4, monitoring loss 0/0. Representative readout contribution differs in 16/20 measured full-window and 12/20 measured delayed-window comparisons (unit multiplier, only measured where class error differs; not full gradients). CUDA FP32 H50 max abs: projection 1.430511474609375e-6, membrane 7.62939453125e-6, probability 1.430511474609375e-6, full scores 1.52587890625e-5, delayed readout contribution 6.103515625e-5. CPU FP64 full_float differences vanish at probabilities; CPU FP64 cancellation differences vanish at membrane. These do not excuse the projection gate.

CUDA FP32 synthetic cancellation, sample 0 class 0, full score 1.3333332538604736 -> 1.3333333730697632; last-three score 0.4999999701976776 -> 0.5. Class zero changes from nonwinner to part of six-way tie, expected correctness 0 -> 1/6 in both windows. Constructed counterexample, not measured dataset accuracy or training trajectory. Differences are consistent with shape-dependent kernel arithmetic; specific underlying kernel not identified. No precision switch or post-hoc tolerances. P1/P2 rejected; retain P0.

### S3b positive result

64/64 exact singleton-time softmax comparisons: 32/32 emitted and 32/32 sliced; 16/16 per device/dtype combination. Seven actual fixtures plus synthetic logits per combination, both layouts. All recorded downstream comparisons exact. Accept candidate primitive probability_softmax(readout_membrane_t.unsqueeze(1)).squeeze(1) only within tested shape/layout/environment scope. Not universal cross-device/version proof; no production adoption or performance claim. Preserve original full-history score reduction.

### Next bounded gate

S3a.2 authorized as research-only chunked projection feasibility: K=8,32,64 on the seven previously divergent configurations, including genuine final partial chunks. Full-sequence or larger K controls cannot count as evidence for bounded chunking. Expand only if a genuine promising exact arm emerges; record scope and stop at feasibility review. No S3c or interleaving, no history removal, training experiments, or dependency changes.
