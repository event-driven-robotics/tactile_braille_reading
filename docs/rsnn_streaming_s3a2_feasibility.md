# S3a.2 — bounded chunked readout projection feasibility

Approved after S3b accepted and S3a P1/P2 rejected. Integrated S2 baseline 91858600f7addf0ab1698cc34a5de5ced303b75a, tree 1636682216bc5c0a0385d3c2665a15eb5a7ac4ce; prior acceptance c904f2fe079b1ff1e98a7d9bb4f880970a3b9b26, tree 35064c22207d063f54bab6d158f3f98c1677ab2a. Preserve prior branch, original S3ab probe/runner, all historical source pins and qualified environment. No production, existing test, dependency or workflow changes.

## Initial fixed budget and exact gate

Reuse the seven previously divergent configurations and immutable S3ab fixture helpers, fixed seeds and actual S2 mathematical weight handoff. Reproduce the prior P1 emitted-layout projection failure signature (first index, original/candidate bits and count) once per case. Compare K=8,32,64 using the original 3D contraction on freshly stacked emitted spikes and sliced full spike history, with final chunk min(start+K,T), no padding or overlap. Observe actual chunk output layout and advance readout in chronological order across boundaries with the accepted multiply/add/add step. Reconstruct full projection and membrane, apply original whole-sequence softmax (do not mix S3b), use original score reductions and representative downstream diagnostic contractions. Compare bytes including signed zeros and reject nonfinite results, preserve dtype/device/shape; record first values/bits, operands, layout/offset metadata, bad chunk bounds and tail result. No tolerance, no full gradient/training claim.

42 initial comparisons (7 cases x 3 sizes x 2 layouts), plus seven P1 reproduction controls. Of these 42: 22 genuine multi-chunk comparisons, 20 full-sequence controls. T=8 cancellation fixtures have no true chunking for any K. T=64 gives eight or two chunks at K=8/32, full at K=64. T=3700 has 463/116/58 chunks, final lengths 4/20/52; six genuine partial-tail comparisons. Full-sequence controls cannot justify chunking. K=64 splits only long CPU FP64 case and cannot qualify for expansion. Environment settings must match observed S3ab settings (qualified RTX 3070, torch 2.13.0+cu130, CUDA13, highest precision, TF32 false, default FP32, 8 threads, deterministic false); do not change these settings to make results pass.

## Conditional expansion only

A promising K=8 or 32 requires exact full projection, membrane, probability, tail and all recorded downstream comparisons for all seven cases and both layouts, including all ten genuine comparisons and both long partial tails, and all seven P1 failure signatures reproduced. If both qualify, choose smaller K for boundedness, not a performance assertion. If neither qualifies, stop without expansion. If one qualifies, at most 25 previously exact cases from prior 32-case projection matrix and four extended cancellation cases (all CPU/CUDA FP32/64, length 2K+1, cycling original binary pattern, genuine one-step tail) at selected K only, two layouts = 58 additional comparisons. Maximum 100 chunked comparisons plus seven P1 controls, no further search. Trivial controls remain separately identified in expansion. This is a bounded research probe, not proof of universal shape equivalence.

## Execution

Run on clean detached worktree with existing qualified Python. Runner pins baseline and prior acceptance trees, checks exact additions and original forward/prior probe blob identities, environment/pip check and static compile, records per-case/reproduction/chunk evidence, summaries, checksummed ZIP even on failure. Counts, unique keys, genuine/partial coverage and exit consistency checked. Exit 0: exact candidate for review after expansion; 2: complete but no exact candidate; 3: complete initial matrix but prior failure reproduction differs, review provenance; other nonzero or missing summary: incomplete/runtime/setup. Both successful and negative results require review. No automatic production adoption, no S3c, interleaving, history removal, training, additional timing campaign or full regression rerun (existing source unchanged). No numerical execution performed when preparing this package.


## Reviewed disposition — 2026-12-18

User rejected K=8,32,64 under the existing exactness contract and closed the readout projection kernel-shape investigation. Retain the original batched einsum and accepted scoped S3b singleton-time softmax result (not yet adopted in production). No further kernel search, tolerance change, interleaving or production implementation authorized. Validated candidate 9c26ae4165cb327f9b22ffe87c89f36d7e3a2d8a, tree 0bb6b598e539e897b2903d1f43d96e94a99e94d3. This acceptance commit changes documentation only; original probes and runners remain unchanged.

Evidence: results/rsnn_streaming_s3a2/feasibility_20261218T185120Z_koIIVC.zip, retained locally and uploaded. Independently computed SHA256 8f8363e190974626795c05bc7b6202b4a426b9b4f8584dab443de812c493091e; ZIP CRC passed, all 15 internal checksums matched; external sidecar not supplied. All three source identities match. Static compile and scope passed; exit 2, complete negative assessment. Qualified external environment unchanged: Python 3.11.15, torch 2.13.0+cu130, CUDA 13.0, RTX 3070, highest FP32 precision, TF32 false, default FP32, eight threads, deterministic algorithms false, pip check clean.

| Evidence file | SHA256 |
|---|---|
| baseline_identity.txt | 599357ef714dce76016beb0407a3bf2ff4a049a593246b9a070860105fff3b41 |
| candidate_identity.txt | c3cce180f157703eaa3c449253f667c0e74c25399a1a64b5adb5d7a98dfff92b |
| delta.txt | 9b6f9e37737cf57a67c26ae17e80d4ceb71a8ad4a75190fb8bbeb1eb9161ff47 |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 53c234e5e8472b6ac51c1ae1cab3fe06fad053beb8ebfd8977b010655bfdd3c3 |
| prior_acceptance_identity.txt | 4946afc6c74ff7053e1d72348c112feb74ea1d6be4e1d23cadbd3f539d90da15 |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| probe.log | 35c12fd1ab139f407eb51fdf1263979fd54be322b5377518fc0f8db345cffbe4 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| static.log | f972578ead5d63b2f6bfe67972755d7a6724e648ac978e6f91076a5f866c06cb |
| kernel_environment.json | 8350262eade8ccdd1653622bfacaae39b3f1f425c567ddcdfe7c175ac11a69a3 |
| summary.json | 17414777090339658e5883205ab48eea7543c99f624f3a16dfb54d5f0bb87a3a |
| cases.jsonl | 5161b554d17090be2b95fd4d2084b881df278cd6a3cb0edcaa20709bfe9601a6 |
| chunked.jsonl | 93037ecb82ec5c8859725f326d473f1c42064d71dc36c68abc288b959857310a |
| reproduction.jsonl | 08bdede3ce8720d96e02842c90bfd8dbe70dc6c7985227892f9f0e660b21022b |

Seven of seven P1 failure signatures reproduced exactly (first index, original and candidate bit patterns and discrepancy counts; see prior S3ab acceptance table and reproduction.jsonl). Forty-two unique comparisons completed; 30 exact, 12 divergent. Genuine multi-chunk 10/22 exact; full-sequence controls 20/20 exact. Both input layouts agree in acceptance and projection discrepancy counts. No qualifying size; zero expansion comparisons.

| Fixture | K=8 | K=32 | K=64 |
|---|---|---|---|
| CPU FP64 full_float | exact | exact | control |
| CPU FP64 full_q8 | divergent | divergent | control |
| CPU FP64 wide_float | exact | exact | control |
| CPU FP64 long_q8 | divergent | divergent | divergent |
| CPU FP64 synthetic_cancellation | control | control | control |
| CUDA FP32 wide_float | divergent | exact | control |
| CUDA FP32 synthetic_cancellation | control | control | control |

All controls exact, not evidence of genuine chunking. K8: 8/14 exact, 4/10 genuine; K32: 10/14 exact, 6/10 genuine; K64: 12/14 exact, 0/2 genuine.

| Fixture | K | First index | Reference -> candidate | Hex reference -> candidate | Differences | Max abs |
|---|---:|---|---|---|---:|---:|
| CPU FP64 full_q8 | 8 | [15,15,0] | -0.03149606299212604 -> -0.03149606299212615 | bfa0204081020410 -> bfa0204081020420 | 31 | 4.440892098500626e-16 |
| CPU FP64 full_q8 | 32 | [15,30,0] | 0.6377952755905512 -> 0.637795275590551 | 3fe468d1a3468d1a -> 3fe468d1a3468d19 | 10 | 2.220446049250313e-16 |
| CPU FP64 long_q8 | 8 | [15,23,3] | -2.1653543307086616 -> -2.165354330708661 | c00152a54a952a55 -> c00152a54a952a54 | 2077 | 4.440892098500626e-16 |
| CPU FP64 long_q8 | 32 | [15,126,0] | 0.08661417322834652 -> 0.08661417322834651 | 3fb62c58b162c590 -> 3fb62c58b162c58f | 574 | 4.440892098500626e-16 |
| CPU FP64 long_q8 | 64 | [14,174,1] | 0.6692913385826772 -> 0.6692913385826771 | 3fe56ad5ab56ad5b -> 3fe56ad5ab56ad5a | 515 | 4.440892098500626e-16 |
| CUDA FP32 wide_float | 8 | [0,0,1] | -2.673062324523926 -> -2.6730620861053467 | c02b1374 -> c02b1373 | 8704 | 1.430511474609375e-6 |

Zero-based [batch,time,class]. Each row applies to both layouts. Long T3700: K8 396/463 divergent chunks, tail length4 zero projection discrepancies; K32 100/116 divergent chunks, tail20 zero discrepancies; K64 54/58 divergent chunks, tail52 two discrepancies. All six full comparisons containing genuine partial tails fail; isolated tail projection exact in four of six. Final-tail handling alone cannot repair preceding discrepancies. For full_q8 K8/K32 and CUDA wide_float K8, divergent chunks 6/8,2/2,8/8 respectively.

All 12 failed comparisons propagate to membrane and probability differences. Full/last-three windows: class errors 12/4, scores 6/4, hidden learning signals 4/2, winner masks 0/0, expected correctness 0/0, monitoring loss 0/0. Representative readout contribution differs in 2/12 full-window and 2/4 delayed-window measured cases; measured only when class errors differ, unit multiplier, not complete gradients. No nonfinite projection, membrane or probability. No dataset accuracy or full trajectory claim; prior S3ab cancellation tie counterexample remains valid, because T8 controls did not genuinely chunk. Magnitudes are descriptive, not tolerances.

Closure: tested timestep and chunked alternatives rejected; no universal impossibility claim. Both research branches and all historical references retained. Integrate research infrastructure and scientific decisions only, subject to scope verification and PR-specific CI; no production adoption, no new experiments, no S3c authorization. Reassess memory-first staged architecture with original projection fixed, independently of numerical kernel-shape substitution.
