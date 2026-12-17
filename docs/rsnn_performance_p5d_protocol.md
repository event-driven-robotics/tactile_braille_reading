# P5d — Eliminate unrequested synaptic histories without weakening integrity

**Authorized 2026-12-16. Candidate implementation only; acceptance requires local evidence review.** Frozen R1 e49821cb75b5a862a5d229a7efc80fb40e5a36eb; immediate accepted P5c predecessor 42b4b41e5a2559f50adaa784894d04366c526050; P5d production pin 9e2961f1f86d21d337484a7c7b495a4bd90a561a. [P5 plan](rsnn_performance_p5_plan.md), [P5c final evidence](rsnn_performance_p5c_protocol.md), [P5.0 memory evidence](rsnn_performance_p5_memory_protocol.md).

## Scope and hypothesis

Both feedforward_layer.compute_activity and recurrent_layer.compute_activity used to append every syn_drive and stack a dense synaptic history even for return_syn=False. This array is not returned on the ordinary path but is checked for nonfinite values at the end of the simulation. The candidate changes only these two methods in utils/neuron_models.py:

- With return_syn=True, retain the original list, stack, finite check and full three-tensor return contract.
- With return_syn=False and unfiltered feedforward, the synaptic drive is precisely a view of the existing input at each timestep. Check only the used input prefix at the original final boundary; do not copy/stack it or introduce per-timestep finite reductions.
- With return_syn=False and recurrent or filtered feedforward, record one device-resident Boolean finite flag per timestep instead of each dense synaptic tensor. Reduce and check flags at the original end-of-forward boundary, after the unchanged raw-drive/threshold/reset integrity check. Preserve its error precedence and the existing synaptic error message. No host synchronization per timestep.
- No change to membrane/synapse recurrence, reset, refractory, clamp, threshold RNG, quantization, trainability, learning rule, optimizer, loss, telemetry, public signatures, trace schema or BPTT graph. No detach or in-place change to actual dynamics. The e-prop nonspiking readout is unchanged. Empty timestep direct calls still fail on the original membrane stack. Unused trailing input is not newly validated by the direct layer helper.

The hypothesis is a reduction in peak allocated memory, especially for long sequences. A B128/T3700/H12 FP32 dense hidden synaptic stack alone is 21.68 MiB, and BPTT spiking C6 readout stack is 10.84 MiB. H450 hidden stack would be 812.99 MiB. These are individual logical tensor sizes, not predicted peak savings: different lifetimes, retained autograd dependencies, existing inputs, finite-check temporaries and allocator padding matter. Per-step finite flags require device allocations and additional reductions; they may offset some memory saving and cause a runtime regression. The candidate must be screened, not assumed beneficial. This is not streaming e-prop or elimination of membrane/spike histories.

## Scientific and fault-injection gate

116 expected new tests with CPU and CUDA available:
- 48 direct layer comparisons, both layer types, filtered/unfiltered, FP32/64, exponential and linear BPTT plus e-prop; odd length, partial batch, clamp/reset/refractory/autapses as applicable. Independent synaptic recurrence oracle, count actual full-size history stacks (three when requested, two otherwise), exact forward/refractory and BPTT input/recurrent gradients across recording flags. Nonfinite unused trailing input must not affect used prefix.
- 48 nonfinite cases: NaN, +Inf, -Inf, both layer types, filtered/unfiltered, requested/unrequested. Check normal raw integrity failure first, then deliberately force only the three raw/threshold/reset scalar flags to pass in the test. The actual corrupt synaptic drive is untouched; the separate synaptic integrity check must still fail with the original error. This test-only injection demonstrates the independent check is retained rather than masked by the raw check.
- 8 empty timestep rejection cases.
- 12 native-training injections after the projection finite check (recurrent layer for exponential BPTT and Frenkel, spiking readout for BPTT, both recording settings, CPU/CUDA). Assert abort before Adamax.step. No real data involved.

The production and test code have been statically inspected; local execution is pending. No new numerical tolerance.

Next, independently export immutable R1, P5c and P5d, verify tracked blob identities, source and all three cumulative changed production module hashes/import roots, keep accepted measurement helpers immutable. W1 all 14 prior configurations with return_extended_recs=False, plus 6 representative requested-history cases (four FP32 anchors, two filtered BPTT stress cases), CPU and CUDA. Forty three-revision configurations, 80 exact pair comparisons, 360 tiny native updates total across revisions. Exact captured activities, scores, loss, gradients, optimizer/master state, RNG and metrics against R1 and immediate predecessor. Existing P3 oracles and full suite remain unchanged. No timing if any science fails.

## Initial memory screen

W2 CUDA exponential BPTT and Frenkel, original audited B128/T3700/H12/FP32/8-bit, return_extended_recs=False. Matched P5c and P5d; one captured diagnostic, one uninstrumented warmup, three fresh measured pairs per mode (20 updates total, 12 measured), AB/BA/AB. Exact captured comparison and exact final science for each warmup/timing arm. Only train on first128 audited training rows. No held-out rasterization/evaluation, no W3/H450, no repeated R1 timing. Serial independent worker processes; idle CUDA context/cache caveats as before.

Primary gate: at least 5% lower whole-training maximum allocated peak on at least one mode, with >=2/3 paired peaks individually at least 5% lower. Record each pair, reserved peaks and runtime distribution. Secondary gate: no >5% median paired runtime regression, no >5% increase in another arm's maximum allocated peak, <=10% relative timing range for each arm. These practical gates are not significance tests or general non-regression proof. Phase-specific memory reduction alone is not an end-to-end benefit. If only a phase is plausibly affected, consider a separately reviewed targeted phase-memory diagnostic (not a full profiler campaign); if noise or runtime cost dominates, review rather than automatically extend. No post-hoc relaxation.

Only if screen promising and user reviews scope: one relevant CPU control (mode with largest qualifying CUDA memory saving), three blocks of five fresh updates per arm plus diagnostic/warmup, conditional full 1833-test suite (1717 inherited +116 new) with zero failures/errors/skips. No automatic repeat if noisy. No acceptance or P5e implementation without evidence review.

## Execute initial screen

```bash
cd ~/code/tactile_braille_reading
git pull --ff-only
bash scripts/research/run_rsnn_p5d_history_validation.sh \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

All results directly under results/rsnn_performance/p5/p5d_history/run_*: raw per-arm scientific/timing/memory records, comparison.json, report.md on completed comparison, JUnit, source/environment metadata, logs, exit status, ZIP and SHA256 adjacent. Failure and interrupt packaging attempted; abrupt kill/power loss may prevent packaging. Temporary exported sources and real batch file disposable, no raw dataset committed or archived. Prior evidence untouched. No new dependencies, remote jobs, precision changes, HPO/early stopping redesign or reference promotion. P5e and streaming separately gated.


## Initial targeted attempt — 2026-12-16

Archive `results/rsnn_performance/p5/p5d_history/run_20261216_163859_JFrs4A.zip`, SHA256 `957ba148b02a314088e850e18779d4257b4358cfaeb2502778df1c4c4c5a639d`; CRC verified, clean start/end e39f31a915556d03122103c2bb2839934c9dce99, syntax passed, exit 1. JUnit and test log agree: 88 passed, 28 failed, 7.27 s. All 48 isolated NaN/+Inf/-Inf checks and all eight empty-timestep cases passed. Of 48 history/gradient comparisons, 32 passed and 16 recurrent BPTT cases failed because the direct layer constructor leaves rec_weights.requires_grad=False, whereas the test requested its derivative. All 12 native fault-injection cases stopped before reaching the injection because the fixture selected expected_accuracy without a validation split. These are fixture setup failures, not demonstrated production regressions. W1 and W2 did not run; no performance conclusions.

Test-only correction 3799f367ab50f6e5c95883c4032860e2f476738c enables recurrent weight gradients in the direct BPTT fixture and passes the existing synthetic validation split to expected-accuracy training. No assertion, expected value, tolerance, case count, production pin, or benchmark budget changed. Repeat the original initial screen command on the corrected checkout, retaining this failed attempt. Full local rerun pending; P5d remains unaccepted. No P5e work.


## Corrected screen results — 2026-12-16

Archive `results/rsnn_performance/p5/p5d_history/run_20261216_164040_1sRrXz.zip`; CRC rechecked and SHA256 `45ca5a319ddd2569df6da335c919916eea1e109bae8993bf46701cc899e5bb6f`. Clean measured checkout 7bd0435d8b376132107bf5077a0852cd30b63007, production pin 9e2961f unchanged. comparison.json SHA256 `27c85e1109c518b1c4640c450c76f900aa20028fb89b2f8820e8294e85c9e3e2`. Prior independent review covered all 140 raw arms: 116/116 targeted tests passed (5.31 s), 40 three-revision W1 cases / 80 exact pairs, 2 captured W2 exact pairs and 16 exact non-diagnostic final replays. No held-out rasterization/evaluation. Exit 0, COMPLETE / NO_CLEAR_BENEFIT. Source and environment checks passed.

| CUDA mode | P5c median s | P5d median s | Paired reduction | Faster pairs | Ranges P5c/P5d | Allocated peak P5c/P5d bytes | Reserved peak P5c/P5d bytes |
|---|---:|---:|---:|---:|---|---|---|
| BPTT exponential | 13.283288 | 12.922960 | 1.674883% | 2/3 | 4.3663% / 2.1146% | 315874304 / 315538432 | 369098752 / 375390208 |
| Frenkel | 6.247127 | 6.188471 | 1.478014% | 2/3 | 5.7837% / 0.5668% | 224017920 / 223682048 | 297795584 / 283115520 |

Both modes exhibit the same 335872-byte (0.3203125 MiB) allocated-peak reduction in every pair, approximately 0.106% and 0.150%, far below the 5% practical memory criterion. Reserved memory changes by +6/-14 MiB, not live tensor savings. No material runtime regression under the practical screen; no demonstrated speedup or general non-regression. No full W0 or CPU confirmation authorized. Eliminating a 21.68 MiB hidden history stack does not imply the same reduction in whole-run peak, because allocation lifetimes, retained histories/graph, integrity flags and other temporary allocations differ. Need targeted attribution before deciding whether to retain this more complex candidate.

## Approved two-update phase-memory diagnostic

User authorized one instrumented native W2 Frenkel training update per P5c/P5d revision, no additional timing campaign. No production changes. New standalone probe and runner; historical screen and accepted helpers unchanged. Both revisions exported separately, Git-tracked source blobs verified, production hashes and import roots checked, audited training batch and software environment matched to original screen. Original comparison and two captured Frenkel arm files hash-pinned. Each new update must exactly match its own prior captured diagnostic in full recorded science (including actual forward histories, gradients, optimizer state and final masters, RNG, scores and metrics), and the two new captures must match each other. No new tolerances.

Disjoint allocator reset scopes: forward before hidden layer, hidden recurrence up to first membrane stack, hidden history assembly and final checks, remaining forward after hidden return, manual gradient. Synchronize at these boundaries only for diagnostic accuracy; additionally observe before/after counters, shape and logical bytes at the exact pinned membrane/spike/synaptic stack source lines, without keeping tensors or frame locals. Stack existence is asserted: P5c three dense stacks, P5d two. No extra dense history created by instrument. Aggregate hidden and complete forward peak = maximum of constituent disjoint peaks, not sum; record entry, exit, peak allocated/reserved and additional peak above entry. Capture hashes and optimizer snapshots outside measured forward/gradient scopes. Per-step stack wrapper delegates unchanged operations, does not synchronize or record per-step values. Instrumentation affects runtime; ignore all timing fields. No clean whole-run measurement or warmup in this follow-up; original screen supplies whole-run peaks. Phase counters are not an additive allocation decomposition. Separate processes run serially; no held-out use, H50/H450 scaling run, full suite, CPU control or P5e. Stop after the two updates and review evidence before retention decision.

```bash
cd ~/code/tactile_braille_reading
git pull --ff-only
bash scripts/research/run_rsnn_p5d_phase_memory.sh \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl \
    --screen-report results/rsnn_performance/p5/p5d_history/run_20261216_164040_1sRrXz/comparison.json
```

Permanent evidence under `results/rsnn_performance/p5/p5d_history/phase_memory/run_*`, memory.json, both raw scientific records, worker logs, report.md, source/environment metadata and adjacent ZIP/SHA256. Historical report directory (including timings/p5c/frenkel_diagnostic.json and timings/candidate/frenkel_diagnostic.json) must be retained unmodified. Local runtime and phase measurements pending; no claim of diagnostic success or P5d acceptance. Continued local backup not independently verified.


## Two-update phase-memory results — 2026-12-16

Archive `results/rsnn_performance/p5/p5d_history/phase_memory/run_20261216_165331_BXtHLd.zip`, SHA256 `a707a3d52cb03791a545c39d8c4a28f9dd59cda3180204354a7dfdb262312d18`; CRC passes, exit 0, COMPLETE, clean start/end 51e934039ec5b3ede22af52a3decd1bd6972eb10. memory.json SHA256 b261da2b9cc1fc1092ebd9b05480aad8260e729b903952f2a091ea76bb1a549e. P5c/P5d pinned exports 107/109 tracked blobs verified by harness. Independently re-opened original screen ZIP, verified comparison.json and both historical Frenkel diagnostic hashes, compared config/input/label/scientific/capture fields exactly for each new arm versus its own historical arm and the two new arms versus each other. Both single updates complete; raw phase and stack records agree with summary. Source and stable environment start/end equal. No held-out rasterization/evaluation recorded.

| Scope | P5c peak allocated bytes | P5d peak allocated bytes | Saving MiB | Reduction |
|---|---:|---:|---:|---:|
| Forward preparation | 126387200 | 126387200 | 0.000 | 0.00% |
| Hidden recurrence | 153220096 | 132387328 | 19.868 | 13.60% |
| Hidden history assembly / aggregate hidden | 194682880 | 156116992 | 36.779 | 19.81% |
| Remaining forward / aggregate forward | 215498240 | 215162368 | 0.320 | 0.156% |
| Manual gradient | 130478592 | 130142720 | 0.320 | 0.257% |

Observed three dense history stacks on P5c, two on P5d. Each stack shape [128,3700,12] FP32, 22732800 logical/storage bytes (21.6797 MiB). At first membrane stack, allocated entry 153202688 vs 132370432 bytes (19.867 MiB reduction); P5c synaptic stack adds 23068672 allocated bytes at its observed before/after boundary, P5d does not execute it. Hidden assembly peak reduced 38565888 bytes; both hidden-return endpoints are exactly equal (123.575 MiB rounded). Thus the local benefit is predominantly temporary storage; a later forward segment determines aggregate peak. The manual gradient increment above entry is essentially unchanged; do not infer a gradient algorithm saving. Hidden peak reserved 264/200 MiB, full forward reserved 284/258 MiB (instrumented session); reserved is allocator caching, not live storage. Historical clean W2 peaks remain the only whole-training measurements. Instrumented forward peaks differ in absolute level from historical clean whole-run peaks, but both show exactly 335872-byte aggregate reduction. Do not equate absolute values across scopes/sessions or interpret diagnostic runtimes. No exact attribution within the remaining forward segment; no H50/H450 measurement or extrapolated peak saving.

**Review recommendation, not acceptance:** retain P5d for the demonstrated 19.81% local hidden-phase peak reduction, subject to user approval of that narrower value proposition and final regression. Original whole-training practical gate still NO_CLEAR_BENEFIT; retain the failed first targeted attempt too. No further timing campaign recommended. If retained under this local-memory rationale, run W0 1833 tests once; explicitly acknowledge CPU timing non-regression remains unverified if user authorizes omitting that control. Do not label original memory screen passed or waive any scientific check. No further production changes, P5e or larger workload without separate approval. Local backup and CI not independently verified.


## Retention approved; final W0 only — 2026-12-16

User explicitly approved retention for the measured 19.81% (36.779 MiB) local hidden-layer allocated-peak reduction, with the original NO_CLEAR_BENEFIT whole-training screen unchanged, CPU performance non-regression unverified, and no further timing campaigns. No claim of general memory reduction or speedup, no extrapolated large-network peak, no relaxed scientific tolerance. P5d remains pending final full regression and evidence review. Previous targeted, W1, W2 and phase evidence remains immutable; no repetitions requested. P5e source review authorized, not production implementation.

Final regression-only runner: `scripts/research/run_rsnn_p5d_final_regression.sh` (commit ca62f434a76ef6e02d54777a6609da8f050869eb). Before running tests, require clean branch and unchanged production/dependency lock versus 9e2961f; allow only the approved diagnostic/closure scripts and documentation since the screened checkout; require the hash-pinned original screen and phase-memory JSONs, matching candidate and exact replay, unchanged production/test hashes, and available CUDA. Record environment and source manifest. Run `pytest scripts/tests` once, require exactly 1833 tests (1717 inherited + 116 new), zero failures/errors/skips, exit 0 and unchanged clean checkout. No dataset argument or new benchmark, W1/W2 comparison, diagnostic or CPU timing control. Preserve the final ZIP, SHA256, JUnit, logs and summary under `results/rsnn_performance/p5/p5d_history/final_regression/run_*`. Failed attempts also preserved when packaging possible. Local execution pending; no acceptance claim yet.

```bash
cd ~/code/tactile_braille_reading
git pull --ff-only
bash scripts/research/run_rsnn_p5d_final_regression.sh
```

The previous screening and phase-memory run directories must remain in their documented locations, with original comparison.json and memory.json. If only ZIPs were retained, restore the original directories without modifying contents. No further P5d computation unless review identifies an actual issue. P5e review in [P5 plan](rsnn_performance_p5_plan.md).


## Final W0 and closure — 2026-12-16

Archive `results/rsnn_performance/p5/p5d_history/final_regression/run_20261216_170141_nQZ3Nq.zip`, SHA256 `bc0f91ceeb3f08cbe8372c2ece04c9022ee3248ea5a8baf26ae232b030912adf`. ZIP CRC passes. Clean start/end checkout 3fbb27aa2d4fb4aa33b7804fccf78ab472190009. Exit 0, READY_FOR_REVIEW. Independently parsed full.xml: 1833 distinct test cases, including all 116 P5d cases; zero failures/errors/skips, 46.759 s JUnit and 46.78 s console. Preflight manifest records candidate 9e2961f1f86d21d337484a7c7b495a4bd90a561a, unchanged production/test/lock hashes, original screen and phase report hashes matching documented pins, and CUDA available (RTX A500 Laptop GPU, torch 2.13.0+cu130, two threads, CUDA matmul TF32 false). Source changes listed are only authorized diagnostic/closure scripts and documentation. No additional timing or memory experiments requested or recorded; no real encoded dataset used by closure runner. Local backup and CI not independently verified.

**Disposition: accepted within the user-approved scope.** Demonstrated local hidden-phase allocated-peak reduction 36.779 MiB (19.81%) at the instrumented W2 Frenkel anchor; original whole-training NO_CLEAR_BENEFIT disposition unchanged (335872-byte peak reduction in both CUDA modes), no general speedup or larger-network peak claim. CPU timing non-regression explicitly unverified by approved omission. All exact-science, fault-injection and final regression gates passed. No further P5d runs needed. P5d production pin 9e2961f becomes immediate accepted predecessor for separately authorized P5e; R1 frozen unchanged. P5e source review complete; production implementation requires explicit approval.
