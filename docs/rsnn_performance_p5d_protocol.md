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
