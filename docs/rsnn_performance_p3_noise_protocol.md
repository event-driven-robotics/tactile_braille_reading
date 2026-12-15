# P3 neuron dynamics: D01–D04/D10–D11 candidate and validation protocol

2026-12-15. User explicitly accepted D18–D22/D24 with documented caveats and authorized D01–D04/D10–D11. D09 previously accepted; seven accepted decisions. Predecessor 2d1ee01882ab26838f116aa036ab75055b4c1d1f (accepted data implementation unchanged). L0 remains immutable. No R1, HPO/early-stop redesign or optimizer change.

## Scope
Production commits e0b8d06 and 00ae339 change only utils/neuron_models.py; final blob f6c1954a72e7f3a94804ad365ce906ff639e400b. Historical constructor name weight_variance is a percentage of nominal threshold, stored attribute remains absolute standard deviation for compatibility. Validate finite nonnegative percentage and resulting std. None/zero std uses nominal threshold without a draw. Positive noise remains one untruncated scalar CPU Gaussian draw per actual spiking layer/timestep, shared across neurons/batch; use default floating dtype for scalar parameters, explicitly convert nominal/std to float (integer nominal supported). Independent noise/shuffle/init/evaluation streams and copying/persistence remain D05–D08/D28. No new threshold record API until needed by D17/D31. E-prop readout integrates voltages and returns probabilities, so no readout threshold draw. No change to distribution, no clipping/resampling negative or zero draws. Soft reset subtracts realized threshold used for strict comparison, with emitted spike detached; hard reset unchanged. Existing D09 leak, clamp order, previous off-diagonal recurrent spike contribution, synaptic integration and counter semantics preserved. Ref R blocks next R steps, integration continues, reset on emitted spikes only, state clears between passes; no refactoring for speed. Larger-than-constructed batch capacity remains D28; existing supported partial batches checked.

The manual e-prop gradient still uses legacy threshold and eligibility rules. Forward correction does not certify noisy e-prop gradients; D12–D17/D23 remain pending. D03 intentionally changes downstream RNG progression relative to historical zero-percent runs. No claim of identical seeded full training trajectory, no silent migration of historical artifacts. D28 gate remains.

## Independent tests
scripts/tests/test_noisy_neuron_dynamics.py (56d1cc0, ad15aca, e4e1ddc, b045984): 142 parametrized tests expected when CUDA available. 64 independent state/tangent subcases (2 devices x 2 dtypes x 2 layer kinds x 2 resets x 2 forward modes x 2 decay types), explicit injected shared scalar draws including negative/zero thresholds, strict equality, blocked spikes, recurrence with nonzero masked diagonal, synaptic state, clamp, refractory state and partial batch. Independent scalar recurrence and forward sensitivities to drive and recurrent weights, not finite differences through hard spikes. Forward/mask/counters exact on binary-exact fixtures; BPTT rtol3e-5/atol2e-6 FP32, rtol1e-10/atol1e-12 FP64 specified beforehand; no manual e-prop gradient oracle in this package. 16 None/zero exact trace/gradient and RNG-free tests; 8 actual positive Gaussian draws and CPU RNG replay across layer/timestep (BPTT two spiking layers, e-prop one); 40 refractory cases (None/0/1/2/3, both resets and layer types, both devices), 8 invalid noise percentage 2 integer nominal cases and 4 explicit nonpositive-threshold emission/reset cases. Re-run existing D09 tests and full regression suite; expected 465 total (323 previous +142), not measured. Record actual collection, skips and failures. Do not relax tolerances merely to pass. 

## Paired predecessor/current measurement
scripts/research/rsnn_p3_noise_probe.py (65e6559, 0ad9393) verifies scoped git diff, exact corrected blob, clean checkout. Load pinned accepted predecessor neuron definitions from local git object in memory, use same unchanged update helper, no checkout mutation. Record helper hashes, device/version, TF32/matmul precision, input/master hashes, loss, traces, gradient/master/Q/optimizer snapshots, refractory masks, RNG before/after, finiteness and memory. Fresh CPU-generated matched masters and Adamax, seed42 reset after construction. Synthetic W1 B4/T64/H12/I24/C6, all four modes x FP32/64 x hard/soft x None/0/10%, 48 pairs/device (96 updates); default scalar dtype FP32 for both model dtypes, not an exact reproduction of prior default FP64 probe. Actual torch.normal calls recorded (instrumented timing not used for speed). For None/0, exact scientific equality predecessor/current, current RNG unchanged, predecessor zero consumes CPU RNG. For positive noise draws and post-update RNG exact across revisions, hard-reset all science exact, soft-reset differences allowed (not forced on every fixture). Within current None/0 exact scientific and RNG equality. Includes native graph-enabled manual e-prop updates for regression of unchanged paths, not proof of mathematical eligibility correctness.

Optional real batch enabled by --trusted-encoded: reuses existing data validation preparation on audited file with train/validation only, matches independent P2e coordinates, same ordered corrected split and first128 training records, T3700/H12/I24/C6 FP32, 8bit, zero noise, hard reset. Four learning modes, one warmup pair and three measured adjacent pairs/device/mode, alternate order, fresh initial state and optimizer for each arm. Exact scientific equality across revisions and repeats; zero-noise RNG difference only. Synchronized forward/gradient/optimizer/total times, peak allocation, paired raw timings and medians; no per-draw instrumentation in timed arms. No full epochs, no convergence/accuracy claim, not a statistical guarantee or R1 optimization. Optional --repeats can be explicitly reduced with documented limitation. No fallback on resource error; retain ERROR JSON. No actual held-out rasterization/evaluation. This is a new corrected-data baseline, not a direct timing comparison to earlier shifted L0 runs. No production changes beyond neuron dynamics, no dependency change.

## Execute on WSL
```bash
git pull --ff-only
mkdir -p results/rsnn_performance/p3/noise
set -o pipefail
(
    git rev-parse HEAD
    git status --short
    git hash-object utils/neuron_models.py scripts/tests/test_noisy_neuron_dynamics.py
    poetry run python -m pytest scripts/tests/test_noisy_neuron_dynamics.py scripts/tests/test_saturating_linear_decay.py -ra -vv
) 2>&1 | tee /tmp/rsnn_p3_noise_tests.txt
(
    git rev-parse HEAD
    git status --short
    poetry run python -m pytest scripts/tests -ra -q
) 2>&1 | tee /tmp/rsnn_p3_noise_full_suite.txt
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_p3_noise_probe.py --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl --device "$dev" --output "/tmp/rsnn_p3_noise_${tag}.json"
done
zip -j /tmp/rsnn_p3_noise.zip /tmp/rsnn_p3_noise_{tests,full_suite}.txt /tmp/rsnn_p3_noise_{cpu,cuda}.json
cp --update=none /tmp/rsnn_p3_noise_{tests,full_suite}.txt /tmp/rsnn_p3_noise_{cpu,cuda}.json /tmp/rsnn_p3_noise.zip results/rsnn_performance/p3/noise/
```

All new tests and probes statically reviewed only; no runtime validation performed here. User review/acceptance required before D05–D07. No R1, no optimization.
