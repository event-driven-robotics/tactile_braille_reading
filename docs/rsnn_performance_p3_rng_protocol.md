# P3 D05–D07: scientific snapshots and independent RNG streams

2026-12-15. User accepted D01–D04/D10–D11 with documented caveats and authorized D05–D07. Thirteen decisions formally accepted; new package implemented, validation pending. Immediate predecessor f1cbb870b9f8327b1c81c9e3682ef6cb91338bf0 (accepted noise dynamics and data corrections); L0 immutable. No R1, HPO/early-stop policy change or learning-rule edit.

## Scientific contract

D05: copy_layers creates independent layer objects without invoking constructors. Preserve all current scientific configuration including absolute Gaussian threshold std, dtype/device, dimensions, leak/synapse/reset/refractory settings and trainability flags. Master copies are detached cloned leaves, not aliased, with no gradients. Reset counters and discard recorded activity; no optimizer or generator state copied. Fail on unknown tensor attributes rather than silently dropping future scientific state. No RNG consumed. D06: selected models retain configured noise; default evaluation_noise=configured, explicit disabled uses nominal threshold in the scoped forward pass without changing model attributes or training noise. Noise percentage CLI help clarified (not absolute std).

D07: utils/rsnn_rng.py implements versioned seed derivation rsnn-rng-v1: big-endian first eight bytes of SHA256 of UTF-8 "rsnn-rng-v1:<unsigned master>:<role>", reduced modulo 2^63. Run seed is configured seed or recorded system-entropy 63-bit seed. Each repetition derives a distinct seed from run seed and zero-based repetition index, except explicit controlled repetition seeds retained unchanged. Explicit split seed retained; if missing, derive a separate repetition split seed reduced modulo 2^32. This makes formerly implicit split randomness reproducible; original stratification ratios and explicitly seeded membership unchanged. Replay run with --seed recorded rng_run_seed. Existing NumPy/PYTHONHASHSEED global compatibility uses seed modulo 2^32, torch seed uses full supported integer; production training streams do not depend on these globals.

| Role | Device/lifetime |
|---|---|
| initialization | model device, separate generator during builder construction |
| shuffle | CPU persistent per train() call, RandomSampler |
| train_loader | CPU persistent per train() call, DataLoader worker base seeds |
| training_noise | CPU persistent per train() call, one scalar per spiking layer/time |
| evaluation noise / tie / loader | three independent CPU generators, fresh replay for each evaluation purpose |

Design choice: fixed common random numbers within a repetition for validation selection; independent purposes classification (standalone), trace (standalone), train_epoch, selection, train_final, test_final. Each derives its evaluation master from repetition master or explicit evaluation_seed plus purpose; each role derives from that master. Same purpose/seed/batching replays draws independent of evaluation call count, unrelated global draws and prediction emission. Explicit seed changes replay; a user-requested new seed is necessary for independent stochastic repetitions. No stochastic tie draws for online expected correctness or expected selection without predictions; legacy discrete selection uses separate tie stream. Training always uses configured noise. Default configured evaluation including selected model, explicit disabled mode labeled. Final validation uses selection purpose, final train/test use own purposes. Separate trace replay uses corresponding purpose for CLI artifacts, but is still a separate forward pass; D31 same-realization capture required and no general guarantee under different batch boundaries or external hooks. Positive threshold sampling remains CPU/default floating dtype and untruncated; zero disabled consumes no generator state. Scoped generators restored on exception. Evaluation additionally forks global torch CPU/active CUDA RNG for custom hooks; does not control arbitrary third-party Python/NumPy/CUDA RNG usage, callbacks that mutate models or unsupported stochastic datasets. Low-level layer/forward callers retain global noise/initialization convention outside explicit rng_scope; documented opt-in scope, not automatic exact continuation. Supported measured scope CPU/CUDA, FP32/64; backend generator restoration depends on same environment. No claim cross-device bitwise identity.

Generator states JSON-compatible role/device/seed/byte-list with version; RNGStreams.from_state_dict restores and validates. Persist rng_manifest_rep_<zero-based>.json with run/repetition/split seed, initialization and training states, evaluation policy, explicit evaluation seed and actual derived role seeds by built-in purpose; experiment parameters record realized run seed before training, journal/NPZ carry RNG metadata and manifest reference where available. Manifest describes **final training** RNG, not selected epoch continuation; no optimizer/iterator/selection history restoration, no claim of full recovery. D08/D28 checkpoint gate remains; D29 exact continuation deferred. Existing HPO objective and early stop control flow unchanged; explicit controlled seeds/global callback compatibility retained.

## Implementation
- Noise acceptance report 0ecf21f.
- Named RNG utility 23021b3/432145f; neuron initialization/noise routing 52e2e0b; scientific copies, initialization and training streams 949d82e/6a388d9; evaluation/trace scope 177cd37; tie generator ff4779c.
- Standalone CLI 5ac552b/af863ed/a9b883c; NNI entrypoint bdfad7e/a66709b/7ae4fb9/0f92782; metrics 9a8626f and monitor 8b8db10.
- New regression scripts/tests/test_rsnn_rng_contract.py fd50c41/b5c069d; new paired diagnostic scripts/research/rsnn_p3_rng_probe.py 6af9997/3132bc0. No data or neuron-equation change, no manual gradient correction (D12–D17/D23 still required).

## Validation requirements (prospective)
68 new parametrized tests expected on CPU/CUDA: 24 copy cases (2 devices x2 dtype x3 noise x2 forward modes), 2 state/initialization/replay manifest cases, 8 eval/tie/noise replay cases, 32 actual builder/training cadence pairs (four modes x two metrics x two noise settings x two devices, three epochs/2 batches each), 2 CLI/invalid state tests. Exact hashes for inputs, all traces, gradients, masters, selected model, initial weights and private generator states in matched corrected cadence arms, including extra copy/evaluation/trace, intentional unrelated global draws and differing global initial seed, telemetry on/off and expected/discrete metrics. Worker0 for small regression speed. Existing 465 tests must pass (expected full total 533, not observed). Existing D09/data/noisy dynamics tests retained. No tolerance relaxation.

Paired diagnostic loads actual predecessor neuron/snn/evaluator/train modules from pinned Git blobs in memory, reconnects dependencies to old versions, never modifies checkout. Same synthetic data and fixed initial masters, W1-like B4/T32/H12/I24/C6, seven samples, 3 epochs, actual train, strict metrics and positive20% noise/soft reset, no held-out data. Four modes x two metric modes x two revisions, base/stress pairs per device (16 pairs, 192 optimizer steps), worker0. Stress extra fixed-weight train evaluation, copies, classification and trace passes after each epoch. Record actual batch order/trace/gradient/weight/noise/selection fingerprints, time, RNG and copy configuration. Corrected pairs exact for every scientific field and no global torch RNG change; legacy coupling may vary by device/metric, measure rather than require divergence in every arm. Additional two corrected native four-worker DataLoader pairs per device (exp BPTT and Frenkel, expected mode, 24 updates) exact. Copy timing on B128/H12/T64, positive noise, frozen recurrent matrix, live traces: one warmup plus20 copies/revision, synchronized cost, original/copy weight independence, RNG before/after, std/flags and same seeded trace replay; sequential groups, descriptive only.

Optional actual data (--trusted-encoded): reuse accepted data probe preparation, enforce original hash, independent P2e coordinates, exact ordered train/validation identities; first128 canonical train records T3700/H12/I24/C6, FP32 8-bit, hard reset/10% noise. Four learning modes, one warmup and three measured adjacent pairs/device. Fresh fixed initial masters and Adamax each arm; explicitly set corrected private CPU generator to same legacy CPU RNG state for isolated update comparison (not normal D07 role-derived seed). Require exact loss/trace/grad/master/Q/optimizer/refractory snapshots, corrected global state unchanged, private noise final state equals predecessor CPU final state. Measure synchronized phase medians, memory, raw pairs; no full epochs, no convergence/accuracy or statistical speedup claim. E-prop regression is not independent eligibility oracle. Dataset preparation time excluded. No real held-out feature rasterization/evaluation. No automatic fallback. Existing historical artifacts unchanged.

## WSL execution
```bash
git pull --ff-only
git branch --show-current
git status --short
git ls-tree HEAD scripts/tests/test_rsnn_rng_contract.py scripts/research/rsnn_p3_rng_probe.py
mkdir -p results/rsnn_performance/p3/rng
set -o pipefail
(
    git rev-parse HEAD
    git status --short
    git hash-object utils/rsnn_rng.py utils/neuron_models.py utils/train_snn.py utils/validate_snn.py utils/snn.py scripts/tests/test_rsnn_rng_contract.py
    poetry run python -m pytest scripts/tests/test_rsnn_rng_contract.py -ra -vv
) 2>&1 | tee /tmp/rsnn_p3_rng_tests.txt
(
    git rev-parse HEAD
    git status --short
    poetry run python -m pytest scripts/tests -ra -q
) 2>&1 | tee /tmp/rsnn_p3_rng_full_suite.txt
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_p3_rng_probe.py --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl --device "$dev" --output "/tmp/rsnn_p3_rng_${tag}.json"
done
zip -j /tmp/rsnn_p3_rng.zip /tmp/rsnn_p3_rng_{tests,full_suite}.txt /tmp/rsnn_p3_rng_{cpu,cuda}.json
cp --update=none /tmp/rsnn_p3_rng_{tests,full_suite}.txt /tmp/rsnn_p3_rng_{cpu,cuda}.json /tmp/rsnn_p3_rng.zip results/rsnn_performance/p3/rng/
```

All new implementation/tests/harness reviewed statically only. Runtime validation pending, no acceptance of D05–D07 yet. Do not run costly real-batch diagnostics if dedicated/full tests fail; retain errors and review first. No remote jobs or merge. Next after acceptance D12–D17/D23 (eligibility, clamp, realized threshold, frozen gradients, delayed supervision), then remaining precision/persistence/monitoring. 
