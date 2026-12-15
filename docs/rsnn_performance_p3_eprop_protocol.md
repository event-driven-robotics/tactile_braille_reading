# P3 D12–D17/D23 — mathematical e-prop correction protocol

2026-12-15. User accepted D05–D07 with documented caveats and authorized D12–D17/D23. Accepted predecessor code at 874d1e4a9e2e012ec907e2f30531da87c752a3e8 (subsequent commits documentation only). Sixteen accepted decisions. No R1, HPO/early-stopping redesign, data/split or optimizer policy changes.

## Mathematics and evidence

Use P2d scalar, paper-fidelity and actual training reports, P2e A15 delayed-window findings and P2g measurements. Immediate predecessor must be compared on matched inputs, initial masters, threshold draws, training/selection seeds and precision. Preserve D09, D01–D11, D18–D22/D24 and D05–D07. Linear or synaptic e-prop learning remains rejected (two-state eligibility not approved); BPTT unaffected.

For hidden neuron j at time t, before lower clamp u, recorded v=max(u,lower), c=1[u>=lower] (or 1 without clamp). z is emitted spike. a=1 for stopped subtractive reset or 1-z_previous for stopped multiplicative reset. Local eligibility epsilon_j_i(t)=c_j(t)*(beta_rec*a_j(t)*epsilon_j_i(t-1)+q_i(t)), q=x(t) or z(t-1). This gates both direct and historical terms, not just instantaneous spike derivative. Recurrent diagonal zero. Realized scalar theta(t) recorded from the same forward; psi=1[not refractory]*max(0,1-|v-theta(t)|/theta_nominal) times .3/theta_nominal (Bellec) or gamma (Frenkel). Nominal positive, no division by realized threshold, no clipping Gaussian draws. For Bellec bar_e(t)=beta_out*bar_e(t-1)+psi(t)*epsilon(t); Frenkel uses instantaneous psi*epsilon, no bar_e. Both bar_z(t)=beta_out*bar_z(t-1)+z(t). Error=per-step readout membrane softmax minus one-hot target; feedback=error times effective output weights. Gradients sum over samples and supervised times, times configured per-layer multipliers, not mean. D16 preserves monitoring loss (log-softmax of summed probabilities) distinct from manual gradient rule. Frozen weights remain in forward/feedback but no allocation or gradient accumulation for their eligibility, no optimizer updates. E-prop training forward and manual math under no_grad; BPTT autograd remains intact. Do not equate manual gradient with full recurrent BPTT.

D15 implementation choice: factorized presynaptic traces only with stopped soft reset and no configured lower clamp; conservative extended per-synapse traces whenever clamp configured (even if inactive for particular batch) or hard reset. Bellec still retains filtered per-synapse eligibility. Label variant explicitly; not hardware-identical ReckOn. No dynamic factorization optimization. New runtime traces (threshold, clamp gate) are detached and reset on fresh model copies; not new master weights. Direct grads_batch callers must provide clamp gate for configured clamp and realized threshold history for positive configured noise; cannot infer clamp derivative from clamped voltage. No implicit reconstruction from independent noise draws.

D23: full histories from t=0, supervised indices [N-K,N), K None/all or integer 1..N. Legacy 0 explicitly normalized to None. Invalid bool, fractional, negative or oversized windows reject. CLI --eprop-delayed-output (alias --delayed-output) only for e-prop; existing programmatic delayed_output remains supported for either mode, BPTT default full and explicit late loss still full temporal backprop and full-trial regularizers. One resolver for train/eval/data; actual trace export remains full duration. Persist normalized effective window and label in metrics/params; no actual test evaluation in diagnostics. Checkpoint migration D28 still pending.

Acceptance: independent scalar oracle on same actual forward traces and injected draws, including all three matrices, clamp equality/below, hard/soft, refractory, negative/zero theta, quantized feedback, frozen weights, K=1/intermediate/N/None, early-only input/rec/output eligibility, per-layer scaling and batch sum. Existing full regression unchanged except explicit fixtures needing corrected metadata. Compare predecessor and corrected on no-clamp/no-noise controls plus discriminating cases; matched full-duration corrected-data FP32 e-prop update cost and graph/memory, no speedup guarantee. User-run CPU/CUDA evidence before acceptance. No remote jobs.


## Candidate implementation and validation (2026-12-15)

D05–D07 acceptance recorded in ee9fe3f. Production candidate:
- Same-forward recurrent hidden pre-clamp boolean gate and realized scalar threshold history: 6fc5716, 86c84c8. CPU scalar history is stacked and transferred once; BPTT does not create these histories. Copy routine clears them. No forward membrane/spike/threshold or refractory semantics changed.
- Local eligibility, frozen matrices and graph-free production manual training: 4cb5d11, f90a58c, 1cbf2ec. Frenkel contracts psi*learning with shared or extended pretrace, preserves prior multiplication order; Bellec retains filtered eligibility. D16 sums and multipliers unchanged. Low-level run_snn retains caller-managed grad context for diagnostic/autograd reference use; production train() explicitly disables autograd for e-prop. No optimizer replacement.
- D23 normalized supervision and metadata: 73dc891, 0ce452e, eb148ce, 513ae29, 161492e, 379ca1f, a8f0b62, 7ddb2de. Monitoring recognizes new metadata (3e88666); epoch journal includes realized window/variant. CLI --eprop-delayed-output K (aliases --delayed-output, --delayed_output) for e-prop; programmatic delayed_output remains separately supported for BPTT. No default window changes.
- Independent tests scripts/tests/test_corrected_eprop.py (5e56245). Existing RNG copy test updated for new reset-on-copy runtime histories (11af125), no relaxation of accepted scientific checks.
- Matched predecessor/current probe scripts/research/rsnn_p3_eprop_probe.py (88f42b4), guarded by scoped Git diff and clean checkout, records all affected blob IDs and imported helper hashes, exact accepted predecessor loaded from immutable Git objects.

### Prospective acceptance matrix

320 new pytest cases expected with CUDA: 256 independent actual-forward/causal-sum gradient tests (2 devices x2 precision x2 modes x2 reset x2 clamp x2 noise x4 windows). Noisy fixtures use 2-bit quantization with independent nearest-even expected codebook, noise-free use unquantized binary-exact fixture. Check independently reconstructed pre-clamp gate, emitted spikes, refractory mask, threshold, readout membrane/probabilities, and explicit causal products and sums for each weight. Relative/absolute tolerances fixed before run: FP32 3e-5/3e-6, FP64 1e-10/1e-12; discrete histories exact. 32 frozen-target tests including all combinations, accumulation and graph-free grads; 2 clamp direct-term/equality tests, 2 early-only history tests including nonzero input/recurrent/output gradients and independence from pre-window error; 6 invalid-window tests, 5 loader and CLI cases, 4 actual evaluation classifier/full-history cases with contradictory early/late predictions, 12 actual builder/training tests across modes/devices and frozen matrices, 1 BPTT late-loss temporal-gradient control. Expected full suite 853 (533+320). Not yet executed. Existing full suite must pass; preserve any failures and review before changing tests/tolerances.

### Matched update comparison

36 synthetic paired updates/device: two e-prop modes x two dtypes x eight cases (soft/hard no-clamp zero-noise controls, clamp-only, positive-noise-only, late clamp/noise, each frozen matrix) plus four BPTT control pairs (linear/exponential x FP32/64, explicit late loss). W1 B4/T64/H12/I24/C6, quant8, same initial masters, same named CPU threshold-noise generator, same full actual forward, same late window and multipliers. Each arm fresh optimizer, predecessor e-prop retains autograd, corrected no_grad. Record hashes, values, loss, graph flags, finite weights/gradients/optimizer, RNG, peak/live memory; frozen matrix unchanged and excluded from optimizer; corrected frozen grad None. Exact matching forward and RNG for every pair, exact all active gradients and masters for no-clamp/no-noise controls and BPTT, exact output gradient/update for e-prop discriminating cases; hidden gradients may change under clamp/noise. No demand that every discriminating fixture produce a large change. Synthetic scalar oracle tests are the scientific acceptance criterion; predecessor comparisons are not ground truth.

Optional actual data (--trusted-encoded): reuse accepted P2e/P3 coordinate and membership oracle, first128 canonical training records T3700/H12/I24/C6, FP32 8-bit. Two modes x two settings: soft/no clamp/zero noise/full window (control), hard/clamp-1/10% noise/final256 supervised steps (extended). One warmup plus three measured adjacent pairs/device/setting with alternating order (16 pairs/device). Same inputs, matched initial masters and RNG; do not compare changing windows or data between arms. Phase timings, graph flags, allocated/reserved memory and scientific comparisons, snapshot overhead excluded from timed region. Both variants use full duration histories. Descriptive paired timings, no convergence or universal speedup claim. All data diagnostics restrict real records to train/validation only; full-batch updates train subset only. No HPO or early stop changes. Benchmark does not establish exact multi-epoch continuation or cross-device equality.

### Local execution (WSL)

```bash
git pull --ff-only
git branch --show-current
git status --short
git ls-tree HEAD scripts/tests/test_corrected_eprop.py scripts/research/rsnn_p3_eprop_probe.py
mkdir -p results/rsnn_performance/p3/eprop
set -o pipefail
(
    git rev-parse HEAD
    git status --short
    git hash-object utils/neuron_models.py utils/train_snn.py utils/classification_metrics.py utils/data_loader.py utils/validate_snn.py scripts/tests/test_corrected_eprop.py
    poetry run python -m pytest scripts/tests/test_corrected_eprop.py scripts/tests/test_eprop_algorithm.py -ra -vv
) 2>&1 | tee /tmp/rsnn_p3_eprop_tests.txt
(
    git rev-parse HEAD
    git status --short
    poetry run python -m pytest scripts/tests -ra -q
) 2>&1 | tee /tmp/rsnn_p3_eprop_full_suite.txt
```

Only after both regression commands pass:
```bash
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_p3_eprop_probe.py --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl --device "$dev" --output "/tmp/rsnn_p3_eprop_${tag}.json"
done
zip -j /tmp/rsnn_p3_eprop.zip /tmp/rsnn_p3_eprop_{tests,full_suite}.txt /tmp/rsnn_p3_eprop_{cpu,cuda}.json
cp --update=none /tmp/rsnn_p3_eprop_{tests,full_suite}.txt /tmp/rsnn_p3_eprop_{cpu,cuda}.json /tmp/rsnn_p3_eprop.zip results/rsnn_performance/p3/eprop/
```

Static review only; no runtime validation performed here. User review/acceptance required before D25/D27. Checkpoint migration D08/D28, D29 deferred continuation, D26/D30/D31 and previous documented caveats remain. No R1 or performance optimization authorization.
