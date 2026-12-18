# S2 functional neuron transitions — validation gate

Approved after PR20 integration: 3d744700818b87180de984a0be6a34cc0b9c9c57, tree fb22e17ae9cb3a870499fb766a99c8dac47758d1. PR20 Health Check 50346224386 passed, merge parents verified. S1 baseline/evidence and all older references retained. No S3/interleaving, no history removal, no projection/softmax shape change, no environment change or performance claim.

## Implementation boundary

Hidden extraction 2dc9dd40fadd5793a2fb7715fadb3b3c8de58bf7: private _step_manual_recurrent in neuron_models.py receives explicit previous membrane and spikes, current projected input, active recurrent weights and private clamp/threshold collectors; returns next membrane and spikes plus current synaptic drive, clamped and unclamped membrane, threshold-relative membrane, pre-update refractory mask. Chosen tuple rather than a state class to avoid new persistent ownership. Existing initialization (including unused synaptic state), counters, connectivity masking and full-history lists stay in wrapper. Dispatch selected once per forward for self.eprop, no grad, exponential and no synapse; original excluded-route body retained verbatim modulo indentation. Direct low-level grad-enabled manual calls and BPTT/linear/synaptic calls remain eager. Configuration is batch-fixed; mutation of layer configuration mid-forward by external hooks is not a supported new contract. Ordinary no-grad manual evaluation uses extracted step but retains all histories. Clamp and threshold append before counter mutation; raw and reset checks deferred in shared wrapper. Existing layer-owned counters, original _realized_spike_threshold and _MembraneClampMin, native dtype conversion, full capacity reset, optional history behavior and failure visibility unchanged by design. No claim of pure side-effect-free step.

Readout extraction 1965cdd9c84f373bf6222cefaf6e61bdbe86ee6c: _step_eprop_readout returns original beta_out * state + projection_t + bias. Initialization, full history append/stack, whole-sequence softmax, batched einsums and handoffs unchanged. Accepted S1 code and all existing tests/probes remain unchanged.

## Validation

Independent scalar hidden oracle records raw/pre-reset/relative/reset/drive, emitted spikes, clamp/refractory masks and per-step counters, including inactive capacity. Dyadic direct fixture covers strict threshold equality, clamp equality/below, nonpositive thresholds, reset and autapses. Independent readout finite sum includes nonzero bias and distinct kappa. Exact pinned-source comparisons observe original and candidate wrapper locals via sys.settrace, compare byte representation and tensor metadata, real seeded CPU Gaussian noise and RNG states, full/partial batch and optional history. Fallback routes explicitly reject private helper use; compare gradients where appropriate. Fault checks compare raw/synaptic/nonfinite threshold, late draw exception, empty/oversized input, prior history identity, counter and RNG state; fail-closed not rollback. Exact network compares actual quantizer and input expansion handoff identities and diagnostics, extended histories and helper call counts. Native replay reuses existing tiny RNG fixture and includes actual optimizer state, forward histories and evaluation capture; trace UUID excluded as non-scientific. A targeted failed-network test injects raw overflow after the input projection gate and checks empty mathematical weight/input handoffs and diagnostics; existing P5 and integrity tests cover native no-optimizer-on-fault. No research experiment; no timing benchmark. Exact tests require baseline exports, regular CI skips those without exports and CUDA cases without CUDA.

Static audit checks allowlist, original fallback and shared wrapper AST, specialized hidden core AST, argument bindings, returned observations, readout expression restoration and compilation. Local runner exports and hashes both historical S1 source and integrated-S1 forward sources, checks qualified Python and CUDA, static-first, focused then full regression, preserves failure logs and JUnit XML. The planned 128 S2 cases plus 2403 accepted S1/earlier cases give 2531 full tests on HomeStation; runner verifies actual count and absence of skips/failures/errors before success. Ordinary CI may skip intentionally, but qualified local validation must not. Numerical acceptance pending user-supplied evidence. No S3 authorization.


## S2 acceptance — 2026-12-18

User explicitly accepted S2 with the documented numerical, environmental and performance limitations. Validated candidate 15c460db583c606157465c08782e1e05386be785, tree 566ee919f97ab27ef030d22db18229a5a118df2a. Baselines: integrated S1 3d744700818b87180de984a0be6a34cc0b9c9c57 / fb22e17ae9cb3a870499fb766a99c8dac47758d1; original S1 eligibility comparison 8399ade0d3d003c6725fddbf8401756081274f1d / 20e2c9d2831f580f8df43f53b3bbaa5e3a94ecf9. Acceptance commit is documentation-only; validated source, tests and runner unchanged. All historical references preserved, no reference promotion.

Evidence: results/rsnn_streaming_s2/validation_20261218T172145Z_pnrmKR.zip (local S2 worktree, uploaded for review; generated results remain ignored). Computed archive SHA256 6545994809bceb25e7e81bcef3de5c605394269c1cc3e5b9062321019136243b. ZIP CRC and all 18 internal SHA256SUMS entries independently verified; external sidecar not supplied. Exit status 0. Evidence identities:

| File | SHA256 |
|---|---|
| baseline_identity.txt | 9406669132ebc0e90baa2100cdebc680678c1959846874f598071afd49af6bfb |
| candidate_identity.txt | 9464b5e3dcaf77375f32fe493d75413f738f4b400c0659760f157e4edfbb4bd0 |
| delta.txt | 8d2e5e7898aecf2ac3a615444d57649ac6ed88558f512e7f98ab282e4e522a9a |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa |
| s1_baseline_identity.txt | d9696178f6a25d54462747f16a609a0d411cc6919969ff2dfec5573a244ba5ea |
| full_count.log | 0545b5b4091ccda058f0d2815ee7ffdefb2fb134755358b77a4ce9491a3b4c2d |
| full_regression.log | e6450a844a361ceeaf9b05e6df5df26511d1dc5d46f3d256f75bdad17662ab43 |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| s2_count.log | dd57a2b22398d2b5ea3554906493ec01cbca7f78862cb410e6bb1ec43cfcd764 |
| s2_focused.log | 146f6e613b16cd7221be0ab3d63f7a4cefebd3a09f176c4bbeae18a63d796068 |
| static.log | f6fe40b2a90b6c1acecc0f5a9e9df56d4086cffea0b8bcbe3558c853699dcf6d |
| baseline_neuron_models.py | 8437403e79933ff63db896a677e2be9bfeb04224dbdfb10b32697beef0785270 |
| baseline_snn.py | e95dd8c701b8c9507dcaad049d7b423cd4539b51c826baa428e84511369ea38e |
| baseline_train_snn.py | e3d9b519bf11a2aa88b4f046a05349a6453fe2311fb373847da235ba8b336244 |
| full_regression.xml | af92253e0b39c561524d1f6341104ab1f869d5b02c52fe9ec28ff37de68fe5bd |
| s2_focused.xml | e0feb0c43827c09ee3d0e2d67f11dee52e141fe55147c105b3f736b29e06c467 |

Baseline Git blobs: neuron_models.py eb69f863221ff937ca9bcbb70b5c350ee37df642; snn.py 8743141870e4cc4dcf7d7314f04dab7455161ab1; original train_snn.py c7ce2319108529041aff9affa52ce57083c924f0. All matched. Static 25/25, focused 128/128 in 13.15 s, full regression 2531/2531 in 139.23 s. JUnit reports independently checked for counts, unique identities and no failures/errors/skips; all 300 accepted S1 cases executed. Focused categories: 16 independent hidden, 64 exact hidden, 4 excluded routes, 24 failure visibility, 4 independent readout, 8 exact network, 4 native/trace replay, 4 rejected handoffs. Existing 20 analysis/report warnings unrelated. Durations incidental, not benchmarks.

Qualified external environment $HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv; Python 3.11.15, torch 2.13.0+cu130, CUDA 13.0, RTX 3070 CC 8.6; pip check passed. Exact equivalence within tested scope only; no universal cross-version/device claim. Full histories retained; intentional RNG/counter/recording effects remain; no performance improvement demonstrated. Ordinary CI may skip CUDA and pinned-source cases; local full evidence remains authoritative. Require PR-specific CI, unchanged source identities and mergeability before merge; preserve implementation branch and evidence. S3 design review only until separate approval.
