# Developer Guide

## Research branch status and reading guide

P3 is closed (33/33 scientific decisions accepted). Start with [P3 closure and evidence index](rsnn_performance_p3_closure.md), [model conventions](rsnn_model_conventions.md), and [P4 reference specification](rsnn_performance_p4_reference.md) and [local pilot execution](rsnn_performance_p4_execution.md). The [roadmap](rsnn_performance_plan.md) and [decision register](rsnn_performance_p3_correction_register.md) provide the chronological record. The final validated implementation is e49821c; P4 is closed and R1 is approved and frozen at e49821c; see [accepted baseline and registry](rsnn_performance_p4_results.md). [P5 plan](rsnn_performance_p5_plan.md): P5 formally closed 2026-12-17, including the accepted cumulative assessment; see [closure and evidence register](rsnn_performance_p5_closure.md) and [post-P5 review](rsnn_post_p5_work_packages.md). Other production changes remain gated. Older work-package descriptions below retain their historical context.

**Current N1 source vocabulary:** [Code naming reference](rsnn_code_naming_reference.md) is the authoritative crosswalk for the statically verified naming changes, including the nine deliberately renamed `grads_batch` keywords (no backward aliases), batch-major forward versus time-major e-prop histories, master versus mathematical weights, pre/post-reset membrane and score/probability distinctions. Existing persisted keys and other public interfaces are retained. The [final validation protocol](rsnn_n1_validation_protocol.md) passed, and N1 was explicitly accepted on 2026-12-17; see [N1 closure](rsnn_n1_closure.md).

This guide captures operational details for contributors maintaining and extending the RSNN training pipeline.

## Primary Entry Points

- Training script: `scripts/braille_reading_rsnn.py`
- Core model/runtime logic:
  - `utils/neuron_models.py`
  - `utils/snn.py`
  - `utils/train_snn.py`
  - `utils/validate_snn.py`
- Tests:
  - `scripts/tests/test_neuron_computation.py`
  - `scripts/tests/test_parser_logic.py`
  - `scripts/tests/test_network_creation.py`

## Environment and Dependencies

Install project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pytest
```

## Training and Evaluation Workflow

Default training:

```bash
python scripts/braille_reading_rsnn.py
```

Common quick run:

```bash
python scripts/braille_reading_rsnn.py --letters A B --epochs 10 --nb_hidden 50
```

Resume training from latest checkpoint in a run folder:

```bash
python scripts/braille_reading_rsnn.py --resume-run-id <run_id>
```

Inference-only evaluation from a resumed run:

```bash
python scripts/braille_reading_rsnn.py --resume-run-id <run_id> --inference-only
```

## Key CLI Parameters

Learning mode:
- `--eprop` (otherwise BPTT)
- `--eprop_mode {frenkel,bellec}`
- Legacy aliases still accepted: `experimental`, `traditional`

Evaluation/stop behavior:
- `--validation` selects models on validation and evaluates the selected model
  on test; test is not evaluated during training
- without `--validation`, test also selects the epoch, so the resulting score
  is a selection-holdout estimate rather than an unbiased test
- `--early_stop_epochs`, `--early_stop_threshold` adaptive early-stop controls

Artifact policy:
- `--save_artifacts_for {all,best,none}`
  - `all`: save per-repetition model/traces
  - `best`: save only globally best repetition model/traces
  - `none`: skip model/traces (metrics still saved)

Trainability controls:
- `--train_rec_ff`
- `--train_rec_rec`
- `--train_out_ff`

Resume/inference:
- `--resume-run-id`
- `--resume-model-name`
- `--inference-only`
- Alias forms also accepted:
  - `--resume-training`, `--resume_training`
  - `--inference_only`

Input/encoding controls:
- `--mechanoreceptor_encoding`
- `--threshold`
- `--time_bin_size`
- `--selected_channels`

## Output Layout

Each run creates independent artifact folders. Automatic run IDs use
`YYYYMMDD_HHMMSS_ffffff_PID` (microseconds and process ID) via the shared
`utils.run_ids.create_run_directories` helper. It creates parent folders safely
when processes start concurrently and rejects an existing automatic results
folder. Explicit NNI trial IDs and existing resume IDs are unchanged.
- `results/<run_id>/`
- `models/<run_id>/`
- `figures/<run_id>/`
- `logs/<run_id>/`

Important artifacts:
- Per-repetition metrics:
  - `results/<run_id>/braille_reading_rsnn_*_rep_*.npz`
- Trace artifacts (when enabled):
  - `results/<run_id>/best_model_traces_*_rep_*.npz`
  - Includes `record_mode` metadata and train/test spike traces.

## Testing

Run full test suite:

```bash
python -m pytest scripts/tests -ra -vv
```

Run smoke subset only:

```bash
python -m pytest scripts/tests -m smoke -q
```

## CI Health Check

Workflow: `.github/workflows/health-check.yml`

The full CPU suite runs once on Python 3.11 (the declared minimum Python
version), on pull requests and pushes to main. It includes all smoke tests;
use the smoke marker locally for quick checks. NNI reporting tests inject a
mock reporter, so no NNI installation, service, dataset or GPU is required.
Integration tests use small deterministic synthetic datasets to exercise real
optimizer updates, checkpoint saving/loading, quantized forward and export paths,
stratified splitting and validation-only model selection. Use branch protection
on the full job if desired.


### Training hyperparameter HPO

The launcher `scripts/nni_training_param_optimization.py` and trial module
`utils/nni_training_param_optimization_backbone.py` reuse the existing
`run_training` pipeline. An explicit split seed controls stratified sample
membership; separate repetition seeds reset training randomness before each
repetition. Controlled HPO calls require validation, fail on incomplete
repetitions and detect non-finite loss, gradient and weights. The legacy
encoding HPO scalar (maximum validation over repetitions) is unchanged;
the new trial aggregates the completed repetition callback metrics using
their mean validation selection accuracy. Test diagnostics are local only.
The optional NNI service is mocked in unit tests; verify actual scheduling
and manager compatibility on the workstation with `--quick`.

## Research branch data contract (P3 candidate)

See [data contract and validation protocol](rsnn_performance_p3_data_contract.md). Versioned event files use zero-based physical taxel IDs and trial-relative seconds. Use `--encoded-data-path PATH` to select an encoded file explicitly and `--split-seed 42` for a reproducible split. Unversioned row formats other than the exact audited file require `--source-channel-base 0` (or 1 for proven historical one-based data) and `--source-schema-provenance 'producer and revision evidence'`. Do not guess the base. New producers use versioned output names and refuse overwrites. Realized mapping/split/provenance is in `data_manifest_rep_*.json`. The D18–D24 candidate originally blocked checkpoint import until D28; the D08/D28/D29 candidate below restores only verified selected-model persistence. D23 delayed output remains a separate correction.

## Research branch stochastic reproducibility (P3 D05–D07 candidate)

See [RNG contract and validation protocol](rsnn_performance_p3_rng_protocol.md). Copies preserve model noise and trainability without RNG or gradient history. `--evaluation-noise configured` is the default; `--evaluation-noise disabled` explicitly evaluates at nominal threshold without altering training noise. `--evaluation-seed N` requests a new purpose-specific replay. The recorded `rng_run_seed` can be passed as `--seed` to replay the run's seed schedule; explicit split seeds stay fixed, otherwise a separate per-repetition split seed is derived. Per-repetition `rng_manifest_rep_*.json` records final training generator states and evaluation seeds, not exact continuation or selected-epoch RNG. Low-level programmatic calls can use `RNGStreams` and `rng_scope`; outside that scope they retain the historical caller-managed global initialization/noise convention. D28 checkpoint import gate and D31 same-realization capture remain open. No HPO or early-stopping policy change.

## Research branch e-prop mathematical contract (P3 D12–D17/D23 candidate)

See [the mathematical correction protocol](rsnn_performance_p3_eprop_protocol.md). E-prop training disables autograd, uses the actual pre-clamp gate and realized threshold history, and allocates eligibility only for trainable matrices. Bellec filters local eligibility; Frenkel does not. Soft reset without a clamp permits factorized presynaptic traces; hard reset or a configured clamp requires extended reset/clamp-aware traces. The monitoring loss and gradient sum/multipliers are preserved. Linear and synaptic e-prop learning remain unsupported. `--eprop-delayed-output K` selects the last K simulation steps for both learning and classification while retaining full histories (None/0 means full trial). BPTT defaults to full trial and retains explicit programmatic delayed_output; e-prop-specific CLI option is rejected for BPTT. Direct grads_batch with clamp/noise requires exact same-forward histories. Validation pending local tests; no R1 yet.

## Research branch precision and numerical integrity (P3 D25/D27 candidate)

See [D25/D27 protocol](rsnn_performance_p3_integrity_protocol.md). FP32 is default; explicit FP64 remains supported. Native FP16/BF16 training and model inference, autocast and contradictory configured tensor dtypes are rejected. Numerical checks are mandatory even with legacy strict_training disabled. All master matrices, including frozen/masked, must be finite; check complete finite histories, losses, scores, gradients, Adamax state and sample coverage. Failed repetitions abort and write `failed_rep_*.json` (zero-based) after directory allocation for data/training/evaluation/requested trace faults. Prior diagnostic files are not rolled back; monitor failure status takes precedence. Undefined diagnostics remain explicitly unavailable. Quantizer/optimizer/TF32 policies unchanged. Accepted 2026-12-15: 312 dedicated / 1165 full tests passed; exact matched scientific comparisons, documented FP32/64 sensitivity and performance overhead. D25/D27 accepted; D08/D28/D29 subsequently accepted below.


## Research branch selected-model persistence (P3 D08/D28/D29 candidate)

See [safe persistence and validation protocol](rsnn_performance_p3_checkpoint_protocol.md). The new best_model_*.pt stores independent FP32/64 CPU master tensors and canonical scientific/data/split metadata, never Python layers. Restricted weights-only import; selected repetition and same source split validated before restore/warm start. Multiple checkpoints require explicit filename. Resume means fresh optimizer/RNG warm start or model-only inference; exact continuation deferred. Old object pickles blocked except separate explicitly trusted, provenance-checked narrow migration. Model/weight/run metadata publication is exclusive; required persistence errors abort with failure marker where storage permits. Accepted 2026-12-16: 89 dedicated, 8 integration and 1254 full regression tests passed; both production entrypoints passed CPU/CUDA probes. 28/31 P3 decisions accepted with protocol caveats.


## Research branch connectivity and monitoring (P3 D26/D30/D31 accepted)

See [final P3 protocol](rsnn_performance_p3_monitoring_protocol.md). Versioned master/Q/active/mask export, off-diagonal recurrent telemetry (legacy fields retained); sample-weighted epoch batch-objective reporting and pre-update quantized debug projection. Aligned diagnostic traces (separate named realization from summary test metric) include scores, actual spikes or typed probabilities, realized thresholds and refractory masks; best-repetition seed/map identity preserved. Circuit output refuses probability readout and consumes active matrices/masks. Legacy trace relabeling is explicit and not same-forward certification. No clock/address protocol or learning/HPO/early-stop change. Validation runner writes evidence directly into permanent local results, including failed attempts. D26/D30/D31 accepted 2026-12-16 after 107 dedicated, 1361 full, eight exact matched and eight production checks.


## Optional autapses and LIF ordering (D32/D33)

See [model conventions](rsnn_model_conventions.md) for exact equations and references. D26/D30/D31 local validation completed at fe6265f (107/1361 tests, all matched and production probes passed), accepted 2026-12-16. D32 default-off BooleanOptionalAction `--allow-autapses` / `--no-allow-autapses` is available in both entrypoints. With enabled autapses, use the extended receiver-specific local e-prop Jacobian including quantized self-weight and previous surrogate; original no-autapse factorization preserved. v1 checkpoints only restore disabled topology; v2 includes explicit flag. Connectivity, trace and telemetry follow actual topology. D33 retains existing equations. Validation command: `bash scripts/research/run_rsnn_p3_autapse_validation.sh`. Evidence is permanent under results/rsnn_performance/p3/autapses. D32 accepted after 275 dedicated and 1636 full tests, eight exact default-off matched comparisons and sixteen production probes. D33 approved unchanged. No R1 yet.


## P4 local reference pilot

Run `bash scripts/research/run_rsnn_p4_reference_validation.sh --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl` from the research branch. See [execution protocol](rsnn_performance_p4_execution.md) for staged/device/case selection, exact-first gates, three-repeat initial W2 budget and selective follow-up. Scientific source e49821c must be unchanged. All evidence, including failures, stays in unique local results/rsnn_performance/p4/reference/run_* directories; no real held-out access or new production implementation. Pilot accepted and R1 frozen; use the [P5 plan](rsnn_performance_p5_plan.md) for subsequent gated work. No new benchmarks authorized in closure.


## P5.0 memory attribution

Run `bash scripts/research/run_rsnn_p5_memory_validation.sh --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl` on the research branch; see [protocol](rsnn_performance_p5_memory_protocol.md). Eight single-batch CUDA updates; distinct whole-run controls and phase diagnostics. No production change. Preserve new evidence under results/rsnn_performance/p5/memory/ and review before P5a.


## P5a and future streaming e-prop

P5.0 resolved the memory attribution question; see [accepted results](rsnn_performance_p5_memory_protocol.md). P5a changes only both refractory helper implementations, preserving integer state semantics. Run `bash scripts/research/run_rsnn_p5a_refractory_validation.sh --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl`; [protocol](rsnn_performance_p5a_protocol.md) explains independent R1 processes, exact-first W1 gate, selective paired W2 and conditional full suite. Permanent evidence under results/rsnn_performance/p5/p5a_refractory/. No acceptance before evidence review. [Streaming e-prop research](rsnn_streaming_eprop_research.md) documents a separately gated causal, current-state-only computation opportunity, not per-timestep optimizer updates. No streaming implementation.


## P5c current gate

P5b latest CPU confirmation and 1717 full tests passed; earlier inconclusive CPU timings remain documented in the [evidence audit](rsnn_performance_p5ab_evidence_audit.md). P5c shares the receiver-specific coefficient per timestep without changing local eligibility arithmetic. See [P5c protocol](rsnn_performance_p5c_protocol.md) and run `bash scripts/research/run_rsnn_p5c_jacobian_validation.sh --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl`. Preserve permanent evidence, review screen before confirmation or P5d.


P5c closure: bounded CPU confirmation passed (0.10% paired reduction, stable ranges), 1717/1717 tests, exact raw replay. Retain as simplification, not acceleration; original inconclusive CUDA screen preserved. [Final evidence](rsnn_performance_p5c_protocol.md). No repeat runs needed. P5d design review only pending approval.


## P5d current gate

P5d is authorized and implemented, validation pending. Ordinary no-history paths no longer stack unused synaptic histories, with equivalent final finite checks; requested histories and BPTT dependencies preserved. Run `bash scripts/research/run_rsnn_p5d_history_validation.sh --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl`. See [P5d protocol](rsnn_performance_p5d_protocol.md) for fault injection, independent R1/P5c/P5d comparisons, paired memory criteria and permanent evidence. No P5e until review and approval.


P5d final gate: user approved retention for demonstrated local hidden-layer memory savings (19.81%, 36.78 MiB), without claiming a whole-training peak improvement or CPU timing non-regression. Execute `bash scripts/research/run_rsnn_p5d_final_regression.sh` (no dataset or timing arguments). Requires unchanged pinned sources, retained original screen and phase reports, CUDA, and 1833 passing tests. [Protocol](rsnn_performance_p5d_protocol.md). No more P5d timing or diagnostic runs; P5e implementation separately gated.


P5d closure: 1833/1833 distinct tests passed, zero failures/errors/skips, pinned evidence preflight and clean checkout verified. Accepted for 19.81% measured local hidden-phase allocated peak reduction; original whole-training NO_CLEAR_BENEFIT and CPU timing non-regression unverified by approved omission. [Final evidence](rsnn_performance_p5d_protocol.md). No further P5d runs. P5e implementation separately gated.


## P5e.1 current gate

Run `bash scripts/research/run_rsnn_p5e1_weight_validation.sh --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl`. See [P5e.1 protocol](rsnn_performance_p5e1_protocol.md). Verify 50 targeted tests, 56 exact synthetic pair comparisons, one real captured pair, conditional full 1883 tests. No timing campaign, persistent cache, expanded-input change or R1 promotion. Review archive before acceptance.


## P5e.2 current gate

Run `bash scripts/research/run_rsnn_p5e2_input_validation.sh --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl`. See [P5e.2 protocol](rsnn_performance_p5e2_protocol.md). 52 targeted tests, 40 exact synthetic pairs, two same-epoch CUDA Frenkel batches per revision with two copies; review before full regression or further runs. No new timing campaign or general memory benefit claim. Preserve prior evidence and R1.


P5e.2 final gate: `bash scripts/research/run_rsnn_p5e2_final_validation.sh --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl`. Requires original reviewed diagnostic ZIP, exact final replay, at least 5% clean allocated-peak reduction and conditional 1935/1935 full regression. [Protocol](rsnn_performance_p5e2_protocol.md). No automatic repeat or extra timing campaign; review archive before formal closure.


P5e.2 closure: 1935/1935 distinct tests passed, zero failures/errors/skips; clean final replay exactly matches both historical diagnostic arms; 19.276% (44.320 MiB) allocated-peak reduction for tested B64/two-copy CUDA Frenkel. [Final evidence](rsnn_performance_p5e2_protocol.md). No further individual P5e.2 runs or general timing claim. Cumulative P5 comparison separately gated.


## Cumulative P5 assessment — approved 2026-12-16

See the [fixed cumulative protocol](rsnn_performance_p5_cumulative_protocol.md). 28 exact short pairs, 10 exact real capture pairs before clean measurements, 24 timing pairs, two clean two-copy CUDA e-prop memory pairs. 144 training executions / 264 updates, conditional W0 only. R1 frozen; no automatic extensions or acceptance. Local results pending.


## Formal cumulative P5 closure — 2026-12-17

User accepted the cumulative assessment with all documented caveats. [Evidence register](rsnn_performance_p5_closure.md) and [post-P5 review](rsnn_post_p5_work_packages.md). 144 executions, 264 updates, 72 exact matched pairs, 1935 verified regression records; scoped CUDA BPTT and two-copy CUDA e-prop memory improvements. No additional experiments or P6 implementation; R1 and P5 pins unchanged. Historical status descriptions above are retained as chronological records.


## Research follow-up instrumentation (PR #16, integration pending acceptance)

The [integration tracker](rsnn_research_integration_plan.md) governs scope,
source pins, exact acceptance and CI. The [metrics reference](RSNN_METRICS.md),
[research guide](RSNN_RESEARCH_GUIDE.md), [gradient contract](gradient_diagnostics.md),
[sample schema v2](validation_sample_schema.md) and [aggregate export v1](research_export_schema.md)
describe the additive interfaces. Preserve main's accepted numerical checks,
N1 terminology, same-forward tensor reuse and RNG purpose isolation.

- BPTT gradient sampling observes weighted component gradients on actual
  trainable masters around the unchanged backward, then releases the detached
  components before the optimizer. Frozen families are missing, disconnected
  terms zero, undefined cosines missing. Disabled by default.
- Validation sample capture carries actual encoded row IDs with the existing
  validation batches; no input changes, extra forward, test exposure or tie
  draws. Keep aggregate matrix strides/reductions unchanged. Strict v2 identity
  is dataset + preprocessing + split + encoded row. Never reinterpret v1.
- Epoch producer v5 records sample-weighted actual batch-objective means;
  archive v1 is a separate format. Historical v4 aggregation is not silently
  converted. Exact coverage is not successful finalization; failed markers
  dominate. BPTT full-window scores alone support total emitted spike estimates.
- CI01 pins PyTorch 2.13.0 and requires the accepted clamp derivative at
  equality. No CI02 change, upgrade, new HPO search or live stopping policy.
- Focused tests: test_gradient_telemetry.py, test_validation_samples.py,
  test_training_integration.py, test_nni_training_hpo.py, monitor/controlled
  runner/benchmark and offline analyzer suites. CPU CI is not CUDA acceptance.
