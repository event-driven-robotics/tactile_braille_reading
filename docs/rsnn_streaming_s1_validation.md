# S1 eligibility extraction — validation gate

Baseline: PR19 integrated 8399ade0d3d003c6725fddbf8401756081274f1d, tree 20e2c9d2831f580f8df43f53b3bbaa5e3a94ecf9. PR19-specific CI 50300686275 succeeded. S1 authorized after integration. Implementation dc5616f3daec4c5b5c5596f118e43dd69fb73a0e. S0c/S0d contracts remain authoritative. No S2/S3, no production forward or optimizer change, no experiments, no reference promotion.

Private _EpropBatchState stores carried eligibility tensors and target cast; initialization/step/finalize in utils/train_snn.py. Public validation, direct gradient ownership, conditional allocations and chronological arithmetic retained; finalization executes only after successful full loop. Step initially indexes original full histories conditionally. No persistent layer state. No runtime/memory improvement claimed. Source text verified outside extraction unchanged, initialization/loop/finalization identical after indentation normalization.

Validation: new test module uses independent explicit causal products and sums for E, F, R and pre-mask gradient prefixes, and retains existing independent final-gradient oracle. Prescribed direct histories isolate clamp/refractory effects, beta != kappa, nominal != 1, mixed autaptic weights, preexisting gradient, delayed supervision. Exact baseline source is exported with git show, function AST compiled only in isolated test namespace with unchanged helpers; sys.settrace observes baseline loop locals, candidate step wrapper observes private state. Compare byte representation, metadata, direct gradient object identity, all freeze combinations, both modes/dtypes/devices, factorized and receiver-specific cases, Adamax state after direct update, no RNG advance. Standalone early/late fault order and all-frozen short circuit. Exact tests skip in normal CI without explicit baseline source; independent tests do not. Existing native P5 and training regression tests cover same-forward handoffs and optimizer integration. Additional exact native replay reuses the existing small RNG fixture (three epochs, two batches of 4 and 3, 8 timesteps, both modes CPU/CUDA) to compare forward/input hashes, gradient and updated master hashes, selected model, accuracy/loss, named RNG states and full Adamax state dictionaries. The candidate must execute 48 private steps; the original none. This is a regression fixture, not a research training experiment. No scientific experiment or timing campaign.

Runner uses qualified Python explicitly, checks clean source and environment, exports immutable baseline, performs static audit, focused suite then full regression. Fail-fast; archive under ignored results/rsnn_streaming_s1. No installation, no checkout or fetch inside runner. Run only on a separate clean candidate worktree. No execution performed by author. Final numerical acceptance remain review gates; do not merge S1 or start S2/S3 before acceptance.


## S1 acceptance — 2026-12-18

User explicitly accepted S1 after review of HomeStation evidence, with the numerical, environmental and performance limitations below. Validated candidate: afa4cbd04295d90954e2e6890afb7244443b87e6, tree b8b7ea1ce01ad05b470f0830e9716a19d7d10509; baseline and tree as above. The acceptance commit is documentation-only; the validated code/test/runner blobs remain unchanged. No promotion or alteration of R1, P5, N1, RI, CI02 or other historical references.

Evidence: results/rsnn_streaming_s1/validation_20261218T165837Z_WPcacn.zip (retained in local S1 worktree, uploaded for review; do not commit generated results). Computed archive SHA256 fdc7da59f69105a83a93fc4d4af6ab6edbf0bd4e088c14818394335911d63e84. ZIP CRC and all 11 internal SHA256SUMS entries verified; external checksum sidecar not supplied. Exit status 0. Baseline export SHA256 e3d9b519bf11a2aa88b4f046a05349a6453fe2311fb373847da235ba8b336244; expected Git blob c7ce2319108529041aff9affa52ce57083c924f0. Evidence identities:

| File | SHA256 |
|---|---|
| baseline_identity.txt | d9696178f6a25d54462747f16a609a0d411cc6919969ff2dfec5573a244ba5ea |
| candidate_identity.txt | 0f6d4eedff7c0ebd398089fdf267ccfe749ee2d006ade2c4a1cb92f94e4fe2d8 |
| static.log | a6141a940f751ae8c327c7ed9a01e6f04dbada6043cea1c6e19d5f5c53e8fe64 |
| s1_focused.log | fbf1891a88745bf320c948bc3aa719b76aa5d9fb99cb658506a0f406a1557c00 |
| full_regression.log | 7b94919636751a0684586e3b0ea2c02107788cd05a3d8056179284c539aac1f1 |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| delta.txt | 0ddb9bcf3ffe34dbb25001659c28868af53980651c0c37a9a48aeada4b9ec6b7 |
| exit_status.txt | 9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa |

15/15 static checks passed, including AST equivalence of allocation, recurrence and finalization, public signature, validation ordering, unaffected definitions and compilation. Focused 300/300 passed in 25.10 s: 32 independent trace/prefix cases, 256 exact pinned-eager cases, 8 standalone failure cases and 4 exact native replay cases. Full regression 2403/2403 passed in 123.52 s, no skips/failures; 20 warnings from existing analysis/report code (escape sequences, deprecated pandas float_precision, fragmentation). These durations are incidental runner observations, not performance benchmarks. Exact comparisons retain byte representation, dtype/device/shape, gradient identity, optimizer and named RNG state; independent oracle uses its existing tolerances. Qualified external environment $HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv; Python 3.11.15, torch 2.13.0+cu130, CUDA 13.0, RTX 3070 CC 8.6; pip check clean. No dependency or environment modification.

Acceptance is limited to tested configurations, device and environment; not universal cross-version equivalence. Full forward histories remain materialized; no runtime or memory improvement claimed. No private gradient publication, forward interleaving, S2 or later implementation. Ordinary CI without exported pinned source and CUDA intentionally skips corresponding exact/CUDA cases; PR-specific CI still required before merge, and HomeStation evidence is the full local numerical gate. Preserve branch and evidence. S2 design review only until separate authorization.
