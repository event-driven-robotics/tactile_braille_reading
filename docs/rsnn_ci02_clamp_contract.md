# CI02 — explicit membrane-clamp boundary contract

2026-12-18: user approved CI02a–d subject to completing the pinned-tree caller inventory, isolated branch and documentation, and preparation of CI02e primitive comparisons. No production change, dependency change, training, timing campaign, full regression, or merge authorized. Select an implementation only after independent evidence review and separate approval.

## Authority and source identities

- Unified main / immediate comparison predecessor: `8625e93571400c11997c74fce067e4779760f0e3`, tree `022b0e09e2c47ba34f37f0233175fdbef4c36f52`.
- RI closure `5299da9356eb023b99f32b5f8bf3cfbea2fceae9` has the same tree; post-merge CI 50257820637 passed.
- R1 `e49821cb75b5a862a5d229a7efc80fb40e5a36eb`, P5 `bf71ca9397a97c00e30552bf85658324b04344da`, N1 `802c237bcb6ebb146d28eb0417038035d4bf228b` remain immutable.
- [CI01](rsnn_ci_pytorch_compatibility.md), [model conventions](rsnn_model_conventions.md), [RI closure](rsnn_research_integration_closure.md). Existing parallel design backlog at `8e7dcfb3ac82b49f7c073bcbee76b850a784dc94` is context, not a new reference. Coordinate with streaming/P6 before changing shared code.
- [Original diagnostic job](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50092534931/job/154442291249) independently inspected: torch 2.16.0+cu132 CPU FP32/64 forward [-0.5,-0.5,-0.25], gradient [0,0,1]. Accepted 2.13.0 convention [0,1,1]. Do not upgrade or remove CI01 pin.

## CI02a — caller inventory

Pinned-source direct inspection:
- `utils/neuron_models.py` blob afada64b39dc21b54f20c96fa57a66b6a5e042c1: feedforward compute_activity 577–579, recurrent compute_activity 1006–1008 native clamp_min; recurrent 1003–1004 explicit detached inclusive gate, 1077–1079 history. Both check raw pre-clamp, threshold-relative and reset state finiteness. Lower bound None bypasses clamp. Preserve all checks.
- `utils/snn.py` blob 8743141870e4cc4dcf7d7314f04dab7455161ab1: 199–203 hidden forward; 214–231 manual e-prop nonspiking readout (no clamp); 234–238 BPTT spiking readout, including return_syn paths.
- `utils/train_snn.py` blob c7ce2319108529041aff9affa52ce57083c924f0: 911 forward, 972 same-forward gate handoff; 1388–1391 gate validation; 1459–1461 entire local recurrence gated; 1604 copy resets diagnostic histories. Manual gradients are no-grad. No change planned.
- `utils/validate_snn.py` 112,653 calls run_snn; `utils/rsnn_integrity.py` 61–64 checks finite configured lower bound; `utils/rsnn_checkpoint.py` 129 persists lower bound. CLI and NNI entrypoints expose optional float lower_bound. Metrics records configuration; gradient telemetry cosine clipping is unrelated; validation sample producer consumes same-forward outputs.
- Exclude signed saturating linear leak (D09, zero derivative at dead-zone equality), quantizer clipping, manual triangular support, telemetry cosine clipping, legacy research probes, native CI01 diagnostic and independent oracles. No blanket clamp replacement.
- Independent oracles: test_noisy_neuron_dynamics.py 74–76 uses NumPy maximum and >=; test_saturating_linear_decay.py checks independent state/tangent; test_corrected_eprop.py equality gate and test_rsnn_autapses.py finite-sum local gradients; test_rsnn_integrity.py fail-closed paths.

Inventory limitation: indexed code search returned earlier CI01 pin, not unified main. Exact full-tree grep must be captured from the immutable Git object on HomeStation (the standalone CI02e probe records all tracked matching text and Python caller references, with no external data access). Review and classify returned inventory before declaring CI02a closed or implementing production. Direct source anchors above are verified at unified main. Static grep is not an exhaustive dynamic call graph.

## CI02b — mathematical and numerical contract

For finite drive a and fixed scalar lower bound L, v=max(a,L). Select derivative 0 for a<L and 1 for a>=L. Equality is a convention, not a classical derivative. For arbitrary upstream gradient h, return zero below, h at/above; do not multiply a masked nonfinite gradient by zero. No gradient with respect to L, which is a configuration scalar. E-prop gate remains exactly the same-forward inclusive comparison, including the direct presynaptic term. No reset, leak, spike, eligibility, optimizer, RNG, telemetry, schema or data changes.

Preserve device, dtype, shape, layout compatibility, native scalar conversion, signed-zero bit patterns and nonfinite failure behavior. NaN input and nonfinite upstream values are diagnostic cases, not supported scientific training values; record native behavior and any divergence, and retain model integrity rejection. No post-hoc tolerance or normalization. Signed zero in incoming gradients is also checked; zero sign differences must be reviewed, not silently waived.

## CI02c — primitive alternatives, no selection yet

1. Native torch.clamp_min: accepted-release control, not a solution.
2. torch.where(a < L, L, a): explicit inclusive gradient and NaN-preserving forward; potential forward/mask kernel overhead and signed-zero/scalar-conversion differences. For NaN input the comparison is false, so its gradient path differs from an inclusive >= gate; invalid inputs must still fail closed.
3. Custom autograd: native clamp_min forward, save input and scalar L, backward torch.where(a >= L, h, 0). Compare native behavior, including invalid cases; potential custom-autograd/compiler and saved-tensor overhead.
4. Conditional no-grad refinement of (2): native forward if reverse-mode grad disabled or input does not require grad; explicit where otherwise. Branch inside loop may affect compile and overhead. Forward-mode AD and transforms are not certified by this predicate; no general AD/compile compatibility claim. Retain as experiment only.
5. Reject detached arithmetic straight-through shortcut: incorrect below-bound derivative and extra floating-point arithmetic.

No resource measurements at this stage. Compare exact outputs before choosing a candidate; if none pass, investigate rather than changing the contract.

## CI02d/e — prospective staged validation

- V0/CI02e: standalone primitive-only probe, no project model imports or data. CPU/CUDA, FP32/64, negative/positive/zero and rounded bounds, adjacent representables, mixed signed upstream gradients, signed zeros, nonfinite drive/upstream, contiguous/noncontiguous, reverse-grad/no-grad/non-requires-grad/inference. Independent scalar oracle and native bit-pattern comparison, including NaN classification rather than assuming payload equality. Record candidate discrepancies rather than stopping at first mismatch; accepted native finite contract must pass. Report each case and raw bits. Invalid cases are diagnostic, not permission to accept changed failure behavior. No benchmarking.
- V1: existing targeted independent oracles, unchanged; separately authorize after primitive review.
- V2: prospective ceiling 16 configurations/device (6 linear BPTT, 6 exponential BPTT, 2 Bellec, 2 Frenkel), 32 matched pairs, 64 executions, up to 192 updates; exact scientific captures incl. actual boundary events, weights, gradients, optimizer, RNG, selection and observational diagnostics. Final matrix separately approved.
- V3: separately approved bounded resource comparisons only after exactness, CPU/CUDA BPTT and CUDA manual modes, full-duration synthetic workload, three paired measured repeats initially; no general performance claim.
- V4: isolated cross-version targeted primitive and relevant oracle checks on 2.16.0, native diagnostic remains control; no shared environment change, no general release certification.
- V5: final local regression once after earlier gates, retain 2051 baseline nodeids, zero failures/errors/skips, ordinary CI, independent evidence review and explicit scientific acceptance; merge separately authorized.

HomeStation interpreter: external qualified .venv under ~/.local/share/rsnn-envs/integration-ri-qualified, Python 3.11.15, torch 2.13.0+cu130. Manifest digests: pyproject 4a82d5d6157c9f1887676e61a3491f0d9b8034eae3c6298802ce80358f774ffc; lock c218f70f0589378f769c8d401ec74822c843e652c8bef595c4226741e6041328; freeze a916eb51a49d72e96d79791bb0ea73249e56ed0ecb0daee17cf744097f22b26d. Verify live freeze and pip check, record provenance, no upgrades. Separate worktree, preserve original checkout. Store unique local evidence archives/checksums; do not commit raw evidence.

## Status

CI02a–d assessment approved with exact inventory review outstanding. CI02e preparation authorized, execution/evidence pending. CI02f production implementation, CI02g resource assessment, CI02h cross-version verification, CI02i final regression/closure all separately gated. No scientific acceptance implied.

## CI02e evidence review — 2026-12-18 (awaiting user acceptance)

Original archive: `results/rsnn_ci02/primitive/run_20261218_100745_Xf7iAF.zip`, SHA256 `1b7ac7bfdbc214883eb3727b9ab74f374ee9a54e23c3e83c35e98781ed80959f`. Independently reopened, CRC clean, exit 0, COMPLETE_READY_FOR_REVIEW. Clean probe HEAD `9df49059394a33b0ebeae4ba016e1d7d87470390`; recorded probe SHA256 `565f7c63ab54963dd651ed79429c768f77ba1716a5d98b4de7d341afa7bff2ab`. Raw report SHA256 `661990df93b52cb1bcd4b5cd0b4c5a54b8dd6ef12fef9dc6f258c9fd1913ff8e`. All three manifests and independently hashed live freeze match qualified identity; pip check clean; native CPU control ACCEPTED_GE. Preserve original archive; do not overwrite.

Pinned inventory: 762 matching lines in 131 tracked files, SHA256 `b2cea23c9c352cbdc4c8b0d3761162d3aec7eb07dc81da877762c0dea7af45df`. Reconstructed Git tree hash independently from all 326 recorded tracked leaf entries: exact baseline tree 022b0e09. Review confirms two production native clamp_min sites; other direct hits are CI01 native control and historical rsnn_dynamics_probe.py (191,199), which patches torch.clamp_min to capture pre-clamp values. Retaining native forward keeps that observation mechanism structurally available; test its relevant consumers before making a compatibility claim. Other matches are callers/config, metrics, historical docs/research, tests, notebooks and separate Slayer delay clamps. No other identified production membrane-clamp operation; scoped static inventory, not exhaustive dynamic analysis. CI02a inventory condition satisfied for proposed two-site scope.

432 distinct configurations verified against full Cartesian matrix (192 finite, 192 invalid-drive, 48 invalid-upstream); 1728 alternative evaluations, no errors or graph-status discrepancies. Raw comparison counts independently recomputed; no recorded output/gradient stride mismatch. All finite mathematical values and finite gradients numerically match independent scalar oracle.

| Alternative | Finite forward vs native | Finite gradient vs native | Diagnostic forward vs native | Diagnostic gradient vs native |
|---|---:|---:|---:|---:|
| Native | 0 | 0 | 0 | 0 |
| Conditional | 16 | 0 | 20 | 48 |
| Custom autograd | 0 | 0 | 0 | 0 |
| Refined conditional | 4 | 0 | 8 | 48 |

Counts are discrepant configurations, not elements; categories may overlap. Custom matches all recorded forward and gradient bits, including observed NaN payloads, and strides. Finite forward differences for conditional/refined are exclusively CUDA +0.0 bound with input -0.0 (both precisions/layouts); native yields +0.0, conditional retains -0.0. Native/custom differ from scalar oracle in 16 finite forward configurations only by signed-zero bits; oracle is a mathematical value oracle with proposed equality sign, not an accepted bit oracle. Preserve both records, do not edit expectations or waive native exactness. Diagnostic forward differences also signed zero. Conditional/refined NaN-input gradient is 2 instead of native/custom 0 in all 48 gradient-tracked invalid-drive cases; NaN forward still propagates. Nonfinite upstream cases do not show gradient discrepancies. No production failure behavior newly certified.

Recommendation for user decision: reject both conditional prototypes under existing exact-preservation gate; select tested custom autograd native-forward/inclusive-backward design for CI02f, only after explicit approval. Keep native forward for manual/no-grad paths under consideration; any bypass must be verified, not assumed, and is not the previously tested conditional refinement. Save original input and scalar bound, backward selection via where(input >= bound, grad, 0), preserve dtype/device and integrity checks. No change to e-prop inclusive gate, CI01 diagnostic/pin or independent oracles. No claim of general AD transform, compilation, cross-version forward or resource compatibility. Cross-version targeted verification and resource measurements remain necessary; signed-zero finding is device/bound-specific, not universal native semantics. Existing V1/V2 proposal requires explicit authorization and final case matrix. No production edits or tests run during evidence review. CI02e evidence technically ready for acceptance; CI02f remains unapproved.
