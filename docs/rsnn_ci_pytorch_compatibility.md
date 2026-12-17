# CI01 — PyTorch dependency and clamp-boundary reproducibility

2026-12-17. User approved CI01a–d after merging PR #14. CI02 (a version-independent production clamp) is separately gated; do not modify production or independent mathematical oracles in this PR.

## Evidence and hypothesis

- Merged main `80acfc536fa244bc55b7c9d8ea479c14c7073577` has exactly the approved PR #14 tree `9dd0069f021b72039e70a230eac2cb9b66c87b43`.
- N1 evidence and scope: [N1 closure](rsnn_n1_closure.md); accepted workstation PyTorch 2.13.0+cu130. All 1935 regression records and 36 exact scientific pairs passed.
- [Failed PR health check](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50089846061): PyTorch 2.16.0, Python 3.11.18, NumPy 2.4.6; 1160 passed, 4 failed, 412 CUDA-unavailable skips. [Main push workflow](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50090261832) also failed.
- Four failures: FP32/64 CPU noisy recurrent state/tangent and independent signed-leak state/tangent oracle (synaptic_clamp/drive_grad). Forward values match; gradient discrepancies are large, not tolerance noise.
- Approved lower clamp convention: derivative zero below the lower bound and one at/above it. A diagnostic recalculation using a strict greater-than boundary reproduced the noisy-oracle discrepancy. This suggests a PyTorch 2.16.0 clamp subgradient change; direct version-specific reproduction remains pending.
- CI01a: user ran the minimal CPU clamp probe with PyTorch 2.13.0+cu130 on the validated workstation, both FP32/64. Forward [-0.5,-0.5,-0.25], derivative [0,1,1] for inputs [-0.75,-0.5,-0.25] and lower bound -0.5.

## Approved corrective scope

1. CI01b: isolated CPU diagnostic on the failing PyTorch 2.16.0 release; print both precision results and classify ACCEPTED_GE, STRICT_GT or OTHER_OR_DTYPE_DEPENDENT. The diagnostic reports behavior rather than treating a changed derivative as support. Trigger on its own PR changes or by manual workflow dispatch, not every unrelated PR.
2. CI01c: constrain the existing Health Check dependency installation to torch==2.13.0 (same release as the accepted workstation, not necessarily the same binary build). Record Python and resolved dependencies, run pip check and explicitly assert the accepted FP32/64 clamp derivative before the unchanged full test suite.
3. CI01d: inspect both workflow logs. Require the exact accepted derivative and a passing full regression (current CPU collection expected 1164 passed, 412 CUDA-unavailable skips; investigate any unexplained difference). Do not count CI as CUDA validation. Do not equate release pinning with a complete environment lock; other dependencies remain resolved from the existing requirements and logged. Verify that only CI and documentation changed.
4. CI02: only after review, consider an explicitly defined clamp boundary implementation with exact scientific and resource comparisons, including CUDA, before any production change. No automatic migration to 2.16 or relaxation of tests.

General requirements.txt and pyproject.toml, workstation Poetry environment, production code, existing tests, independent oracles, and frozen R1/P5/N1 pins are unchanged. No local training, performance measurement or change to other branches is authorized. CI01b–d pending workflow execution/review; no automatic merge. The separate research follow-up integration should use the CI-corrected main after acceptance.
