# N1 final exact-first validation proposal

2026-12-17. All naming decisions and the final C batch are statically verified (see [living inventory](rsnn_n1a_semantic_naming_audit.md)). Runtime acceptance is pending. Reference: accepted P5 production `bf71ca9397a97c00e30552bf85658324b04344da`. Candidate: static-verified checkpoint `802c237bcb6ebb146d28eb0417038035d4bf228b`. Frozen R1 unchanged. This harness is new; no historical probe, test expectation, production code, dependency or reference was modified.

## Fixed scope and budget

- Four learning modes (linear and exponential BPTT, Bellec, Frenkel), CPU and CUDA separately, FP32 and FP64.
- Per device: all 14 historical P4 W1 synthetic cases plus four selected P5e.2 copy-aware cases (Bellec 2 copies, Frenkel 4, exponential BPTT 2, linear BPTT 4). Includes partial batches, quantized/unquantized weights, clamp, noise, reset, synaptic filtering, autapses, frozen families and extended/non-extended histories in the existing case definitions.
- 18 configurations/device, 36 exact P5/N1 pairs, 72 native training executions, 216 optimizer updates; one fresh 1935-test suite only after exact capture gate.
- No timing campaign, clean memory measurement, real-data or held-out evaluation, automatic retry or extension. Historical capture helpers may record incidental timings and memory; these are not performance evidence. Existing mathematical oracle tests retain their scopes and tolerances.

Independent git exports verified against tracked blob identities, explicitly shared unmodified historical capture helpers, separate fresh processes per revision/device, identical configurations/input hashes and environment. Exact comparisons of captured batches, forward histories, realized thresholds/masks, RNG, losses/scores, gradients, masters, effective weights, optimizer state and final scientific records using the existing P5 exact comparator. It does not independently materialize every internal eligibility array; the full regression includes existing mathematical tests. No cross-device exactness, convergence, exhaustive configuration or performance claim. The old full regression cannot be reused after production renames and explicit E27 keyword migration.

## Local command

```bash
cd ~/code/tactile_braille_reading
git fetch origin research/rsnn-performance
test "$(git branch --show-current)" = research/rsnn-performance
git merge --ff-only origin/research/rsnn-performance
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
poetry run python -c 'from pathlib import Path; p=Path("scripts/research/rsnn_n1_validation.py"); compile(p.read_bytes(), str(p), "exec")'
poetry run python scripts/research/rsnn_n1_validation.py
```

Use a clean checkout and the accepted Poetry lock. CUDA is mandatory; no fallback. Evidence is written under results/rsnn_performance/n1/run_* and archived with a SHA256 sidecar, including failed attempts. Expected final status COMPLETE / READY_FOR_REVIEW, exact gate PASS, 36/36 pairs, 72 executions, 216 updates, 1935 distinct tests with zero failures/errors/skips, unchanged source and stable environment. Review the ZIP before N1 acceptance. No automatic R1 or P5 promotion, merge, P6 or streaming implementation. Runner prepared, not executed.


## Executed and accepted — 2026-12-17

The above fixed protocol was executed at 13452c778aa00cd35f93835ac54238bbb5dddf74; final status COMPLETE, READY_FOR_REVIEW, exit 0. Independent evidence inspection confirmed 36 exact pairs, 72 executions, 216 updates and 1935 distinct tests with no failures, errors or skips. User explicitly approved N1. See [closure and evidence](rsnn_n1_closure.md). The earlier command is retained for reproducing the original pinned checkout; it is not an instruction to rerun from a later documentation-only head (the historical harness deliberately rejects such differences).
