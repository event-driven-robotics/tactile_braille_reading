# Research follow-up exact-first acceptance protocol (RI, Batch C)

Status: proposed runner, not scientific acceptance. Run only on a clean, CI-reviewed
integration candidate and with workstation operator approval. Base is
`bb3f1d4dc67944a10761acd9b858e237a98a2367` (CI01-corrected main, same accepted
scientific code as PR #14); historical research source is
`19981c385272f195758cd03a7fcde4805242720d`. R1/P5/N1 remain frozen.
This new harness reuses the accepted P4/P5/N1 synthetic capture helpers without
modifying them; original historical evidence is not replaced. PyTorch 2.13.0 and
the accepted FP32/64 clamp probe are required. No CI02, timing campaign, real
training data, held-out evaluation, HPO, stopping experiment or silent fallback.

## Prospective case matrix and execution budget

Run the 18 N1 fixture definitions on CPU and CUDA separately with expected-accuracy
selection and an independently seeded seven-example synthetic validation split
(partial last validation batch). All retain the original optimization fixture
configuration, including precision, noise, reset, clamp, recurrence, quantization,
frozen families, autapses, delayed supervision, extended histories and copies.
The accepted optimizer capture uses a forbidden-test sentinel. Validation scores,
histories, targets, thresholds, masks, realized RNG and selection are captured
from their actual existing forward, not an extra forward. All per-device pairs
are exact; no cross-device equivalence claim.

| Comparison | Per device | Total pairs |
|---|---:|---:|
| main vs candidate with both research flags off (all 18) | 18 | 36 |
| sample on vs candidate off | 8 | 16 |
| gradient on vs candidate off (BPTT only) | 4 | 8 |
| combined on vs candidate off (BPTT only) | 2 | 4 |

Sample cases: linear_binary_filtered (FP32), bptt_linear_float64,
exponential_unquantized_filtered (FP32), bptt_exponential_float64,
bellec_float32, bellec_c2 (FP64), frenkel_float32, frenkel_c4 (FP64).
Gradient uses the four BPTT cases. Combined uses bptt_linear_float64 and
exponential_unquantized_filtered. Combined sample journals must also match
the corresponding sample-only records exactly; this reuses existing captures.
Interval 3 samples the first/final and multiples, including skipped epoch 2
in three-epoch cases. The candidate-off captures are reused: **64 matched
pairs, 100 native short training executions, 300 optimizer updates**, below
the original 128-execution ceiling. The full pytest suite includes two tiny
CPU harness smoke pairs (unit/regression tests, not additional acceptance
matrix pairs). No repeated timing or extension on failure.

Compare the historical accepted capture fields (initial masters and RNG,
actual batch tensors/labels, forward histories, realized thresholds/masks,
scores/losses, actual gradients, master/effective weights, optimizer state,
final/selected masters, RNG and scientific histories) plus validation
forward histories, scores, expected correctness, metrics and selection.
The historical capture does not independently materialize every internal
eligibility array or mathematical weight intermediate; unchanged protected
source and the existing independent oracle suite complement that scope.
Timing and memory fields are incidental evidence, not performance conclusions.

New gradient-only scalar histories are excluded from the exact old-field
comparator, then validated independently against actual first-batch gradients,
cadence, missingness, finite norms, cosine ranges and zero disconnected
penalties. Component residual bound is prospectively
1e-10 + 1e-8 * sum(component norms) for FP64 and
1e-6 + 1e-4 * sum(component norms) for FP32, solely for diagnostic arithmetic
from distinct backward traversals. Reported total norm is checked against
the actual stored gradient at 1e-12 relative/absolute. Actual gradients,
updates, weights and all scientific comparator fields remain exact. The
sample journal is checked for exact score/target/expected correctness from
the same validation batches, source membership and schema/window/score kind;
aggregate selection is exact. Existing focused tests check remaining export,
NLL, margin, frozen/disconnected, missingness, and provenance contracts.

## Gates and evidence

Before execution: explicit candidate SHA, clean branch and fetched main,
research and candidate refs; accepted Poetry lock; unchanged protected core,
CI pin and historical helpers. Verify every Git-exported tracked blob,
compile all changed Python, scoped AST definitions and critical call
expressions, unchanged data-loader arithmetic except record-only identity
attachment, no obsolete N1 gradient keywords in changed sources. This is
a bounded AST check, not an exhaustive proof of all dynamic call paths.
Collect test nodeids from independent main and candidate exports with the
same environment; require the accepted 1935 main identities and no missing
baseline IDs. Only after exact captures pass, run one fresh full candidate
regression with JUnit plus pytest nodeid/phase records; zero failures, errors
or skips and every collected candidate ID must execute exactly once.
No test-count extrapolation from CPU-only CI. CI must also pass at the
final candidate, separately reviewed. No acceptance or merge by the runner.

Use the validated workstation Python environment, no upgrades:

```bash
git fetch origin
git switch integration/rsnn-research-followup
git pull --ff-only
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
python scripts/research/rsnn_research_integration_validation.py --expected-head REVIEWED_CANDIDATE_SHA
```

Replace REVIEWED_CANDIDATE_SHA with the exact CI-reviewed commit supplied
at execution approval. The runner writes a unique directory and ZIP plus
SHA256 sidecar under results/rsnn_research_integration/validation/run_*.
Upload the ZIP and sidecar, including on failure. No GitHub CLI needed.
Inspect report, raw comparisons, JUnit, source/environment identity and
checksums before acceptance. No automatic retries or new campaigns.
