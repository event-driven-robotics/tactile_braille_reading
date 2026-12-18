# Research follow-up exact-first acceptance protocol (RI, Batch C)

Historical prospective protocol (executed and accepted 2026-12-18; see [closure](rsnn_research_integration_closure.md)). Reproduction only with separate authorization. Run only on a clean, CI-reviewed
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


## HomeStation environment qualification and E3 registration — 2026-12-18

The original workstation and ignored historical Poetry lock are unavailable. User explicitly accepted E2 and approved E3 on 2026-12-18. This is a new qualified environment for RI only, not a byte-identical reproduction of the historical environment or promotion of R1/P5/N1. Base remains bb3f1d4dc67944a10761acd9b858e237a98a2367 (tree 3a498e897f79095b96cb93563117f5a872a23a03); pre-E3 candidate 702d53d9cfa700fea5e9df90bf00f52925ca550d. Original research branch unchanged. No production code, prior tests, scientific gates or historical helpers changed.

HomeStation: Ubuntu 24.04.4/WSL2, i9-9900K, RTX 3070 SM86 8 GiB, driver 617.42, Python 3.11.15, Poetry 2.5.2, torch 2.13.0+cu130, NumPy 2.4.6. Operator installed a separate environment at ~/.local/share/rsnn-envs/integration-ri-qualified; initial environment had duplicate cublas/NVRTC installations and is excluded. Fresh environment pins cublas 13.1.1.3, NVRTC 13.0.88, NVJitLink 13.5.79. Operator preflight: no duplicate distributions, pip check passed, exact clamp forward/gradient and simple matmul CPU/CUDA FP32/64 passed. These checks are not a complete binary-level audit.

| Artifact | SHA256 |
|---|---|
| External pyproject.toml | 4a82d5d6157c9f1887676e61a3491f0d9b8034eae3c6298802ce80358f774ffc |
| External poetry.lock | c218f70f0589378f769c8d401ec74822c843e652c8bef595c4226741e6041328 |
| pip freeze --all environment.txt | a916eb51a49d72e96d79791bb0ea73249e56ed0ecb0daee17cf744097f22b26d |
| E2 ZIP | d5d11e25382642f4ca9a98e6f862421f45ef3df5ad34229a19310164cfa179a8 |
| E2 full.xml | 02cabdd17d5f676afeb322ac5d4fc8ec85e139353dbddb275caa6001c98d5e59 |
| E2 test_identities.json | a870962e9dd5614f999003c8eae4903763b5f55e05f5e013f278c0fd5771a745 |
| Sorted unique baseline nodeids, UTF-8 newline-separated with final newline | 046eea7ac4a52d8cb20f731dcce3d4afb5dc1c7be0abf265a748f0adbe029abc |
| E2 overlay runner SHA256 | 4a494efdedf781ec430db0b5964b0ea75017ce05feb7aae96d0e7a71d3d039fa |

Original E2 archive: results/rsnn_research_integration/environment_qualification/run_20261218_091254_79UVJD.zip. Uploaded ZIP independently reopened, CRC and 15/15 member checksums verified, all 1935 distinct pytest identities and all setup/call/teardown phases passed, JUnit 1935 tests and zero failures/errors/skips; pytest 82.61 s, exit and qualification gate 0. Installed manifest before/after byte-identical. Baseline tree reported matches GitHub; original Git archive export was operator-local, not independently rerun. No historical lock recovered. No performance inference across machines.

E3 runner and additive guard tests commit 7d995aac7a7a0cc63a8952f2b6334075971dbddb. Explicit paired options --environment-dir and --qualification-archive select only this pinned environment, require its interpreter, exact external file hashes, live pip freeze --all digest, pip check, unique distributions, archive digest, Python/torch/CUDA/NumPy/device identity, baseline nodeid digest and baseline inclusion. Recheck source/environment identity at end. Copy exact environment files and original qualification ZIP into new evidence archive. Historical no-option lock guard remains unchanged; no caller-supplied arbitrary digest override. Existing exact 64 pairs, 100 synthetic executions, 300 updates, full candidate regression, protected AST, failure gates and historical references unchanged. E3 CI pending at preparation; guard tests newly added, workstation final acceptance not executed. No automatic retry, merge or further experiments.

Remaining: final E3 CI review, E4/E5 workstation execution and independent archive review, explicit scientific acceptance and PR #16 merge authorization. E2 baseline regression already accepted; do not rerun it unless a concrete issue emerges.

### HomeStation execution (only after E3 CI review)

Use the qualified external Poetry interpreter; do not regenerate any lock or copy it over the historical repo lock. Fetch and fast-forward the integration branch, verify the reviewed final SHA, and run:

```bash
cd "$HOME/code/tactile_braille_reading_integration"
git fetch origin
git pull --ff-only
ENV_DIR="$HOME/.local/share/rsnn-envs/integration-ri-qualified"
QUAL="$PWD/results/rsnn_research_integration/environment_qualification/run_20261218_091254_79UVJD.zip"
export PYTHONHASHSEED=0 MPLBACKEND=Agg OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
"$ENV_DIR/.venv/bin/python" scripts/research/rsnn_research_integration_validation.py \
    --expected-head REVIEWED_FINAL_SHA \
    --environment-dir "$ENV_DIR" \
    --qualification-archive "$QUAL"
```

Replace REVIEWED_FINAL_SHA with the exact CI-reviewed final candidate, not an automatically resolved moving ref. Upload the generated ZIP and sidecar, even on failure. No separate E2 repeat, timing or real-data experiment. The existing historical instructions above remain valid for the historical profile only.


## Execution and acceptance — 2026-12-18

Executed at 55af088c on qualified HomeStation; E4/E5 explicitly accepted. 64/64 exact pairs, 100/100 executions, 300/300 updates; 2051/2051 regression tests, no failures/errors/skips, exact preservation of all 1935 baseline IDs. See [closure and evidence register](rsnn_research_integration_closure.md) for hashes, scoped limitations and merge gate. Historical command above is not authorization to rerun or to use a documentation-only descendant as the measured identity. No additional experiments required; PR #16 merge separately gated.
