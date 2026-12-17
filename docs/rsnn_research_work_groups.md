# Research follow-up work groups and decision gates

Updated 2026-12-15. This is the forward-looking queue for PR #13; the
[progress tracker](rsnn_research_followup_plan.md) retains the historical
evidence log and detailed R01–R10 acceptance criteria. Move a task only when
its dependencies are satisfied; do not mark a parent complete solely because
one subtask passes. Each analysis is operator-local with a compact evidence
bundle, checksums and pinned source; no raw data transfer.

## Clarified input defect

The operator confirms class indexing and class identity are correct. The
known 0-based/1-based defect concerns **input channels**, with at least one
full channel discarded. This is not a class-target remapping problem. Prior
per-class accuracy, confusion and class-regret results are interpretable for
the observed input representation; split-scoped sample identities remain
subject to their documented identity checks. No class remapping is needed.
The exact affected channel(s), affected preprocessing/training revisions,
and corrected mapping remain to be established by the separate fix branch.
The old campaign is an internally consistent historical baseline on an
incomplete input representation, not evidence that the same hyperparameters,
learning dynamics or efficiency transfer to corrected inputs. Preserve old
archives and reports unchanged; earlier ambiguous indexing caveats are
superseded by this clarification, not silently rewritten.

## Group E — Existing campaign / offline evidence

| ID | Links | Status | Next deliverable |
|---|---|---|---|
| E01 | R02, R10 | Verified; complete within scoped acceptance | Cross-workstream audit of all four preserved aggregate archives against pinned ES consumer; compare exact fields, all 19 policy decisions, duplicate-archive idempotence and mixed-scope rejection. |
| E02 | R02, R03 | Verified; controlled overlap and selected historical alias scope complete | Targeted log lookup correction verified; broader NNI manager, structured issues and scope/provenance design remain R03, outside this completed audit. |
| E03 | R06, R07/A05 | Verified within historical-input scope | Grid-wide sample difficulty/persistence, class-conditioned errors and seed/configuration stability; output anonymized aggregate evidence; no claim of corrected-input difficulty. |
| E04 | R06 | Technical boundary verified; explicit consumer agreement pending | Companion consumer agreement and allowlist/provenance checks; no merging sample fields into v1 without agreement. |
| E05 | R07, R10 | Verified; complete within scoped acceptance | Confirm preserved-path full companion replay invocation and workstation-local A01–A04 report; preserve hashes and evidence. |
| E06 | R05, R08 | Verified; descriptive cost scope complete | Existing timing/resource and gradient measurement cost description, separate causal overhead from observed sums. |
| E07 | R02, R10/A06 | Handover prepared; ES review pending | Send verified A06 findings to ES workstream; no runtime changes. A06 exploratory replay itself complete. |

## Group I — Requires input-channel correction or audit

| ID | Links | Status | Next deliverable |
|---|---|---|---|
| I01 | R03, R07 | Separate fix branch | Establish exact original and corrected channel mapping, bounds, counts, affected revisions and encoded datasets; regression for first/last channel and no silent loss. |
| I02 | R03, R06 | Blocked by I01 | Record corrected channel/preprocessing provenance and dataset hashes; verify split/class/sample identity compatibility without assuming cross-dataset equivalence. |
| I03 | R07 | Blocked by I01 | Determine whether existing checkpoints can be meaningfully evaluated on corrected representation; document compatibility or why retraining is required. No claim of corrected-input accuracy without evidence. |

## Group N — New experiments (approval required)

| ID | Links | Status | Next deliverable |
|---|---|---|---|
| N01 | R07 | Proposed after I01/I02 | Matched corrected-input vs historical-input controls; full-budget seeds, same split and settings where meaningful; isolate input correction impact. |
| N02 | R07 | Proposed after N01 | Independent seeds/splits, longer full budgets, targeted LR/L1/L2 refinement; prespecify shortlist and robustness/spike metrics. |
| N03 | A06, R02 | Proposed after I01/I02 | Independent full-budget shadow replay of moderate Pareto-protected pruning; compare aggressive/accuracy baselines; no live pruning or stopping. |
| N04 | R05, R06, R08 | Optional, approval required | Matched repeated/interleaved cadence, concurrency, sample/weight/gradient overhead as needed; measure timing and resources. |
| N05 | R07B, R09 | Proposed after N01/N02 | Alternative activity objectives (mean vs imbalance, output-inclusive) and time-dependent regularization only with agreed scientific question. |
| N06 | R07 | Future | Final quantization/network size and deployment evaluation; held-out test isolated from research selection. |

R01, initial R04/R08 and exploratory A06 retain their verified scope;
R10 continues across groups. R03 exporter fixes can be implemented separately
after E02 identifies concrete gaps. No live stopping/pruning, new training,
test-set use, objective change or branch merge approved.

**Current priority: E04/E07 explicit cross-workstream review and I01/I02 correction evidence.** E01/E02/E03/E05/E06 are complete within their documented scopes. Broader R03 provenance/NNI status design remains open; no additional historical audits are needed absent a concrete question. Prepare N01 protocol after I01/I02 evidence; no launch approved. I01 proceeds separately. The input defect does not invalidate
the software acceptance audit or descriptive old-input scientific analysis.
