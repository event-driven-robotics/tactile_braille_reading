# RSNN research integration — living inventory (RI)

2026-12-17. User approved main-first selective integration and efficient grouped batches; no approval to alter accepted scientific behavior or launch expensive studies. This is a documentation-only starting checkpoint, not an exhaustive audit closure or scientific acceptance.

## Immutable identities and authority

| Role | Commit |
|---|---|
| Integration base / main (PR #14 merge) | 80acfc536fa244bc55b7c9d8ea479c14c7073577 |
| Research source (PR #13) | 19981c385272f195758cd03a7fcde4805242720d |
| Common ancestor / L0 | 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7 |
| Frozen R1 | e49821cb75b5a862a5d229a7efc80fb40e5a36eb |
| Accepted P5 | bf71ca9397a97c00e30552bf85658324b04344da |
| Accepted N1 | 802c237bcb6ebb146d28eb0417038035d4bf228b |

Verified GitHub compare in both directions: 141 research-only commits, 696 main-only commits; 67 research-changed paths, 166 main-changed paths, 11 shared. All three accepted reference commits are ancestors of main. N1 is four commits behind main; accepted 36 exact pairs and 1935 regression identities per closure; P5 72 exact pairs. No new tests executed. Read authority: AGENTS.md, README.md, docs/DEVELOPER_GUIDE.md, rsnn_code_naming_reference.md, rsnn_n1a_semantic_naming_audit.md, rsnn_n1_closure.md, rsnn_performance_p3_closure.md, rsnn_performance_p4_reference.md, rsnn_performance_p5_closure.md, rsnn_model_conventions.md, rsnn_post_p5_work_packages.md. Relevant sections retrieved; large outputs were targeted/truncated. PR #13 and its tracker/work groups, feature schemas and acceptance evidence reviewed. Original workstation archives not re-opened. All historical docs must retain execution identity.

## Disposition register

Status V = source divergence verified; P = further review required. All integration entries OPEN. Priorities P0 block scientific acceptance, P1 feature correctness, P2 offline scope. Evidence links below use immutable revisions. Per-entry source anchors refer to those revisions, not live line-number dependencies.

| ID | Priority / status | Ancestor and independent evolution | Integration disposition and scientific risk | Required gate |
|---|---|---|---|---|
| RI-001 | P0 V | train_snn.grads_batch, hidden_spike_regularizers, _eprop_spike_derivative unchanged in research vs L0; main corrected and renamed. | Supersede legacy research core; never restore recurrences, reset/clamp/noise, autapses, quantization/STE or gradient scaling. | Protected AST, exact four-mode comparisons |
| RI-002 | P1 V | L0 single total backward; research train lines 942–960 uses autograd.grad on weighted component losses and masters; main train 976–1005 retains accepted backward and integrity/optimizer checks. | Add sampled BPTT hook around existing training_loss.backward; preserve Adamax gradients, mandatory checks and tensor releases; no e-prop component-loss interpretation. Verify empty/frozen family and nonfinite diagnostic handling. | Analytic component oracle; exact on/off gradients, updates, RNG and selection |
| RI-003 | P0 V | L0 collector; research adds score columns/callback but uses direct .sum(1); main ClassificationMetrics.update/summarize uses temporal_sum, FP32/64 policy and N1 names. expected_correctness algorithm appears equivalent in inspected versions. | Keep main reductions and dtype handling; capture scores separately if concatenation changes strides/reductions. Do not duplicate collector or replace main metric arithmetic. | Exact aggregate and per-sample reconstruction, ties, partial batches, absent classes |
| RI-004 | P0 V | L0 evaluation; research adds sample callback; main _evaluate_classification uses evaluation_scope, independent loader/noise/tie RNG, resolve_supervision, finite checks, complete coverage. | Same-forward validation-only capture, no predictions or draws added, no extra run_snn, no weakening errors. | Exact four-mode on/off including noise, supervision, RNG and call counts |
| RI-005 | P0 V | L0/research filtered-membership-v1; research adds validation_sample_ids filtered indices; main data_loader lines 296–339 ordered-source-membership-v2, data SHA, preprocessing ID, ordered source rows and mapping. | Do not transplant legacy IDs or infer base. Proposed new companion version with explicit ordered source-row identity and dataset/preprocessing/split binding, or preserve filtered IDs with explicit identity declaration after review. Historical v1 remains read-only. No change to dataset tensors, order, split or RNG. | Schema decision before W4; channel bounds, split/order and mismatched provenance rejection |
| RI-006 | P1 V | Research writer validates order/shape and exclusive files; reader validate_record explicitly BPTT output_spike_count, producer also supports e-prop summed probabilities. | Preserve v1 legacy reader and BPTT analysis; new capture version and explicit e-prop capability boundaries. Never interpret probabilities as spikes. No test/train companion records. | Round-trip, incorrect pair/schema/IDs/order, nonfinite, full coverage |
| RI-007 | P0 V | L0 monitor exact/rounded reconciliation; research adds gradient allowlist, joint grid, non_grid_log_folder and minute ETA; main adds v5 fields, corrected provenance and failed_rep status. | Adapt main collect/discover_non_grid/export, not whole-file replacement. Verify failure precedence for both controlled and ordinary scopes; preserve missingness and historical nested/direct alias correction. | Exact-over-rounded, conflicting snapshots, failed reps, no test leaks, alias identity |
| RI-008 | P1 V | Both entrypoints independently changed: research optional validation writer/config checks; main corrected data manifest, RNG, persistence, autapses, connectivity, failure handling. | Port optional configuration/callbacks only, default off; no HPO search-space changes. | CLI/NNI focused tests, selection and checkpoints |
| RI-009 | P1 V | Controlled runner same at L0/main for inspected grid paths; research adds reg_spikes_grid and opt-in flags. Both runner plans declare metrics_schema_version 4 while main producer history_metadata/epoch writer declares 5. | Keep fixed-L1 default and additive grid. Resolve plan declaration vs actual row schema explicitly, retain historical plan compatibility; do not blindly bump exporter v1. | Dry-run and worker argument tests, exact coefficient provenance |
| RI-010 | P2 V | Research benchmark planner/runner new; legacy v3 pilot preflight, clean-checkout, fingerprints, matched arms. Main accepted P4/P5 harnesses distinct. | Keep historical benchmark preflight separate from corrected-main plans; no new launches; preserve existing accepted runners. | Synthetic preflight, mock execution and mismatch rejection |
| RI-011 | P2 V/P | Offline campaign analysis/report/plot/cost/extended tools new; campaign pins original execution and score conventions. Main has corrected sample-weighted losses and explicit supervision. | Historical pins unchanged; generic analyzer must reject unsupported loss/score/window semantics; full-trial emitted spikes cannot be derived from e-prop probability sums or truncated window. | Synthetic oracle, checksums, schema v4/v5 separation |
| RI-012 | P2 V | Historical sample difficulty source uses fixed GHIJKL and split/sample identity. Input defect was channels, not class mapping. | Preserve results and scope; no corrected-input transfer, no class remapping, no joining across identities. | Sample order, fractional confusion, hash verification |
| RI-013 | P2 V | Offline replay uses ENGINE_REV c4b82cd83d6e68657a49bf0ee80b9b48b563fcc0; consumer pins READER_BLOB 32c1650d6eab8acfca5c13723e9c648d737639f9 and ADAPTER_BLOB 78ebdce81ef941a6715b6ad0c2ff255969836e60. | Preserve explicit external dependencies; verify object resolution locally, no live ES/pruning/PR #11 merge. | Pinned dependency checks and synthetic replay; E04/E07 acceptance separate |
| RI-014 | P0 V/P | N1 E27/E28 breaking nine keyword changes; research observer monkeypatches grads_batch and old training names. | Use naming crosswalk; inspect every live caller, wrapper and signature; no aliases; historical names/serialized keys unchanged. | Token-aware/AST bindings and keyword/static signature audit |
| RI-015 | P0 V/P | Main and research overlap training integration and NNI tests; research NNI asserts metrics schema 4. | Preserve main tests; adapt additions and old fixtures to current contract. Account for all 1935 baseline IDs plus new IDs. | Collect IDs at main and candidate; no unexpected skip/fail/error or lost tests |
| RI-016 | P1 V | Both README/guide changed; research historical docs and main accepted scientific contracts. | Integrate live instructions from main plus features; keep immutable historical narrative and pins. | Doc/link/CLI/schema audit |
| RI-017 | P0 V/P | Main P5 optimizes refractory, probabilities, Jacobian, histories, same-forward weights/expanded inputs; research predates P5. | Protect core files, operations, release order; avoid extra allocation/graph retention when off. | AST/byte comparison, call counts, bounded memory sanity; no timing campaign |

Source trees: [L0](https://github.com/event-driven-robotics/tactile_braille_reading/tree/608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7), [main](https://github.com/event-driven-robotics/tactile_braille_reading/tree/80acfc536fa244bc55b7c9d8ea479c14c7073577), [research](https://github.com/event-driven-robotics/tactile_braille_reading/tree/19981c385272f195758cd03a7fcde4805242720d); [PR #13](https://github.com/event-driven-robotics/tactile_braille_reading/pull/13), [PR #14](https://github.com/event-driven-robotics/tactile_braille_reading/pull/14). Direct compare results and function/section inspection underpin V entries. This is not a completed full-source AST review.

## Complete path-level routing inventory (67/67)

Every research-changed path is assigned an initial disposition; this does not assert every implementation is audited or portable. Shared = changed independently on both sides, not necessarily textual conflict. No production changes in W0 checkpoint.

| Path | Overlap | Package | RI | Disposition |
|---|---|---|---|---|
| `README.md` | Both | W5 | RI-016 | Reconcile from main; preserve accepted contracts |
| `docs/DEVELOPER_GUIDE.md` | Both | W5 | RI-016 | Reconcile from main; preserve accepted contracts |
| `docs/RSNN_METRICS.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/RSNN_RESEARCH_GUIDE.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/gradient_diagnostics.md` | Research only | W3 | RI-002 | Port with master-gradient and sampling gates |
| `docs/research_export_schema.md` | Research only | W2 | RI-007/009/016 | Reconcile aggregate v1, producer v5 and historical variants |
| `docs/rsnn_campaign_cost.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_companion_reproducibility.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_consumer_audit.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_early_stopping_evidence_registry.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_early_stopping_research_handover.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_efficiency_research_plan.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_hpo_scope_audit.md` | Research only | W2 | RI-007/013 | Historical alias audit; no HPO changes |
| `docs/rsnn_research_followup_plan.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_research_work_groups.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_sample_difficulty.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_snapshot_overlap_audit.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_weekend_analysis.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_weekend_extended_findings.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_weekend_findings.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_weekend_stopping_followup.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/rsnn_weekend_stopping_replay.md` | Research only | W1/W5 | RI-016 | Preserve historical records; reconcile live instructions separately |
| `docs/validation_sample_schema.md` | Research only | W4 | RI-005/006 | Adapt identity/reader contract; preserve v1 history |
| `scripts/analyze_controlled_rsnn.py` | Research only | W1/W2 | RI-011/007 | Port reader and inspect v5/full-window/failure semantics |
| `scripts/analyze_rsnn_campaign.py` | Research only | W1 | RI-011 | Port offline capability with dependency and regression review |
| `scripts/analyze_rsnn_campaign_cost.py` | Research only | W1 | RI-011 | Port offline capability with dependency and regression review |
| `scripts/analyze_rsnn_campaign_extended.py` | Research only | W1 | RI-011 | Port offline capability with dependency and regression review |
| `scripts/analyze_rsnn_campaign_stopping.py` | Research only | W1 | RI-013/006 | Preserve pinned offline dependencies; check schema coupling |
| `scripts/analyze_rsnn_sample_difficulty.py` | Research only | W1 | RI-012 | Preserve historical input and split scope |
| `scripts/analyze_rsnn_stopping_followup.py` | Research only | W1 | RI-013/006 | Preserve pinned offline dependencies; check schema coupling |
| `scripts/analyze_validation_samples.py` | Research only | W4 | RI-005/006 | Adapt identity/reader contract; preserve v1 history |
| `scripts/audit_rsnn_companion_reproducibility.py` | Research only | W1 | RI-013/006 | Preserve pinned offline dependencies; check schema coupling |
| `scripts/audit_rsnn_consumer.py` | Research only | W1 | RI-013/006 | Preserve pinned offline dependencies; check schema coupling |
| `scripts/audit_rsnn_hpo_scope.py` | Research only | W2 | RI-007/013 | Historical alias audit; no HPO changes |
| `scripts/audit_rsnn_snapshot_overlap.py` | Research only | W1 | RI-013/006 | Preserve pinned offline dependencies; check schema coupling |
| `scripts/braille_reading_rsnn.py` | Both | W3/W4 | RI-008 | Adapt opt-in options/callbacks only |
| `scripts/monitor_controlled_rsnn.py` | Both | W2 | RI-007/009 | Reconcile monitor/runner; preserve status and provenance |
| `scripts/plan_rsnn_benchmarks.py` | Research only | W2 | RI-010 | Port planner/orchestrator; preflight only |
| `scripts/plot_rsnn_campaign.py` | Research only | W1 | RI-011 | Port offline capability with dependency and regression review |
| `scripts/report_rsnn_campaign.py` | Research only | W1 | RI-011 | Port offline capability with dependency and regression review |
| `scripts/run_controlled_rsnn_experiment.py` | Research only | W2 | RI-007/009 | Reconcile monitor/runner; preserve status and provenance |
| `scripts/run_rsnn_benchmarks.py` | Research only | W2 | RI-010 | Port planner/orchestrator; preflight only |
| `scripts/tests/test_analyze_controlled_rsnn.py` | Research only | W1/W2 | RI-011/007 | Port reader and inspect v5/full-window/failure semantics |
| `scripts/tests/test_analyze_rsnn_campaign.py` | Research only | W1 | RI-011 | Port offline capability with dependency and regression review |
| `scripts/tests/test_analyze_rsnn_campaign_cost.py` | Research only | W1 | RI-011 | Port offline capability with dependency and regression review |
| `scripts/tests/test_analyze_rsnn_campaign_extended.py` | Research only | W1 | RI-011 | Port offline capability with dependency and regression review |
| `scripts/tests/test_analyze_rsnn_campaign_stopping.py` | Research only | W1 | RI-013/006 | Preserve pinned offline dependencies; check schema coupling |
| `scripts/tests/test_analyze_rsnn_sample_difficulty.py` | Research only | W1 | RI-012 | Preserve historical input and split scope |
| `scripts/tests/test_analyze_rsnn_stopping_followup.py` | Research only | W1 | RI-013/006 | Preserve pinned offline dependencies; check schema coupling |
| `scripts/tests/test_audit_rsnn_companion_reproducibility.py` | Research only | W1 | RI-013/006 | Preserve pinned offline dependencies; check schema coupling |
| `scripts/tests/test_audit_rsnn_consumer.py` | Research only | W1 | RI-013/006 | Preserve pinned offline dependencies; check schema coupling |
| `scripts/tests/test_audit_rsnn_hpo_scope.py` | Research only | W2 | RI-007/013 | Historical alias audit; no HPO changes |
| `scripts/tests/test_audit_rsnn_snapshot_overlap.py` | Research only | W1 | RI-013/006 | Preserve pinned offline dependencies; check schema coupling |
| `scripts/tests/test_controlled_rsnn_experiment.py` | Research only | W2 | RI-007/009 | Reconcile monitor/runner; preserve status and provenance |
| `scripts/tests/test_gradient_telemetry.py` | Research only | W3 | RI-002 | Port with master-gradient and sampling gates |
| `scripts/tests/test_monitor_controlled_rsnn.py` | Research only | W2 | RI-007/009 | Reconcile monitor/runner; preserve status and provenance |
| `scripts/tests/test_nni_training_hpo.py` | Both | W3/W4 | RI-014/015 | Append research cases to main; migrate fixtures |
| `scripts/tests/test_run_rsnn_benchmarks.py` | Research only | W2 | RI-010 | Port planner/orchestrator; preflight only |
| `scripts/tests/test_training_integration.py` | Both | W3/W4 | RI-014/015 | Append research cases to main; migrate fixtures |
| `scripts/tests/test_validation_samples.py` | Research only | W4 | RI-005/006 | Adapt identity/reader contract; preserve v1 history |
| `utils/classification_metrics.py` | Both | W4 | RI-003/004/005/017 | Adapt onto main; preserve reductions, RNG and split |
| `utils/data_loader.py` | Both | W4 | RI-003/004/005/017 | Adapt onto main; preserve reductions, RNG and split |
| `utils/gradient_telemetry.py` | Research only | W3 | RI-002 | Port with master-gradient and sampling gates |
| `utils/nni_braille_reading_rsnn.py` | Both | W3/W4 | RI-008 | Adapt opt-in options/callbacks only |
| `utils/train_snn.py` | Both | W3/W4 | RI-001/002/004/014/017 | Adapt hooks only; protect mathematical core |
| `utils/validate_snn.py` | Both | W4 | RI-003/004/005/017 | Adapt onto main; preserve reductions, RNG and split |
| `utils/validation_samples.py` | Research only | W4 | RI-005/006 | Adapt identity/reader contract; preserve v1 history |

## Dependencies and efficient order

W0: finish static review for the next scoped batch, baseline collection manifest and tracker. W1: offline analysis/reporting with focused synthetic tests; analyzer/companion dependencies may be staged together or held until W2/W4; do not publish a half-working dependency chain. W2: monitor/export/log lookup, controlled runner and benchmark planner. W3: gradient telemetry and entrypoint integration. W4: sample collector/callback, identity/schema, companion tools. W5: docs, exact cumulative acceptance, full suite and draft PR. Use independent commits, source pins and RI IDs. No broad cherry-picks of training/data/evaluation files. Stop on any unexpected protected-source or scientific difference.

Offline dependency graph verified by imports: analyze_controlled_rsnn -> analyze_rsnn_campaign -> campaign report/plot/cost/extended/stopping/sample difficulty; campaign sample_analysis imports analyze_validation_samples; stopping loads the pinned engine; snapshot audit imports pinned consumer verification, companion reproducibility and HPO scope audit depend on those helpers and monitor. Group linked files, tests and docs together or defer dependent entrypoints until prerequisites exist. Offline scripts with legacy schema constraints must remain explicit historical tools, not generic corrected-input claims.

Protected files: utils/snn.py, neuron_models.py, rsnn_rng.py, rsnn_integrity.py, rsnn_checkpoint.py, rsnn_connectivity.py, rsnn_trace.py, encoding_provenance.py. In train_snn protect grads_batch, hidden_spike_regularizers, surrogate, optimizer/update checks and same-forward sinks/lifetimes; data loader preprocessing and split operations protected. Existing public keys, CLI defaults, reference probes and evidence unchanged. No source-line-based instrumentation; no backward keyword aliases.

## Prospective exact-first budget (ceiling, not executed)

- G0 static: all paths routed, source pins verified, per-batch semantic audit complete before edits. Capture baseline pytest collection IDs at the exact main pin; preserve 1935 accepted test identities with explicit mapping if fixture migration is needed. Inspect AST and tokenize naming-only changes, detect obsolete kwargs/callers including monkeypatches and inspect.signature use. No tests removed or tolerances relaxed.
- G1 focused unit/regression suites per batch; no training except small synthetic fixtures. Verify both CLI and NNI programmatic paths, fail-closed behavior and historical archive compatibility.
- G2 16 main-vs-integrated disabled pairs (CPU/CUDA x four modes x FP32/FP64) + 20 extended pairs using existing N1 fixture definitions covering clamp, noise, reset, autapses, quantization, frozen families, delayed supervision, partial batches and expanded inputs; no change to historical harness or evidence.
- G3 16 sample on/off pairs (CPU/CUDA x four modes x FP32/FP64); 8 BPTT gradient on/off pairs (CPU/CUDA x both BPTT modes x precision/quantization variants); 4 combined BPTT pairs (two devices x two modes). Maximum 64 pairs/128 short executions before reuse, with exact comparisons within same device/dtype. Specify complete case table and expected field set before launching. Reuse identical captures where valid. No cross-device bitwise claim.
- G4 archive/schema/provenance checks, focused memory/lifetime sanity (not a timing study), complete cumulative regression, GitHub CI, review. Compare master/mathematical/active weights, input/history tensors, actual gradients, optimizer/RNG, metrics and loss aggregation, selection, split/maps, checkpoint/trace contracts; timing/unique IDs/provenance semantic comparison. New diagnostic residual contract defined prospectively. No retrospective tolerance changes.
- Zero budget for expensive timing, HPO, early stopping experiments, or real-data training. Workstation runner and unique evidence archive with source SHA, dirty status, environment, case table, JUnit, comparisons, checksums and failures to be prepared; original historical artifacts unchanged.

## Remaining work / decision log

- [x] Verify Git identities and reference ancestry, PR #14 merged.
- [x] Choose selective main-based integration; original research branch preserved.
- [x] Route all 67 research paths, identify eleven overlapping files, record 17 semantic risks.
- [ ] Complete targeted function/class/caller/AST review and collect baseline test IDs. W0 remains open: connector supports remote source reads and writes but no local checkout/tests have been run.
- [ ] Resolve new sample ID/schema design explicitly before W4 (proposal above; no schema change approved yet).
- [ ] Port W1 in dependency-complete batches, verify focused tests.
- [ ] W2 monitor/runner/export; verify version, status and provenance.
- [ ] W3 gradient telemetry; W4 sample diagnostics; exact gates.
- [ ] Prepare local runner and agree detailed case table before execution.
- [ ] W5 full regression and CI; review new draft PR; explicit final approval before merge.
- [ ] Carry forward E04/E07 explicit consumer review, R03 broader NNI/status/provenance, I01/I02 historical mapping/identity and I03 checkpoint compatibility. N01–N06 new experiments remain approval-gated. PR #11 and joint LR/hidden-neuron HPO separate.

Evidence log: 2026-12-17 initial GitHub read-only assessment and user-approved fresh branch. Documentation-only tracker; no tests/experiments, no production edits, no main merge, no force push, no change to source PR. Update each entry with commit, actual validation and archive checksum as work proceeds.


## Batch A implementation checkpoint — 2026-12-17

User requested fast grouped continuation. Read-only source review followed by selective ports on integration/rsnn-research-followup. All commit trees verified against their parent before fast-forward updates; only intended paths changed. All reference/source pins remain unchanged.

| Commit | RI | Implementation disposition |
|---|---|---|
| aa0a5733a33e3c2aadb0bbec0cba20196c6f5fb7 | RI-010/011 | Original controlled archive analyzer, preview-only benchmark planner, focused tests |
| 57454d7d730e6c610d30e4f02ec7bd830d5fd57f | RI-006/011 | Original historical campaign/companion v1 reader, report/plot/extended tools and tests; historical BPTT only |
| e8c55946e4aeb6821ab54350ea62ba1fac1dcdf9 | RI-011/012/013 | Original cost, sample difficulty, offline replay, consumer and overlap audits plus tests; pinned external dependencies remain |
| f76fcadf67577b29efc538a26b1bd92fa205050c | RI-007/009 | Monitor three-way line hunk reconciliation: eight main hunks preserved, fourteen nonoverlapping research hunks applied, two metadata conflicts resolved by union; five additive original tests |
| 28f68a2e996fa9717b89b57af60f92261583fba1 | RI-007/013/016 | Historical HPO scope audit and 16 original documentation blobs; original evidence untouched, not corrected-main results |
| 0d6da71c0ebccaff0d9ae91dc0517ce355402561 | RI-009/010 | Joint LR/L1/L2 runner and benchmark orchestrator; plan declares actual producer schema v5; original instrumentation options deferred and worker rejects old enabled plans rather than silently ignoring them; focused joint grid test isolates coefficients, restore instrumentation wiring tests when hooks arrive |
| 9e839bff2d6f1f83328fc1cce8e970dcd265985f | RI-007 | Scoped discovered exporter issue: failed markers dominate earlier complete artifacts in controlled/non-grid status; exact_full_budget remains coverage only, failed repetitions excluded from paired/strict exploratory comparisons. Added three focused cases |

48/67 research-changed paths now represented in integration diff (some adapted, not fully accepted); 19 not yet changed. No utils/ source or ordinary training entrypoint modified. Existing monitor/runner baseline tests verified as prefixes of additions; original offline code and historical docs copied by exact blob SHA where not adapted. Imports/dependency graph inspected, not exhaustive AST verification. No runtime tests executed; local container git clone failed DNS resolution, GitHub workflow runs only on main pushes or pull_request. Use early draft integration PR as CI gate, not final merge approval. No real-data training, timing campaigns, HPO, or early-stopping experiments launched.

**Remaining source compatibility issues before acceptance:** current main epoch producer v5 vs HPO backbone summary still declaring v4 (shared controlled backend dependency, scope metadata only; no search changes); strict historical analyzer loss decomposition tolerances need a prospective FP32-compatible contract for new v5 outputs, not retrospective relaxation; benchmark preview matching historical pilot raw dataset path does not certify corrected-input equivalence; current v1 companion reader is historical full-window BPTT only, new ID schema must be separately explicit; original research documents remain historical and live instructions will be reconciled in W5. External pinned engine/reader/adapter and original workstation archive checks remain operator-local. Existing accepted N1/1935 test IDs still require collection and exact gates.

### Remaining paths at batch A checkpoint

- `README.md`
- `docs/DEVELOPER_GUIDE.md`
- `docs/RSNN_METRICS.md`
- `docs/RSNN_RESEARCH_GUIDE.md`
- `docs/gradient_diagnostics.md`
- `docs/research_export_schema.md`
- `docs/validation_sample_schema.md`
- `scripts/braille_reading_rsnn.py`
- `scripts/tests/test_gradient_telemetry.py`
- `scripts/tests/test_nni_training_hpo.py`
- `scripts/tests/test_training_integration.py`
- `scripts/tests/test_validation_samples.py`
- `utils/classification_metrics.py`
- `utils/data_loader.py`
- `utils/gradient_telemetry.py`
- `utils/nni_braille_reading_rsnn.py`
- `utils/train_snn.py`
- `utils/validate_snn.py`
- `utils/validation_samples.py`

### Remaining tasks (supersedes earlier queue for progress, not acceptance)

- [x] Batch A source ports above, each independently reversible.
- [ ] Batch A focused CPU tests / CI; fix any failures without weakening checks.
- [ ] W0 remaining AST/caller verification and baseline identity collection; protect all main mathematical functions.
- [ ] W3 gradient telemetry and entrypoint hooks; enable gradient CLI only after integration.
- [ ] W4 explicit sample identity and schema, collector, writer, readers, both entrypoints and tests; enable sample CLI only after integration.
- [ ] Reconcile live README/developer/metrics/research/export and instrumentation docs; preserve historical text/source pins.
- [ ] Prepare exact-first workstation runner, case matrix and evidence archive; execute G2/G3/G4 after approval.
- [ ] Full regression with baseline identities, CI at final candidate, final diff review and explicit merge approval.
- [ ] Preserve E04/E07 outstanding review, broader R03, I01/I02/I03 and approval-gated N work; keep PR #11 and joint LR/hidden-neuron HPO separate.


### Main advanced during batch A: CI-only synchronization

The pre-PR identity guard detected main advancing from original integration base `80acfc536fa244bc55b7c9d8ea479c14c7073577` to `bb3f1d4dc67944a10761acd9b858e237a98a2367` (two commits, no production changes; research HEAD and common ancestor unchanged, now 141 ahead/698 behind main). Reviewed all four changed files: `.github/scripts/check_clamp_boundary.py`, `.github/workflows/health-check.yml`, `.github/workflows/pytorch-clamp-diagnostic.yml`, `docs/rsnn_ci_pytorch_compatibility.md`. Main CI now pins PyTorch 2.13.0 and requires accepted clamp derivative [0,1,1] in FP32/64; independent 2.16 diagnostic is separate. No CI02 clamp implementation change. Main push Health Check 50094152598 was in progress at inspection; acceptance not inferred from merge alone.

Merged the exact four non-overlapping blobs with main as second parent at `afb53bacef451e387bc5a90bdb1099c077b1a90d`; verified old integration delta unchanged against new main before fast-forwarding. New current comparison base is bb3f1d4; original accepted production pin and all historical evidence unchanged. No force push, no merge into main. Draft PR can now trigger current CI. CPU-only CI expects documented CUDA-unavailable skips; final workstation regression still requires original 1935 identities and no skips in supported CPU/CUDA environment.


### CI01 and Batch A CPU evidence verified — 2026-12-17

Independently read PR #15 metadata, its final [evidence comment](https://github.com/event-driven-robotics/tactile_braille_reading/pull/15#issuecomment-7811780259), CI01 protocol at bb3f1d4, and both completed Health Check job logs. PR #15 merged at bb3f1d4. Post-merge [run 50094152598](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50094152598), job 154448053061: PyTorch 2.13.0+cu130, FP32/64 forward [-0.5,-0.5,-0.25], derivative [0,1,1], ACCEPTED_GE, 1164 passed, 412 CUDA-unavailable skips, zero failures (14.79 s). [Batch A run 50094428143](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50094428143), job 154449060471: same PyTorch release and exact boundary, 1236 passed, 412 CUDA-unavailable skips, zero failures, 20 warnings (35.18 s). Net 72 additional CPU passes; test ID collection and full CPU/CUDA regression still required. CI01 final PR comment also records independent 2.16.0 derivative [0,0,1]; CI02 remains excluded. No upgrades or clamp implementation changes.

Read-only preflight script committed at 059788a; user invocation could not retrieve GitHub evidence because gh is unavailable locally. Direct connector retrieval supersedes that invocation; no further workstation action required for CI01. CI for script-only commit was in progress at inspection. Integration remains zero commits behind main. CI01 prerequisite and Batch A CPU runtime gate passed; W0 AST/caller and identity checks, W3/W4 implementation and exact scientific acceptance remain open. No tests run locally or expensive experiments launched.


## Batch B implementation checkpoint — 2026-12-17

| Commit | RI | Implementation disposition |
|---|---|---|
| d509fe5715981e8b2907549b44aeb1e9feabe502 | RI-002/008/015 | Same-forward opt-in BPTT component gradients on actual masters, original backward/Adamax untouched, scalar histories and entrypoint/controlled runner plumbing. Explicit interval/e-prop/inference/all-frozen guards. Adapt original trajectory regressions; add helper guards. |
| 8b22f26441b774e390bf853c44442a839a9929aa | RI-003/004/005/006/008/015 | New sample journal/export v2, explicit encoded source-row + dataset/preprocessing/split identity, actual IDs travel with examples, reject any reordered/missing rows (including same-class permutations), use existing selection forward and unchanged aggregate metric matrix, no extra tie draws or train/test records. Historical companion v1 reader remains, v2 writer supports both score kinds but offline companion analysis remains BPTT-only. Adapt original synthetic and real CPU tests; enable capture in existing NNI integration test for expected modes; temporary W2 guard test retired in favor of wiring test when feature became available (not an accepted main baseline identity). |
| 188272acf8a98b76e799f964779d5cffc894f1f0 | RI-007/011/016 | Align backbone summary with current producer v5 (metadata only, no HPO behavior change). Archive consistency check for v5 FP32 uses mathematical gamma_2 roundoff bound for two native additions, with explicit realized dtype and sample-weighted aggregation. Historical check and scientific exact trajectory gates unchanged. Add prospective synthetic test. Historical gradient evidence labeled as such. |

Schema decision RI-005/006: v2 IDs are encoded-file row positions, NOT legacy filtered indices or raw acquisition IDs. Canonical loader only attaches validation source-row attribute on enabled runs; no split/data arithmetic changes. A validation-only wrapper returns the original tensors plus source ID to verify actual loader order; accepted RNG purpose and aggregate calculations unchanged. Reader strictly distinguishes v1/v2 and companion versions; grouping includes v2 dataset/preprocessing/split. E-prop sums are not spike counts; full-trial emitted spikes require full-window BPTT. Journal additive metadata includes actual classification window and executed coefficients so exact journal and NPZ agree. No historic archives rewritten.

Verified source diff: only build_and_train and train top-level function text changed in utils/train_snn.py; grads_batch, hidden_spike_regularizers and other top-level functions unchanged. All eight protected utility paths and the main CI pin/clamp probe are unchanged against bb3f1d4. This is a scoped function-body text check, not a completed full AST/caller audit. No expensive experiments or new CUDA execution.

Gradient-only [Health Check 50097655891](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50097655891), job 154460509751: **1246 passed, 412 CUDA-unavailable skips, zero failures, 20 warnings** (34.96 s); torch 2.13.0+cu130 and ACCEPTED_GE in FP32/64. Includes original exact CPU optimizer-gradient tests. Sample-only [Health Check 50098761954](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50098761954) in progress at inspection; no success claim. Cumulative CI after v5 metadata/reader fix not yet reported. Exact on/off CPU/CUDA capture matrix, original baseline identity comparison and resource sanity still pending. No changes to CI02, PR #11, HPO search space, early stopping or scientific equations.

**62/67 research paths represented**, 5 not yet changed: `README.md`, `docs/DEVELOPER_GUIDE.md`, `docs/RSNN_METRICS.md`, `docs/RSNN_RESEARCH_GUIDE.md`, `docs/research_export_schema.md`. Remaining paths are live documentation, but representation is not acceptance. Additional implementation paths include preflight and tracker, and backbone summary metadata.

### Batch C queue

- [ ] Inspect and resolve sample/cumulative CI outcomes; retain all baseline tests.
- [ ] Reconcile the five live documentation paths and cross-links with v5/v2 contracts, preserve historical records.
- [ ] Complete remaining signature/caller/AST review and local baseline test-identity collection; verify no hidden production contract drift.
- [ ] Prepare consolidated, commit-pinned exact CPU/CUDA validation runner and prospective case table, archive and residual contract. Reuse accepted harness fixtures without modifying historical runner or evidence. No expensive timing/HPO/training runs.
- [ ] Execute workstation validation after runner approval; verify returned checksums, identity, all exact fields, complete regressions and CI.
- [ ] Review final PR #16 and explicit approval before merge. Outstanding historical consumer reviews and deferred packages remain separate.


## Batch C source and validation preparation — 2026-12-17

| Commit | Disposition |
|---|---|
| 54039a2f44d9ecf85a3fa6053f908e6406d84423 | Fix added NNI test f-string syntax; sample CI 50098761954 had one collection error, not scientific execution. |
| 38edf45db248b28813e235a8f7897cc957abcdeb | Reconcile all five remaining live documentation paths with accepted main, historical source identities and producer v5 / archive v1 / companion v2. |
| ad3ed2bddbf17fc56276b877bf927ad0175d8216 | Three new sample on/off fixtures had contradicted the existing D28 warm-start contract (raw arrays with realized preprocessing identity); retain production guard and exact checks, use matched seeded fresh initialization. Original NNI baseline cases stay disabled; add separate enabled cases. CI 50099490899 before fix: 1265 passed, 3 failed, 412 CUDA-unavailable skips. |
| 7ac64094612bdbd091ec5e4d612079be90499e6a | New bounded acceptance runner and two isolated CPU harness smoke pairs, with [prospective protocol](rsnn_research_integration_validation.md). Reuse original accepted capture helpers unchanged. |

Corrected implementation [Health Check 50100330490](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50100330490), job 154469941153, independently read: 1271 passed, 412 CUDA-unavailable skips, zero failures, 20 warnings (30.07 s), PyTorch 2.13.0+cu130, FP32/64 clamp gradient [0,1,1], ACCEPTED_GE. This is +107 CPU passes over CI01 main, not a workstation identity count. Runner CI 50101036652 was in progress at inspection. No workstation execution yet.

All 67/67 research paths represented. Prospective matrix: 18 main/disabled cases per device (N1 fixture definitions plus expected selection and independent seven-example validation), 8 sample, 4 gradient, 2 combined per device. Reuse disabled captures for 64 matched exact pairs, 100 native short training executions, 300 optimizer updates, below prior 128-execution ceiling. Combined sample journals additionally compared to sample-only. No real data, timing study, HPO, stopping experiment or CI02. Protocol declares residual bound for component diagnostic arithmetic before execution; actual scientific trajectory comparison is exact. The new runner requires clean exact HEAD, CI01 main/research refs, accepted lock and torch, verifies exported blobs and bounded AST/critical call expressions, requires all 1935 main test IDs to be present in candidate collection, runs one candidate full suite after exact capture pass, and writes unique ZIP plus SHA256 sidecar even on failure. Historical internal eligibility arrays are not independently materialized; existing independent oracle regressions complement capture. No exhaustive dynamic-call-path or clean peak-memory acceptance claim.

Remaining gates: review runner CPU smoke/CI; user-approved workstation execution at exact reviewed candidate; verify evidence archive checksums, source/AST, full test identities and CPU/CUDA exact pairs; review resource/lifetime scope and any unresolved compatibility; explicit PR #16 merge approval only after closure. Historical consumer reviews E04/E07, broader R03, I01/I02/I03 and deferred N experiments remain separate. No main modifications.


### Final source-review follow-up

Runner [Health Check 50101036652](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50101036652), job 154472420576, completed successfully: **1274 passed, 412 CUDA-unavailable skips, zero failures, 20 warnings** (51.46 s). ACCEPTED_GE confirmed. Includes matrix-count check and two fresh isolated CPU harness smoke pairs (combined BPTT and multi-copy delayed Bellec sample capture). This validates the runner's exercised CPU path only, not its complete controller/exports or CUDA acceptance.

Source review identified that resume parameter merging would otherwise inherit enabled sample/gradient flags from saved experiment parameters, potentially rejecting ordinary inference of a model previously trained with observations. Both entrypoints now treat the two new flags as invocation controls (default off), while explicit new CLI/NNI overrides remain supported. Four focused cases check ordinary and programmatic resume merge before any actual model loading. No changes to accepted model checkpoint, mathematical or RNG contracts. Final cumulative CI at this commit and workstation validation remain gates.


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


## Formal scientific integration closure — 2026-12-18

User accepted E4/E5 with all caveats. [Closure and evidence register](rsnn_research_integration_closure.md) is the authoritative current disposition, superseding historical pending checkboxes. E0–E5 complete; 64/64 exact CPU/CUDA pairs, 100 executions, 300 updates, 2051/2051 regressions (all 1935 baseline IDs plus 116 additions), zero failures/errors/skips; candidate 55af088c and its final CPU CI passed. RI-001–RI-017 accepted within documented integration scope, including scoped rather than exhaustive AST/caller verification. No additional runs required. Historical evidence and separately deferred E04/E07, R03, I01/I02/I03, N work, CI02 and PR #11 remain separate. Remaining: verify documentation-only descendant and its CI, explicit PR #16 merge authorization, post-merge verification, and separate authorized closure of superseded PR #13 with history preserved. Do not merge yet.
