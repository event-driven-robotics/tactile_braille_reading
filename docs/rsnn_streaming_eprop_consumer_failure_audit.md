# Streaming e-prop — consumer and failure-path audit (S0d)

2026-12-18; design only, pending review. Source pin d6ced7220c430dd820279c274907b3f8477a802f, tree 80de4894615eeb79c3aafaf5c5675d5f7d0c8dd4, successful post-merge Health Check 50289229581. S0c accepted and recorded at 0aa965c252e694753930748eca17a7b927f47106. See [finite-sum oracle](rsnn_streaming_eprop_finite_sum_oracle.md), [timestep contract](rsnn_streaming_eprop_timestep_contract.md), [backlog](rsnn_post_integration_design_backlog.md). No source/reference promotion, production change or execution. This is a static audit of the native transaction and named consumers, not a proof of an exhaustive dynamic call graph. Full-tree literal caller inventory remains a closure gate below.

## Caller and ownership boundaries

| Consumer / pinned anchors | Required contract | Initial disposition |
|---|---|---|
| CLI scripts/braille_reading_rsnn.py:1298,1325–1341; NNI utils/nni_braille_reading_rsnn.py:1437,1465–1481 | build_and_train, final selected-model evaluation; NNI model callback and repetition callback | unchanged external APIs and reporting; no HPO changes |
| utils/train_snn.py:269,594–608,812–1035 | native training, complete forward, manual histories, same-forward handoffs, one update | private manual backend only; S1 extracts eligibility using unchanged histories |
| utils/train_snn.py:1343–1488 | standalone grads_batch, time-major inputs, optional grad_targets/gates/thresholds, in-place accumulation, frozen None, all-frozen early return, final diagonal clearing | preserve signature, validation order, return None and standalone partial-error semantics; do not generalize native transaction changes to public helper |
| utils/snn.py:109–254 | public batch-major forward returns 3 or 5 aligned histories; BPTT graph, manual probabilities, diagnostics and sinks | unchanged; retain eager path |
| utils/neuron_models.py:511–675,918–1102 | public layer compute_activity; spike, voltage and optional drive histories; recorded threshold/masks/counters | unchanged public path, functional private state only later |
| utils/train_snn.py:1019–1035; utils/classification_metrics.py:70–163 | pre-update scores, targets, full hidden history; sample metrics, ties, entropy, NLL, full-trial spike counts | retain original metric inputs until S4; no altered temporal reductions |
| utils/train_snn.py:900–911,1028–1035,1039–1139 | debug first batch pre-update projection and quantized weight clones, later debug gradients/optimizer/master quantization, input and hidden reductions | conservative eager route for debug or extended-history request; preserve original logging and post-update diagnostic order |
| utils/train_snn.py:1190–1285 | epoch weight telemetry, fixed-weight evaluation, validation selection, model copy, callbacks | unchanged lifecycle; no extra inference or RNG |
| utils/weight_telemetry.py:10–73 | initial/epoch-end master and codebook snapshots, active topology metrics | unchanged; independent of step histories |
| utils/gradient_telemetry.py:13–93 | BPTT only; rejects manual mode when interval nonzero | excluded; preserve rejection |
| utils/validate_snn.py:44–179 | purpose-specific evaluation, recomputes probabilities from membrane for e-prop, expected/discrete metrics, deferred tie draws, complete sample coverage | eager unchanged, no altered RNG or additional forward |
| utils/validation_samples.py:13–110; validate_snn.py:150–178 | selection-only sample journal, ordered encoded source IDs, target/class/data identity, score/stat arrays, contiguous epoch records | unchanged; callback after complete evaluation; no claim of rollback for I/O failure |
| utils/validate_snn.py:180–239 | aligned classification capture: five histories, thresholds, refractory masks, scores, predictions, inputs and labels, trace-v2 metadata | eager unchanged, copy before next forward |
| utils/validate_snn.py:585–680 | separate full trial trace replay, six ordered NumPy batch lists, independent scope, ignores delayed output | eager unchanged |
| utils/rsnn_trace.py:10–196; utils/rsnn_checkpoint.py:114–431 | trace schema/validation, scientific config and master-only checkpoint capture/restore | unchanged; no streaming state serialized |
| utils/train_snn.py:1586–1613 | scientific copy fresh weight leaves, reset counters, clear known histories, reject unclassified tensor attributes | batch-local private state, not persistent layer tensor attributes |
| P4 reference probe, RI validation, CI02 matched validation | wrappers around training.run_snn/grads_batch, check_update_inputs, validation.run_snn, full threshold/refractory/clamp snapshots | retain eager hooks; prospective separate candidate trace adapter, never rewrite historical evidence |

## Transaction and failure boundaries

Native order at train_snn.py:812–1035: normalize supervision and mode; clear stale frozen grads; construct named shuffle/training_noise/train_loader streams; check batch before optimizer.zero_grad(); forward under rng_scope(noise=...) and no_grad; check_activity again; derive supervised scores; verify one mathematical weight and expanded-input handoff each; consume exact proxies and masks/thresholds; grads_batch; release handoff references; monitoring loss; collector/expected correctness; check_update_inputs; exactly one Adamax step; post master and optimizer checks; debug/accounting. Epoch completeness, metrics, fixed-weight evaluation, validation journal, selection copy, epoch callback then model callback follow. No test-set selection. Final entrypoints catch training/evaluation faults, record failure and re-raise (CLI 1308–1311,1346–1348; NNI 1448–1451,1486–1488). RNG manifest written after successful training. Existing integrity module explicitly states failure is rejection, not rollback.

| Boundary | Current behavior | Future private streaming requirement |
|---|---|---|
| Precision/config/input/target | require_precision FP32/64 only, no autocast; check_batch validates nonempty [B,T,I], target long/range, grid, finite input; before zero_grad | keep same ordering; do not promise gradients unchanged after zero_grad |
| Master/config/quantization/projection | run_snn checks topology, dtype, shapes, all masters including frozen, finite layer/config, input and input projection; quantizes once per family; expands input once | retain same-forward fixed matrices, expansion and projection; preserve original failure categories/order |
| Hidden forward | raw unclamped drive, threshold-relative membrane, post-reset state and synaptic drive checked over whole sequence; flags accumulated without per-step host sync; counter mutated in place; history attrs published only after hidden integrity passes | carry equivalent named per-step finite evidence and coverage, preserve raw drive even if clamp masks overflow, no earlier host sync or extra draw; do not publish partial gradients |
| Readout forward | finite readout projection, full membrane/probability history; check_activity checks shapes, count 3/5, widths, dtype, finite histories and existing thresholds/counters | preserve all checks and order; same kernel shape initially; no assumptions of probability or score equivalence |
| Handoffs | only no-grad manual, empty destinations; appended after successful run_snn activity check; train requires exactly one each | no stale/missing/duplicate handoff or requantization; private state lifecycle; release proxy references before step |
| Eligibility helper | validates modes/config/history shapes, gate/threshold requirements, supervision before allocating targets; later validation can occur after gradients initialized; chronological accumulation and final diagonal clearing | S1 preserve public standalone behavior; S3 native private accumulators until completed forward and handoff acceptance; no partially visible gradients after failed forward |
| Scores/loss/metric | scores from original temporal_sum(classification_window); loss log_softmax then NLL; metric collector update BEFORE check_update_inputs, may mutate collector before later failure | retain original order; no new observation publication on incomplete forward; no claim of full collector rollback |
| Pre-update | require all trainable gradients present; finite scores/loss/gradients; check Adamax group values and existing state | no optimizer step on any earlier failure; preserve checks |
| Optimizer/post-update | one step, then check masters and complete optimizer state; failure after step may leave changed weights/moments | reject run, do not claim atomic rollback; no next batch or accepted epoch record |
| Epoch | earlier batches may have updated before incomplete epoch detected; summary can mutate history before validation failure; sample writer precedes selection copy and epoch callback | preserve failure visibility; prior completed records may exist; do not claim epoch atomicity |
| Evaluation/capture | per-batch errors re-raised; full coverage required; diagnostics/capture dict may have been mutated before later fault; sample callback only after complete evaluation checks | keep eager semantics; no partial successful accuracy, no new transactional guarantees |
| Persistence | exclusive sample/epoch journals; write may fail, previous records remain; failure manifest identifies repetition/stage | preserve failure handling and existing artifact schema; no rollback promise |

### RNG and state after failure

utils/neuron_models.py:83–99 uses one CPU/default-dtype scalar Gaussian per spiking-layer step when enabled and nonzero; no draws otherwise. Native training supplies named private CPU generator. rng_scope restores context roles in finally, NOT generator bytes. A late finite flag failure currently consumes the completed hidden-loop draws; an earlier exception may consume only a prefix. Refractory state may mutate before failure; prior diagnostic history attrs can remain if failure precedes publication. Do not clear/restore them silently and claim equivalence. Successful full-capacity counter reset and active slice update (842–885) must be retained. Initial streaming should preserve failure boundary ordering and draw count wherever feasible; record state at injected fault and distinguish failed-run rejection from rollback. Any proposed changed failure ordering/RNG consumption needs explicit review before S3. No new layer tensor attrs.

## S4 statistics and S3 integrity evidence

Keep supervised probability history and original reduction (FP32/64; promote floating reductions beyond 2^24 steps). Binary spike counts per sample/neuron are mathematically exact in FP32 up to 2^24 steps, but dtype/reduction and subsequent FP64 neuron mean must match original. Debug sums over sample/time axes are separate reductions. Do not replace full history consumers with a global mean. Keep full recording/debug route initially. Aggregate finite flags by named boundary with expected coverage T and shape/dtype/device checks; include thresholds, counters, raw/pre-reset/reset/drive/readout, expanded inputs and proxies as currently checked. No new check or earlier host synchronization silently changes failure ordering; document any stronger prospective check separately. S04 projection and S05 softmax shape changes remain exact-first independent gates.

## Prospective targeted validation (not authorized to execute)

Reuse existing test_rsnn_integrity, test_rsnn_p5d_synaptic_history, test_rsnn_p5e1_weight_reuse, test_rsnn_p5e2_input_reuse, test_rsnn_rng_contract, test_rsnn_monitoring, test_validation_samples, test_rsnn_ci02_clamp and S0c oracle. P5 tests already check same-forward freshness, handoff guards, release, missing input handoff and nonfinite drive rejection before optimizer. RI/P4 hooks record actual histories/gradients and RNG; do not treat them as observing a new private path without adapter.

- F01: fault before zero_grad vs after zero_grad vs late hidden/readout forward; inspect grad None/values, master and moments, counter/history visibility and RNG bytes. No update after rejected forward.
- F02: missing/duplicate/stale same-forward input or weight, incomplete T, wrong shape/dtype, invalid raw drive hidden by clamp; preserve fail-closed boundaries and no extra draws.
- F03: intermediate eligibility fault and final missing/nonfinite gradient; private accumulator never published before forward acceptance. Compare standalone public helper separately.
- F04: preexisting Adamax invalid state vs fault after step; assert update count and rejection, not rollback.
- F05: full/partial batch and next-batch reset, frozen combinations, quantized proxy/master identity; compare exact scientific snapshot and no tensor retention beyond accepted lifecycle.
- F06: metric/debug/extended trace requests, selection/journal/callback failure and ordered source IDs; eager fallback and absence of additional forward/RNG; previous records may persist.
- F07: later S4 count-based adapter exact per-neuron/sample metrics, ties, absent-class NaNs, delayed scores vs full-trial spikes; retain diagnostics schemas.
No additional broad matrix until gap confirmed; use existing independent tests, focused fault injections and exact candidate/eager comparison. No performance campaign or new tolerance.

## Coverage limitation and closure gate

The immutable recursive Git tree was retrieved (358 entries, not truncated). Native paths and named consumers above were inspected directly at pin; targeted test and probe caller inventories were inspected. A connector call attempting to scan all top-level Python sources exceeded its tool-call limit. Full tracked Python/notebook/shell caller census, including legacy research probes, aliases and external callers, is therefore not certified. Before S0d closure, capture a read-only immutable-tree grep on HomeStation (no checkout, tests or experiments):

    cd "$HOME/code/tactile_braille_reading"
    pin=d6ced7220c430dd820279c274907b3f8477a802f
    test "$(git rev-parse "$pin^{tree}")" = 80de4894615eeb79c3aafaf5c5675d5f7d0c8dd4
    git grep -n -I -E 'run_snn|grads_batch|compute_activity|check_activity|ClassificationMetrics|capture_classification|get_network_activity|compute_classification_accuracy|build_and_train|_eprop_(weight|input)_sink|refractory_rec|clamp_rec|threshold_rec|copy_layers|return_extended_recs|forward_diagnostics' "$pin" -- '*.py' '*.ipynb' '*.sh'

Classify results by native/standalone/evaluation/export/test/probe/legacy and inspect unexpected direct imports or monkeypatch wrappers. Static grep cannot prove external/dynamic caller absence. S0d native design audit recorded; exhaustive static caller census and explicit user acceptance pending. S1 not authorized. Preserve qualified environment and all historical refs. No tests or experiments executed.
