# M1 — native manual-training tensor lifetime reduction

## Revised architecture and scientific boundary

PR22 integrated at 4b4b7f822baebb7f4de40c3204d72927a40bb72e (tree aa66488aa907ed12a09a8b654f034ebc1195f23a); PR Health Check 50366231394 passed; both research branches preserved. S3a P1/P2 and S3a.2 K=8,32,64 rejected; keep original full batched readout contraction. S3b singleton softmax accepted only as scoped feasibility, not adopted. S1 and S2 remain accepted structural steps. Defer S3c–e as originally proposed. Revised order: M1 lifetime overlap, M2 direct full history allocation (separate review), S4 independent spike-count sufficient statistics, bounded readout processing, conditional lossless offload, then exact replay/recomputation only if justified. Existing eager/BPTT/evaluation/trace paths and historical R1/P5/N1/RI/CI02/S1/S2/S3 references retained.

Theoretical FP32 B128 T3700 I24 C6: one [B,T,H] history 21.680/90.332/812.988 MiB at H12/50/450; two hidden plus two [B,T,C] readout histories 65.039/202.344/1647.656 MiB. Input projection same H-dependent size; expanded inputs 43.359 MiB; each optional bool hidden recording one quarter of FP32 history; one readout 10.840 MiB. FP64 doubles floating storage. Existing S1 persistent receiver-specific hidden E = 4*B*H*(I+H) bytes (Frenkel); Bellec adds F of equal size: 0.211/1.807/104.150 MiB per set. Factorization only under accepted soft/no-clamp/no-autapse configuration. Eligibility already bounded in T; timestep interface alone does not remove observations. Recomputation requires exact original threshold representation for reset and recorded converted value for eligibility, no extra RNG, preserved counter lifecycle, fixed math/input projection and replay equivalence. CPU offload may save one history but costs two transfers (43.36/180.66/1625.98 MiB logical for voltage alone), host RAM and staging. S4 count-based monitoring independent but cannot eliminate spikes still needed by projection/eligibility; keep temporal probability sum. No memory sum is a measured peak; P5d local saving 36.779 MiB did not imply whole-training benefit. M1 addresses overlap, not removal of forward histories or proof of a performance improvement.

## Ownership and last-consumer inventory (baseline train_snn.py)

Native train batch loop 891–1165 at baseline, all branches reviewed. M1 acts only after successful batch completion, after optimizer and post-update checks, metrics, debug consumers, logging and timing bookkeeping; no cleanup on a rejected frame. Scope guard eprop and not debug and not return_extended_recs. Only the following references are removed; no layer attrs cleared.

| Local / ownership | Final consumer or lifetime | Disposition |
|---|---|---|
| readout_activity / readout_probabilities | check_activity, score reduction, grads_batch (911–973) | Drop both aliases |
| recs | complete history check and extraction (914,921,932) | Drop list, including its references |
| hidden_pre_reset_membrane_history | grads_batch 964 | Drop |
| _readout_membrane_history | unpacked but not used after checks | Drop |
| hidden_spike_history | grads_batch 965, online metrics 1019; debug 1106–1112 | Drop ordinary path only |
| hidden_refractory_mask | permuted local view 955–971; layer owns base | Drop local view, never layer attr |
| layer refractory_rec/clamp_rec/threshold_rec/ref_per_tensor | same-forward gradients, accepted publication, layer/copy/eval contract | Retain |
| expanded_input_history, probability/voltage/spike/gate permutes | call-scoped grads_batch arguments; no local persistent view except refractory | Unchanged |
| input_math_weights/recurrent_math_weights/readout_math_weights/same_forward_expanded_inputs | same-forward handoffs, explicitly deleted 975 | Unchanged |
| eprop_weight_sink/eprop_input_sink/forward_kwargs | popped lists, empty after successful gradient; debug diagnostics separate | Unchanged |
| x_local/y_local | input/target, score/metrics, debug; overwritten by next loader iteration | Retain; separate input lifetime scope |
| one_hot_targets, grad_targets, bits, eprop_mode | small labels/config or master aliases | Retain; not full histories |
| class_scores/class_log_probabilities/classification_loss/training_loss | score/loss/check/report, no manual graph | Retain |
| batch_correctness, regularizer placeholders, loss_components, online_metrics.batches | compact detached metrics and epoch aggregation | Retain |
| masters, weight lists, optimizer and telemetry | persistent model/optimizer/epoch state | Retain |
| debug_h2/h2_sample/debug_out_weights/forward_diagnostics/hidden_spike_counts | first-batch debug snapshots and views | Excluded, retain exact existing behavior across all debug batches |
| BPTT regularizers/parts/master_weights/graph-bearing losses | autograd, optional telemetry, debug | Excluded; untouched |
| batch timings, counters, progress, callbacks, RNG generators, model selection | epoch and training lifetime | Retain |
| optional extended recs | eager five-history path | Excluded, unchanged |

Manual gradient loop and public forward remain byte-identical. New guard after batch_seconds bookkeeping drops all six history aliases plus refractory view. No empty_cache, forced GC, sync, tensor copying, projection/softmax changes or altered failure precedence. External hooks may retain their own tensors; not a universal ownership guarantee. Previous layer-owned recordings can survive into next forward by design; no rollback on failure. No M2, replay, offload, S4 or interleaving.

## Validation gate

Immutable M1 baseline train_snn.py blob c3f126333a94f0992c3bd8934a02c485f3784ae0. Static source exact restoration check and compile. Focused 44 cases: 16 ordinary CPU/CUDA FP32/64 Bellec/Frenkel, two configs (metric/no-metric, full/delayed, one/two copies, unquantized/Q8, reset/clamp/autapse/refractory and frozen family); 8 excluded routes debug, extended, two BPTT modes; 20 second-batch failures (activity, handoff, post-eligibility, preupdate, postupdate). Actual native builder and train, weakrefs only at next forward and both epoch eval entries; require previous refs dead for candidate ordinary path and alive for baseline/excluded, no forced collection. Layer-owned attrs retained through first evaluation entry. Exact frozen byte hashes, tensor metadata, optimizer state, forward values, diagnostics, RNG, losses, metrics, callbacks and selection; exclude timing values (keep batch count). Expected rejected-frame traceback may retain tensors, not a cleanup guarantee. On qualified runner, all prior S1/S2 exports retained, plus M1 pinned train export. Focused 44 and cumulative 2575 (2531+44), zero skips/errors/failures. Ordinary CI can run candidate checks without pinned source, CUDA cases skip if unavailable. No numerical execution performed at preparation.

Memory screen only after static and numerical gates: one pair per manual mode, fresh serial processes, synthetic B128 T3700 I24 H12 C6 FP32 Q8 hard reset/clamp/refractory, two full training batches, one epoch, no evaluation or held-out access; same seeds and config. Not a research training experiment, no timing campaign. Reset allocator peak once before native train; synchronize at entry/exit of forward and train for diagnostics, record live allocated/reserved, uninterrupted peak allocated/reserved, unique storage and logical bytes, weakref status. Compare exact scientific evidence across arms. Report second-forward entry decrease and whole-training peak separately, no sum of phase peaks. Prospective practical screen: >=5% lower whole-train allocated peak in at least one mode, neither >5% higher; a single pair per mode is descriptive, not replicated significance or general performance claim. Even if screen fails, report observed local release separately and ask retention decision. No runtime non-regression claim; no timing benchmark, no H450, no repeated runs unless separately approved. Stop at acceptance review.
