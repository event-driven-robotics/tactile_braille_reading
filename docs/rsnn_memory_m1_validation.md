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


## Reviewed M1 acceptance — 2026-12-18

User accepted M1 within the documented scientific, environmental and performance limits. Validated candidate f70727ba729b2047b8c99107f5f367f7b52b15cd, tree ffed622536c5703045264d910dc50db2be9aaa00, production train_snn.py blob b65cda49ef117c167b5a78b27a8fe27cd56c934d. Immediate baseline 4b4b7f822baebb7f4de40c3204d72927a40bb72e / aa66488aa907ed12a09a8b654f034ebc1195f23a. Acceptance commit is documentation-only; validated source, tests, runner and historical references unchanged. PR-specific CI, verified head/base and mergeability required before merge commit; preserve implementation branch.

Evidence: results/rsnn_memory_m1/validation_20261218T192055Z_Ao4jSl.zip, retained locally and uploaded for review. Computed archive SHA256 c89ed5552bb075ba74cb0e086923ccdd7f03ec6f16662b1058af755889f69472; ZIP CRC passed and all 30 internal SHA256SUMS entries independently verified. External sidecar not supplied. Exit 0. Evidence identities:

| File | SHA256 |
|---|---|
| baseline_identity.txt | b168c354cc4e42d52f1991926140950fae4766fa5217de8ffb90e1594ea15b58 |
| candidate_identity.txt | d5fe2b63ed2b11fb844e4bcc10bcea3291d651ed258a3e20617914ee374576d4 |
| delta.txt | 7b2a2b5422094ca986f2b05e13f75fdd8430881100ea4f596e2753d01bf41b20 |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa |
| s1_baseline_identity.txt | d9696178f6a25d54462747f16a609a0d411cc6919969ff2dfec5573a244ba5ea |
| s2_baseline_identity.txt | 9406669132ebc0e90baa2100cdebc680678c1959846874f598071afd49af6bfb |
| full_count.log | c1eb3ad363ad3f86f2b1c0faeae6b112d9f56d2a549ec0df95ad16ad3c15aefa |
| full_regression.log | 13d671ee300652fae4cfef7073af3122e74a705685c538cdbdef30581ced7d2b |
| m1_count.log | 91c8381f966c99fbd23704f8efe420ceb1216665fceb2096ac8490c95e5ece33 |
| m1_focused.log | cbaedd698856c89036431a206c2d114f07549568d8dbff017721aa087174fa59 |
| memory_bellec_baseline.log | 284c224e17570dbe041fe712e6e00569745f7c64e38e716d0ddd3866b25eacdd |
| memory_bellec_candidate.log | c5f21dbbab8e0508264d6d1bd943f57fa741bd97d1b524f7b2dce8d43ea816a2 |
| memory_frenkel_baseline.log | 44f3657c26da468388b49a98c57bb08bf94fc2d7e12862c8a48bafbb8343f7e6 |
| memory_frenkel_candidate.log | 7b734aad04a0658b5f273d1557a2b32ae2f68469c3051353bef93eb1187c274c |
| memory_summary.log | 3f2f13e4d23e9af3a782d353932f660a84062485703223dc0677740d69f6c903 |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| static.log | 6bf518f2b2e835dba8c388efaa4860eab09ea988f85e4b007038fe759f8ed737 |
| baseline_m1_train_snn.py | 7eff8de03218d7b8643fe0f61a72f7613a6e846dce6cf2629ad487edb51e4452 |
| baseline_neuron_models.py | 8437403e79933ff63db896a677e2be9bfeb04224dbdfb10b32697beef0785270 |
| baseline_snn.py | e95dd8c701b8c9507dcaad049d7b423cd4539b51c826baa428e84511369ea38e |
| baseline_train_snn.py | e3d9b519bf11a2aa88b4f046a05349a6453fe2311fb373847da235ba8b336244 |
| full_regression.xml | b44946d9469d408da8c39f7c5648052bf639909107edf12bf1525023e12fbb68 |
| m1_focused.xml | 3fa93c885de24ee7680ad19b951078abafb8c442b0e5e550853d89968100ad62 |
| memory_bellec_baseline.json | 18a36c30c29f0f2d2787e53e2840823311a3e6ba72ea8684ae1931f09f5ff848 |
| memory_bellec_candidate.json | 1899c7adc9cf19a682e0b32b8327c46681a3b54d66f6c87eb05567d68a7a30fd |
| memory_frenkel_baseline.json | d77eb0feb370990d0baa3a011c1c5d0890c5046bdcf4edfcb7a2b4e4d5d126ed |
| memory_frenkel_candidate.json | 68263e0b4710df9a8b3c68967ed9317ff3a7e62c7fef82d28eb8952132d720a7 |
| memory_summary.json | 3f2f13e4d23e9af3a782d353932f660a84062485703223dc0677740d69f6c903 |

Reference exports independently reproduce Git blobs: original S1 baseline (8399ade0d3d003c6725fddbf8401756081274f1d / 20e2c9d2831f580f8df43f53b3bbaa5e3a94ecf9) train_snn.py c7ce2319108529041aff9affa52ce57083c924f0; integrated S1/S2 baseline (3d744700818b87180de984a0be6a34cc0b9c9c57 / fb22e17ae9cb3a870499fb766a99c8dac47758d1) neuron_models.py eb69f863221ff937ca9bcbb70b5c350ee37df642 and snn.py 8743141870e4cc4dcf7d7314f04dab7455161ab1; M1 baseline train_snn.py c3f126333a94f0992c3bd8934a02c485f3784ae0. Static 11/11; focused 44/44 in 18.59 s (16 native exact replay/lifetime, 8 excluded routes, 20 second-batch faults); full regression 2575/2575 in 159.66 s including all 300 S1, 128 S2 and 44 M1 cases. Both JUnit reports independently checked for unique identities and zero failures/errors/skips. Existing 20 analysis/reporting warnings. Durations incidental, not benchmarks.

Qualified external environment $HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv; Python 3.11.15, PyTorch 2.13.0+cu130, CUDA 13.0, RTX 3070 CC 8.6; pip check passed. All four fresh-process memory arms completed. Independently compared complete scientific evidence objects baseline/candidate per mode: exact forward byte hashes, gradients, masters, Adamax state, loss/accuracy, metrics, initial/selected weights and RNG.

### Measured memory results

Both Bellec and Frenkel have identical recorded allocator values. Synthetic B128 T3700 I24 H12 C6 FP32 Q8 hard reset/clamp/refractory, two full batches, no evaluation, one pair per mode. Raw byte values below; MiB = bytes / 1048576.

| Measurement | Baseline bytes | M1 bytes |
|---|---:|---:|
| First-forward entry allocated | 46150656 | 46150656 |
| First-forward exit allocated | 135260672 | 135260672 |
| First-forward cumulative peak allocated | 220845568 | 220845568 |
| Second-forward entry allocated | 135290368 | 66084352 |
| Second-forward exit allocated | 209510912 | 134621696 |
| Whole-train peak allocated | 294759936 | 220845568 |
| Whole-train peak reserved | 367001600 | 320864256 |
| Train exit allocated | 19928576 | 19928576 |

Whole-train peak allocated reduction 73914368 bytes = 70.490234375 MiB (25.07612432104748%); second-forward entry decrease 69206016 bytes = 66 MiB; peak reserved decrease 46137344 bytes = 44 MiB. Practical screen passed in both modes. All four prior history weakrefs alive at baseline second entry, all four dead at M1 entry. Prior logical and distinct storage both 68198400 bytes = 65.0390625 MiB. Logical storage is not allocator memory; do not attribute the extra 0.9609375 MiB entry difference to a named allocation without instrumentation. M1 eliminates measured excess above the first-forward peak in this workload. No universal peak or larger-H extrapolation, no runtime non-regression claim, no replicated statistical claim. Excluded BPTT/debug/extended lifetimes unchanged. No additional runs needed. M2 design review only; no M2 production implementation or experiments authorized.
