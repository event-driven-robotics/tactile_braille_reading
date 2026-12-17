# N1a — Static semantic naming and readability audit

**Reviewed 2026-12-17.** P5 accepted production pin bf71ca9397a97c00e30552bf85658324b04344da; scientific authority R1 e49821cb75b5a862a5d229a7efc80fb40e5a36eb. [P5 closure](rsnn_performance_p5_closure.md) and [post-P5 review](rsnn_post_p5_work_packages.md). User requested e-prop emphasis and individual renames, one at a time to reduce errors/confusion. This document is N1a inventory and proposal; no production edits, tests or experiments in N1a. Subsequent naming-only changes should be separately reviewable one identifier at a time. P6 remains blocked.

## Method and coverage

Static inspection of the pinned neuron_models, snn, train_snn, validate_snn, classification_metrics, data_loader, rsnn_connectivity, rsnn_checkpoint, rsnn_trace, rsnn_rng, rsnn_integrity and weight_telemetry modules. Cross-checked standalone and NNI entrypoints, controlled runner and HPO backbone, checkpoint migration, circuit export, representative e-prop/neuron/P5/checkpoint/monitoring/data/metric tests and historical probes at closure 5578d7e. Source line anchors below are to the P5 production pin, not the moving branch. This is a prioritized semantic and compatibility inventory, not proof of exhaustive repository-wide lexical references (dynamic callers, external users, untracked configs, notebooks and historical data were not enumerated). Before each implementation, search all tracked callers and introspection patterns for that specific identifier; no broad substitution. Keep original P5 evidence and historical harnesses intact.

## Living inventory and decision register

This document is the working source of truth for N1. The inventory below is editable: add newly identified bindings, refine proposed names and definitions, consolidate duplicates, or mark entries KEEP / DEFER / REJECT when deeper analysis warrants. Keep stable IDs and retain a short decision trail rather than silently deleting a reviewed entry. A listed name is a candidate, not an instruction to rename it. Conventional mathematical symbols (especially psi, beta, kappa, t, B, T, I, H, C) should be kept when their mathematical meaning is clearly defined; only change them if a specific ambiguity justifies it. The user confirmed the overall audit direction and this selective approach on 2026-12-17.

Status defaults to PROPOSED for actionable entries below, KEEP for explicit keep decisions, and DEFER for protected public/config/schema changes. Implementation is one approved binding at a time; stop for review before the next. Static-verified is not runtime-validated. Record accepted/rejected/changed decisions here without modifying historical P5 evidence.

| ID | Binding | Decision / status | Evidence / next action |
|---|---|---|---|
| E01 | pre -> state_derivative_traces | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | 971ab851610804e90489ceab1c65b7a4f57a2757; utils/train_snn.py grads_batch only; 12 NAME tokens on 8 lines, full source reverse substitution exact, inverse AST equal, both function texts compile, no training or imports executed; representative tests/probes reviewed for local introspection, none found |
| E02 | filtered -> filtered_eligibility_traces | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | ec1be45c12f664de41c7010fb59c4f2bcd16a1af; grads_batch only; 6 NAME tokens on 5 lines; inverse AST and reverse full source exact; both function texts compile without execution | 
| E03 | bar_z -> filtered_hidden_spikes | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | f89c620f3473c7e7b40c393b183414048c15c2b5; grads_batch only; 4 NAME tokens on 3 lines; inverse AST and reverse full source exact; both function texts compile without execution |
| E04 | q -> presynaptic_activity | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | d4b71558246c380f29305f06ae9103c374e77776; grads_batch only; 3 NAME tokens on 3 lines; inverse AST and reverse full source exact; both function texts compile without execution |
| E05 | learning -> hidden_learning_signal | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | 34797c8ed7fdf33e5395888d79cba8f33c7de0b7; grads_batch only; 4 NAME tokens on 4 lines; inverse AST and reverse full source exact; both function texts compile without execution |
| E06 | post -> surrogate_weighted_learning_signal | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | d9b0a76e8fd8491e4e3b9fcb4bd71308677bdaa4; grads_batch only; 3 NAME tokens on 3 lines; inverse AST and reverse full source exact; both function texts compile without execution |
| E07 | err -> class_error | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | 1753e6a46a94aa27cefaadf4e3e56760ad5f4a75; grads_batch only; 3 NAME tokens on 3 lines; inverse AST and reverse full source exact; both function texts compile without execution |
| E08 | local -> local_state_derivative | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | e7a67202c876921b1754ba6a2f7a9861b68f9309; grads_batch only; 2 NAME tokens on 2 lines; inverse AST and reverse full source exact; both function texts compile without execution. Replaces original receiver_state_derivative proposal to cover both representations accurately. |
| E09 | targets -> gradient_targets | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | 18078925e0b64329f651e077cd909b292e482d84; grads_batch only; 9 NAME tokens on 9 lines; inverse AST and reverse full source exact; both function texts compile without execution. Existing grad_targets argument preserved. |
| E10 | active -> trainable_families | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | 76a6dcbc02b7bec3156f53b7e9bf2a2693b8a80a; grads_batch only; 21 NAME tokens on 17 lines; inverse AST and reverse full source exact; both function texts compile without execution. |
| E11 | yt_float -> one_hot_targets | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | 5fa3914296ea869ef6a1da30c9e30a117c684942; grads_batch only; 2 NAME tokens on 2 lines; inverse AST and reverse full source exact; both function texts compile without execution. Replaces original one_hot_targets_float proposal; yt argument preserved. |
| E12 | self_weight -> autaptic_math_weights | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | 339fa20e4188ae8a26bd451332c046c40111ac30; grads_batch only; 3 NAME tokens on 3 lines; inverse AST and reverse full source exact; both function texts compile without execution. |
| E13 | z_prev -> previous_hidden_spikes | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | d64009de895ff7346bd1e3fa3f3b7ff623cb0684; grads_batch only; 5 NAME tokens on 5 lines; inverse AST and reverse full source exact; both function texts compile without execution. |
| E14 | z_t -> current_hidden_spikes | APPROVED, IMPLEMENTED, STATIC-VERIFIED; runtime validation pending | e1d2fda0134e2704819236040e7ff451e693b106; grads_batch only; 3 identifier occurrences on 3 lines; reverse full source exact; signature and all operations unchanged. |
| E15 | ref -> refractory_mask_t | PROPOSED, not implemented | Next individual review; no automatic continuation |
| E22/E26 | psi, beta, kappa, t and dimension symbols | KEEP by default when defined | User endorsed selective naming; revisit only with concrete ambiguity. psi_prev remains a separate candidate if justified. |

E01 static check: source at pre-rename head matched accepted P5 blob 13b1fa66b6480198d01f19d7512bb663bfd5f401; new blob 9bb385e4a36e556f4118fd32cb0a2e3e9114f381. A locally reconstructed exact function matched remote text lengths and FNV-1a fingerprints before/after; Python tokenize confirmed 12 NAME replacements, and AST reversal and compilation passed. External dynamic introspection not exhaustively ruled out. No pytest, CUDA, timing or other experiments run. P5 pin and R1 unchanged; later runtime validation requires separately approved budget.

E02 static check: predecessor source blob 9bb385e4a36e556f4118fd32cb0a2e3e9114f381; new blob 194efab89797bec77aba781da40f1acba3021b96. All six occurrences are the same local binding inside grads_batch. Full source reverses byte-for-text exactly; no collision, signature or outside-function change. Reconstructed function text matched remote lengths and FNV-1a fingerprints before/after (7283/7397 characters, 50f0eba4bcedc2ef/5d0a80ec3adcac61); Python tokenize confirms exactly six NAME-token changes, inverse AST matches, both compile without executing. Representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. Bellec-only allocation, recurrence and input/recurrent gradient contractions unchanged. E01 and E02 are pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E03 static check: predecessor source blob 194efab89797bec77aba781da40f1acba3021b96; new blob 48259ed96d335abbd8599fd100024485d97e083c. All four occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (7397/7465 characters, 5d0a80ec3adcac61/14f2d11ee85e256b); Python tokenize confirms exactly four NAME-token changes, inverse AST matches, both compile without executing. Representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. Readout-active conditional allocation, decay recurrence, and readout gradient contraction unchanged for both learning modes. E01 through E03 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E04 static check: predecessor source blob 48259ed96d335abbd8599fd100024485d97e083c; new blob 5facc8f76164184916fb287c329eec188f6b47fe. All three occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (7465/7522 characters, 14f2d11ee85e256b/3cc55874251fbb98); Python tokenize confirms exactly three NAME-token changes, inverse AST matches, both compile without executing. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. Input x[t] and recurrent z_prev selection, factorized and receiver-specific state derivative recurrences, broadcasting and execution order unchanged. E01 through E04 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E05 static check: predecessor source blob 5facc8f76164184916fb287c329eec188f6b47fe; new blob 9d5a809b3e0f6d422ec714f391144c7de08f0650. All four renamed occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (7522/7578 characters, 3cc55874251fbb98/f3bbe50a26937010); Python tokenize confirms exactly four NAME-token changes, inverse AST matches, both compile without executing. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. Readout-weight projection, Frenkel surrogate weighting and both Bellec hidden-weight gradient contractions unchanged. E01 through E05 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E06 static check: predecessor source blob 9d5a809b3e0f6d422ec714f391144c7de08f0650; new blob 976b90edd61bce9ab9cbd57dc0b25de46dd0a370. All three renamed occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (7578/7668 characters, f3bbe50a26937010/4b5e27ef0f6bde74); Python tokenize confirms exactly three NAME-token changes, inverse AST matches, both compile without executing. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. Frenkel surrogate weighting and both hidden-weight gradient contractions unchanged. E01 through E06 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E07 static check: predecessor source blob 976b90edd61bce9ab9cbd57dc0b25de46dd0a370; new blob b16cce0c3ace340ec0b8425326850c94a41fe1fc. All three renamed occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (7668/7692 characters, 4b5e27ef0f6bde74/319c96fd747702a2); Python tokenize confirms exactly three NAME-token changes, inverse AST matches, both compile without executing. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. The probability-minus-target subtraction, hidden learning signal projection, and readout gradient contraction are unchanged. User requested moving on after E06, interpreted as approval of the next individual rename E07. E01 through E07 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E08 static check: predecessor source blob b16cce0c3ace340ec0b8425326850c94a41fe1fc; new blob ecac2f47d415350837d4a146817932178a0190da. Both renamed occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (7692/7726 characters, 319c96fd747702a2/078cc596bc4b3efc); Python tokenize confirms exactly two NAME-token changes, inverse AST matches, both compile without executing. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. The original comments and docstrings, unsqueeze view, conditional selection, surrogate multiplication and Bellec filtering recurrence are unchanged. The user explicitly approved local_state_derivative instead of receiver_state_derivative, avoiding an implication of receiver-specific storage in the factorized case. E01 through E08 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E09 static check: predecessor source blob ecac2f47d415350837d4a146817932178a0190da; new blob 526306efb8bf528a73ee39aeefdd9815d638e2b5. All nine renamed occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (7726/7807 characters, 078cc596bc4b3efc/73bf83eaf9a07e33); Python tokenize confirms exactly nine NAME-token changes, inverse AST and argument AST match, both compile without executing. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. The grad_targets keyword, selection and identity of gradient destinations, requires_grad checks, initialization, all five accumulation expressions, and final recurrent diagonal masking are unchanged. E01 through E09 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E10 static check: predecessor source blob 526306efb8bf528a73ee39aeefdd9815d638e2b5; new blob 3128577b7c8e465a22ec684aa565981fd4e32059. All 21 renamed occurrences are the same local binding inside grads_batch. The initial expected-count guard rejected 20; recount identified all 21 occurrences before any source commit. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (7807/8059 characters, 73bf83eaf9a07e33/4e1bba86fc130800); Python tokenize confirms exactly 21 NAME-token changes, inverse AST and argument AST match, both compile without executing. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. The requires_grad tuple, family ordering, all allocation and gradient gates, frozen-family handling, autaptic conditions and recurrent diagonal masking remain unchanged. E01 through E10 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E11 static check: predecessor source blob 3128577b7c8e465a22ec684aa565981fd4e32059; new blob 6471af9e0aae4a0494d4807d51f96b99f4cf6c1f. Both renamed occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (8059/8073 characters, 4e1bba86fc130800/0dcdb805a77ec58c); Python tokenize confirms exactly two NAME-token changes, inverse AST and argument AST match, both compile without executing. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. The original yt argument, one-hot target dtype conversion, target lifetime and class_error subtraction are unchanged. The user explicitly approved one_hot_targets instead of one_hot_targets_float because the cast is evident at assignment. E01 through E11 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E12 static check: predecessor source blob 6471af9e0aae4a0494d4807d51f96b99f4cf6c1f; new blob 188f67ff5cc3251e94964da8fb6b4b29aa9ac559. All three renamed occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (8073/8103 characters, 0dcdb805a77ec58c/f4b707324486da8d); Python tokenize confirms exactly three NAME-token changes, inverse AST and argument AST match, both compile without executing. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. The mathematical recurrent weight diagonal view, autapse guard, soft-reset and hard-reset Jacobian expressions, tensor lifetime and gradient accumulation are unchanged. E01 through E12 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E13 static check: predecessor source blob 188f67ff5cc3251e94964da8fb6b4b29aa9ac559; new blob 61a5b656394373a3887d9040d189a8fe6fad3731. All five renamed occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Locally reconstructed before/after function texts matched remote character counts and FNV-1a fingerprints (8103/8183 characters, f4b707324486da8d/fbd71086a344638f); Python tokenize confirms exactly five NAME-token changes, inverse AST matches, both compile without executing. Independently repeated cumulative static verification from E01 through E13, matching every recorded intermediate function fingerprint, verifying each NAME-token replacement count, inverse AST equality and compilation. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. The zero initialization, hard-reset and autaptic Jacobian expressions, delayed recurrent source, and end-of-timestep assignment are unchanged. E01 through E13 pending later grouped runtime verification; no pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

E14 static check: predecessor source blob 61a5b656394373a3887d9040d189a8fe6fad3731; new blob 8a3c813d733fdd9b18711429dd7c7e9696fd3f09. All three renamed occurrences are the same local binding inside grads_batch. Full source reverses exactly; no collision, signature or outside-function change. Remote function character counts and FNV-1a fingerprints (8183/8237 characters, fbd71086a344638f/8c290619c1b176fa) recorded. Seven representative e-prop tests and P4/P5 probes checked for local-variable introspection; none found, not an exhaustive external/dynamic caller audit. The current spike indexing, filtered spike recurrence and end-of-timestep assignment are unchanged. Static verification here is source-level; runtime validation remains pending. No pytest, training, CUDA or timing run. R1 and accepted P5 pins unchanged.

## Mathematical vocabulary and naming policy

| Symbol / term | Definition in accepted implementation |
|---|---|
| B, T, H, C | Batch, time steps, hidden neurons, classes; use conventional short dimension symbols in local mathematical functions |
| I0, I | Base input feature width and expanded width I=I0 times input copy count; distinct from physical taxel count; grads_batch I is expanded |
| Forward histories | Batch-major [B,T,F]; manual grads_batch time-major [T,B,F]; target IDs [B], one-hot [B,C], class scores [B,C] |
| x[t], q[t] | Expanded input [B,I]; presynaptic contribution is input at t or hidden emitted spikes at t-1 [B,H] |
| u[t-1], u[t] | Previous/next post-reset membrane state [B,H] or [B,C] for spiking layers |
| raw drive, v[t] | Unclamped integrated membrane drive; v is after optional clamp, before reset, same-step threshold comparison; recorded hidden membrane is v, not u |
| theta, psi[t] | Nominal or same-forward realized scalar threshold (one scalar per timestep), surrogate derivative evaluated on recorded v and gated by refractory; separate clamp gate in state trace |
| z[t], reset spike | Actual emitted spike after refractory suppression; detached z used for reset (not a different stochastic event); z[t-1] drives recurrence |
| alpha | Synaptic decay factor, zero disables synapse dynamics |
| beta, kappa | Hidden and readout exponential membrane decay factors in manual e-prop; linear BPTT uses decrement dt/tau instead, so beta is mode-dependent elsewhere |
| pre | Local membrane state derivative trace per input/recurrent family, [B,width] only for soft reset/no clamp/no autapses, otherwise [B,H,width]; not full eligibility after multiplication by psi |
| instantaneous eligibility | psi times local state derivative (Frenkel uses it); Bellec filters that product, shape [B,H,width] |
| filtered / bar_z | Bellec filtered hidden eligibility, vs filtered emitted hidden spikes [B,H] for both modes' readout gradient |
| error, learning signal | Per-step readout probability minus one-hot target [B,C]; projected through same-forward mathematical readout weights into hidden learning signal [B,H]; Frenkel combines psi times learning signal |
| supervision | K final supervised steps or full trial; causal states start at t=0 regardless, no truncated forward or per-step weight update |
| W, Q(W), M*Q(W) | Floating master, quantized mathematical proxy (identity when disabled), masked active connectivity; autaptic diagonal needs pre-mask mathematical recurrent weight when allowed |
| scores / probabilities | Sum of emitted readout spikes (BPTT) or per-timestep membrane softmax probabilities (e-prop) over supervised window; softmax over scores for monitoring is different from per-timestep probability |
| loss | BPTT classification plus regularization objective, e-prop reported classification NLL is monitoring only and not the manual gradient's loss derivative |
| indices / units | Internal taxel, channel, feature, class, neuron, timestep IDs zero-based; source base explicit; seconds for event times/time_step/tau; ms for time_bin_size/max_time and configured refractory ms; integer realized refractory steps. Explicit legacy/metadata repetition conventions unchanged |
| noise | Configured threshold noise percent (legacy weight_distribution/threshold_noise_std); layer weight_variance stores converted absolute standard deviation, not weight variance; preserve percentage versus absolute scale |

Naming rules: meaningful semantic nouns, consistent suffixes _history, _state, _mask, _steps, _ms, _s, _probabilities, _scores; use conventional symbols such as B/T/H/C, t, beta, kappa, psi where defined in a compact mathematical derivation. Never use 'spikes' for e-prop probabilities, 'effective weights' indiscriminately for masters/proxies/masks, 'eligibility' indiscriminately for pre-psi state traces, or 'gradient loss' for monitoring NLL. Prefer exact terminology over verbosity. Preserve variable scope, reference lifetime, evaluation order, all operations and signatures. No alias assignments merely to rename a local if a direct identifier substitution is possible.

## A. E-prop — highest priority, one identifier per change

Anchor utils/train_snn.py:1307–1438 (grads_batch); training caller at 875–1003. Priority H/M; L = local binding, K = keyword API, S = shared/serialized. Each local proposal refers to a specific binding, not all textual occurrences. Shapes are per timestep unless marked history.

| ID | Existing | Proposed / keep | Meaning and shape | Priority / boundary |
|---|---|---|---|---|
| E01 | pre | state_derivative_traces | two families, pre-psi membrane derivative, factorized [B,width] or receiver-specific [B,H,width]; None if frozen | H L |
| E02 | filtered | filtered_eligibility_traces | Bellec-only [B,H,width] for each active hidden family | H L |
| E03 | bar_z | filtered_hidden_spikes | [B,H] readout trace for both modes, not filtered eligibility | H L |
| E04 | q | presynaptic_activity | x[t] or z_prev, [B,width] | H L |
| E05 | learning | hidden_learning_signal | error projected via w_out, [B,H] | H L |
| E06 | post | surrogate_weighted_learning_signal | Frenkel psi*learning, [B,H] | H L |
| E07 | err | class_error | probability minus one-hot, [B,C], not monitoring loss gradient | H L |
| E08 | local | local_state_derivative | [B,1,width] broadcast view or [B,H,width]; avoid claiming materialized receiver dimension in factorized case | H L |
| E09 | targets | gradient_targets | ordered master-shaped gradient destinations; unquantized default alias; not class targets | H L |
| E10 | active | trainable_families | tuple of 3 bools input/recurrent/readout; distinct from active connectivity | H L |
| E11 | yt_float | one_hot_targets | [B,C] cast to x.dtype | M L |
| E12 | self_weight | autaptic_math_weights | diagonal [H] of w_rec when autapses permitted | H L |
| E13 | z_prev | previous_hidden_spikes | [B,H], zero initial, delayed recurrent source | M L |
| E14 | z_t | current_hidden_spikes | [B,H], current emitted spikes | M L |
| E15 | ref | refractory_mask_t | [B,H] or None, true suppresses derivative | H L |
| E16 | theta | realized_threshold_t | scalar or None; keep theta if paired with explicit glossary | M L |
| E17 | nominal | nominal_threshold | float | M L |
| E18 | soft | soft_reset | bool | M L |
| E19 | factorized | factorized_state_trace | bool soft/no clamp/no autapses; not algorithm name | H L |
| E20 | local_coefficient | local_state_jacobian_factor | scalar or [B,H,1], shared by active families | M L |
| E21 | jacobian | keep | [B,H], local autaptic membrane derivative | keep L |
| E22 | psi / psi_prev | keep with doc or surrogate_derivative / previous_surrogate_derivative | [B,H], conventional symbol, previous used only for autapses | M L |
| E23 | K / start | supervision_steps / supervision_start | integer or None; zero-based start | M L |
| E24 | i / width | family_index / presynaptic_width | family ordering input/recurrent and shape extent | M L |
| E25 | lr_in/lr_rec/lr_out | input/recurrent/readout_grad_multiplier | these scale manual gradients, not Adamax base LR | H L, one at a time |
| E26 | beta/kappa, T/B/I/H/t, dtype | keep, define role explicitly | standard symbols; I is expanded width | keep L |
| E27 | x/yo/yt/v/z/thr | expanded_input_history/readout_probability_history/one_hot_targets/hidden_pre_reset_membrane_history/hidden_spike_history/nominal_threshold | time-major histories except targets and threshold; external keyword names | H K; do not rename in local-only phase |
| E28 | w_in/w_rec/w_out | input/recurrent/readout_math_weights | [H,I], [H,H], [C,H], proxy or master alias | H K; keep signature |
| E29 | grad_targets/refractory_mask/clamp_gate/realized_threshold | keep; clarify exact shape, mask polarity and master target semantics | optional kwargs; [T,B,H] masks, [T] thresholds | K |
| E30 | _eprop_spike_derivative v, nominal, params, mode, ref, theta | audit separately; keep compact symbols when function documentation defines them | inspect keyword callers prior to any signature change | M private API |

Training caller follow-up, after core locals:
| ID | Existing | Proposal | Boundary / caution |
|---|---|---|---|
| E31 | eprop_input | same_forward_expanded_inputs | local B,T,I; preserve explicit del after grads_batch; no additional alias retained |
| E32 | w_in_math/w_rec_math/w_out_math | keep or input_math_weights etc. | local; preserve pop and del ordering, three weights one by one |
| E33 | one_hot_encoded | one_hot_targets | local B,C; no dtype change |
| E34 | refractory_hidden | hidden_refractory_mask | local, initially B,T,H then T,B,H; preserve permute |
| E35 | mem_rec_hidden / spk_rec_hidden | hidden_pre_reset_membrane_history / hidden_spike_history | local B,T,H; shared BPTT metric path; distinguish tuple slots |
| E36 | _readout_membrane_history | keep | unused local slot must not be changed into computation |
| E37 | eprop_weight_sink / eprop_input_sink | keep | single-use list destinations, kw string keys _eprop_weight_sink/_eprop_input_sink preserved; missing/repeated handoff fails closed |
| E38 | readout_activity/readout_probabilities/class_scores | keep | already correct, mode-specific distinctions |
| E39 | log_p_y | class_log_probabilities | derived from aggregate scores, not time-resolved probability; both modes |
| E40 | loss_val / reg_loss | batch_reported_loss / regularization_loss | mode dependent objective vs monitoring; no changes to backward/aggregation or log labels |

E01–E26 are local-only candidates (including keep decisions), E27–E30 signature-sensitive. Direct caller uses named x=, yo=, yt=, thr=, v=, z=, w_in=, w_rec=, w_out=. test_corrected_eprop uses grads_batch(**args); test_eprop_algorithm also invokes it. Existing P5e1/e2 tests wrap training.grads_batch and run_snn, inspect sink kwargs and assert same-forward object identity; don't change public/private cross-module keywords or list lifetimes. No new tests or results claimed here.

## B. Shared forward and neuron dynamics

| ID | Anchor | Existing -> proposal / keep | Semantic constraint |
|---|---|---|---|
| F01 | snn.py:190–258 | h1 -> input_projection | [B,T,H], not hidden activity |
| F02 | same | h2 -> readout_projection | [B,T,C], preserve diagnostics string readout_projection |
| F03 | same | rec_ff_weights -> input_math_weights | local [H,I], same proxy passed to sink; serialized key unchanged |
| F04 | same | rec_rec_weights -> recurrent_math_weights | local [H,H], pre-mask |
| F05 | same | out_ff_weights -> readout_math_weights | local [C,H], no detach/requantization |
| F06 | same | mem -> readout_membrane_state; mem_rec -> readout_membrane_steps | nonspiking e-prop [B,C], no reset; separate changes |
| F07 | same | spk_rec_hidden / mem_rec_hidden -> hidden_spike_history / hidden_pre_reset_membrane_history | tuple positions fixed; no artifact-key rename |
| F08 | same | syn_rec_hidden / syn_rec_readout -> hidden_synaptic_history / readout_synaptic_history | e-prop readout value is projection, not filtered spiking synapse |
| F09 | same | other_recs -> auxiliary_histories | order [hidden membrane, hidden spikes, readout membrane, optional hidden/readout synaptic] immutable |
| F10 | snn.py:43–113 | compute_winning_neuron(spk_rec_readout,params) | actual generic score aggregation caller; doc clarification before public rename; preserve random tie RNG |
| D01 | neuron_models.py:499–660,890–1064 | mem -> post_reset_membrane | carried state [B,N]; not recorded pre-reset |
| D02 | same | new_mem -> next_post_reset_membrane | preserve exact reset and reassignment |
| D03 | same | raw_drive -> unclamped_membrane_drive | preserve raw finite check |
| D04 | same | membrane_drive | keep or pre_reset_membrane after clamp; one binding spans pre/post clamp, avoid misleading name before clamp; defer split (not pure rename) |
| D05 | same | mthr -> threshold_relative_membrane | [B,N], v-theta |
| D06 | same | out -> spikes | recurrent out is previous emitted spike at loop entry and threshold candidate before mask; document stage; avoid calling it emitted before mask |
| D07 | same | rst -> detached_reset_spikes | emitted spikes detached, not reset value |
| D08 | same | syn -> synaptic_state; syn_drive -> synaptic_drive | [B,N], filtered state vs unfiltered projection; one at a time |
| D09 | same | mem_rec/spk_rec/syn_rec -> pre_reset_membrane_history/spike_history/synaptic_history | starts lists then stacked [B,T,N]; no extra histories, retain None path and finite flags |
| D10 | recurrent 960–979 | rec_mask -> recurrent_connectivity_mask; h1 -> total_input_projection | mask distinct from clamp/refractory; h1 includes delayed recurrent projection |
| D11 | recurrent 960–967 | recurrent_weights | keep with comment: before mask raw mathematical matrix, after mask active; no alias or extra tensor |
| D12 | both classes 396–443,771–824 | alpha/beta, ref_per/ref_per_tensor, weight_variance | public attributes/constructor kwargs; explain decay/decrement, refractory duration steps vs live integer counter, absolute threshold noise std |
| D13 | same | reset/update_refractory_perdiod_counter | misspelling confirmed; defer method rename/alias, tests call directly and assert tensor identity |
| D14 | same | threshold_rec/refractory_rec/clamp_rec | public attributes consumed by train, capture and tests; keep names, document shapes and availability |
| D15 | 137–299 | STEFunction, SurrGradSpike, spike_fn input/out/scale | conventional autograd signature, preserve dispatch; doc clarify centered threshold vs nominal, no numerical changes |

Shared names in two layer methods are separate bindings; change one method in one commit, then review the other. Avoid non-RSNN mechanoreceptor or alternate AdEx/CuBaLIF changes without separate scope.

## C. Classification, data, persistence and configuration inventory

| ID | Anchor | Candidate / terminology | Compatibility |
|---|---|---|---|
| C01 | validate_snn.py:72–149 | activity -> windowed_readout_activity where accurate; scores/predictions keep | activity may be spikes or probabilities; before/after window same binding, avoid premature name |
| C02 | validate_snn.py:681–709 | spk_rec_readout local -> readout_activity | mode-aware public get_network_activity return layout unchanged; verify plotting/circuit consumers |
| C03 | classification_metrics.py:69–148 | correct -> true_class_score, incorrect_max -> max_other_class_score, incorrect_total -> total_other_class_score | local only, true score not correctness |
| C04 | same | expected -> expected_correctness_per_sample; hidden -> mean_hidden_spike_count; silent -> zero_score_row | local; distinguish e-prop output silence not applicable |
| C05 | same | probabilities -> score_probabilities, log_probs -> score_log_probabilities | aggregate score softmax, not e-prop step probability |
| C06 | same | a -> sample_metric_matrix; target -> target_class_ids | column order immutable; preserve macro vs sample-weighted definitions |
| C07 | train_snn.py:451–465 | tau_syn -> synaptic_time_constant_s; beta/beta_rec -> keep with doc | beta varies by decay mode; don't call linear decrement exponential factor |
| C08 | data_loader.py:151–187 | dt -> bin_ms, duration -> max_time_ms, nsteps -> num_steps | private function signature used positionally, inspect keyword callers first |
| C09 | same | raw_id -> source_taxel_id; ch -> taxel_id; k -> time_bin_index; i -> feature_index | independent local renames, preserve source-base subtraction and half-open decimal floor |
| C10 | same | local -> taxel_to_local_index; x -> raster; a -> event_rows | bool raster, preserve collisions/occupied counts, layout order |
| C11 | data_loader.py:189–197 | c/i/s/ch -> copy_index/base_feature_index/stream/taxel_id | keep map order; dictionary keys feature_id/copy_id/stream/taxel_id unchanged |
| C12 | data_loader.py:200–338 | nb_inputs, selected_channels, data_steps | config keys unchanged; nb_inputs base width before copies; mapping hashes sensitive |
| C13 | rsnn_checkpoint.py:69–152 | base/expanded, mapping/ident/dataset | document realized feature and dataset identity; canonical JSON key spelling/ordering semantics fixed |
| C14 | rsnn_connectivity.py:12–31 | w/q/mask -> master/quantized/mask | representation prefix keys immutable; active=q*mask |
| C15 | weight_telemetry.py:18–67 | clarify master vs effective vs topology-eligible effective | keep telemetry version/names; effective legacy fields not necessarily masked |
| C16 | rsnn_rng.py:22–178 | master/run/repetition/role seeds, generator states | preserve role strings, derivation and private scope; no new random draws |
| C17 | rsnn_integrity.py:67–115 | x/y/out/recs/named -> document exact shapes and named master checks | function signatures, error messages, history positions unchanged |
| C18 | standalone/NNI parser | weight_distribution -> threshold_noise_std existing translation; ref_per_timesteps, delayed_output/eprop_delayed_output, eprop_mode, tau_ratio | public CLI aliases/config/checkpoint keys unchanged; clarify percentage, units, legacy modes and conflict behavior |
| C19 | metrics / trace plotting | trues/preds, accs_hist, best_layers | clarify label IDs, expected/discrete accuracy, validation-selected vs final epoch; public records/return positions unchanged |
| C20 | research harnesses | PIN/PINS, source hashes and manifests | historical names/protocol unchanged; new validation harness only if approved |

## Compatibility register — hard boundaries

| Contract | Producer and observed consumer evidence | Decision |
|---|---|---|
| grads_batch keyword interface | train_snn.py:943–955; test_corrected_eprop.py:186–255 uses **args; test_eprop_algorithm.py:75,178,336; research probes wrap function | preserve; document parameters rather than new alias locals that extend tensor lifetimes |
| run_snn signature / returns | train_snn.py:894; validate_snn.py:90,681; rsnn_integrity.py:82–95; tests P5e1/e2 inspect kwargs, P4 capture wraps run_snn | preserve kwargs, positional tuple, exact histories and optional sink protocol |
| compute_activity / layer attributes | snn.py:202–242; tests test_neuron_computation:59,120,160,172; test_rsnn_p5a_refractory:28–71 directly updates/refers to ref_per_tensor and methods; corrected_eprop:155–171 uses threshold/refractory/clamp histories | preserve all public names and mutability, return arity, mask polarity |
| model checkpoint | rsnn_checkpoint.py:24–29 v1/v2, 114–152 config, 310–338 payload metadata_json/weights; test_rsnn_checkpoint:132–155; standalone + NNI resume and scripts/migrate_rsnn_checkpoint.py | exact keys rec_ff_weights, rec_rec_weights, out_weights, config/metadata/format/contract, hashes and compatibility rules unchanged; no migration |
| connectivity | rsnn_connectivity.py:12–97 master_/quantized_/active_/mask_ plus metadata_json; create_circuit_level_spk_file.py:384–402; test_rsnn_monitoring:144 | preserve keys/representations/order and masks |
| trace schema v2 | validate_snn.py:150–210, standalone:1022–1083 and NNI:1149–1210, rsnn_trace.py:10–135 validates; circuit export:58–118 consumes; monitoring tests 121–174 | preserve split suffixed network_input/network_input_labels, spk_rec_hidden, mem_rec_hidden/readout, syn_rec_hidden/readout, scores, trues/preds, threshold_rec_*, refractory_rec_*, exclusive prob_rec_readout vs spk_rec_readout and readout_kind probability/spikes |
| metric schema v5 | classification_metrics.py:151–198, standalone:1446 onward, NNI writer, controlled/HPO consumers and analysis scripts (full inventory pending if proposing migration) | preserve metrics_schema_version, loss_objective_version eprop_monitoring/bptt_batch_mean_l2_v2, score_type, accuracy_expected/discrete, loss_train*, selection/epoch fields, weight_telemetry_version and all prefixes |
| preprocessing and event data | data_loader.py:189–197,297–305; rsnn_checkpoint.py:69–112 validates; test_event_data_contract:74–75,193–202; circuit maps | retain version rsnn-event-grid-v1, feature_map, expanded_feature_map, class_map, source_channel_base, time_unit, time_origin, selected_taxels, bin_ms, steps and all hashes; zero-based internal IDs unchanged |
| CLI and HPO | standalone:117–355,390–428,715 onward; NNI:148–387,422–460,795 onward; controlled runner/NNI backbone; saved params | preserve aliases, default values, parser destinations, serialized params, HPO conditions and selection |
| RNG / provenance / failure reporting | rsnn_rng.py:18–178, integrity record_failure, p5 cumulative probe preflight rejects changed utils | preserve version and role seed derivation, artifact strings and failures; new harness must pin candidate explicitly without modifying historical acceptance harness |

Representative caller evidence is sufficient to block these public migrations; it is not an exhaustive external call graph. Before any proposed public rename, produce a dedicated migration specification including all consumers and old artifact handling, and seek separate approval. No public renaming is needed for N1's primary readability benefit.

## Separate observations (not fixes)

1. compute_winning_neuron docstring describes spike-only counts but evaluation passes both spike and probability activity (validate_snn.py:94–97). Clarify generic score semantics without changing function behavior or kwarg.
2. threshold_noise_std config name and layer weight_variance attribute are misleading: input percent converted to absolute threshold standard deviation by _threshold_noise_std. Document first; don't rename config or alter sampling.
3. validate_snn.py:94 and :159–160 recompute probability_softmax from readout membrane even though forward produces probabilities; this is an existing potential redundant-computation issue, not a naming task. Do not remove it in N1.
4. train_snn.py:1008 onward debug gradient logging zips fixed three names with trainable-only weights; when earlier family frozen the labels may misidentify gradients. Flag for separate diagnostic correctness review; no behavior fix in naming work.
5. The variable out in recurrent dynamics spans previous/current and pre/post refractory values; splitting bindings could change references/lifetimes. Keep one binding in naming-only change and document state transitions; reserve any restructuring for separately reviewed design.

## Proposed one-at-a-time sequence and gates

Start **E01 pre -> state_derivative_traces**, in grads_batch only. This is a useful foundational distinction from E02 filtered eligibility. Then E02, E03, E04, E05, E06, E07, E08, E09, E10, E11, E12, E15, E19, E25 (each multiplier separately), remaining useful local entries after reviewing readability. Avoid mechanical renames of conventional symbols unless justified. Follow with E31–E40, F01–F09, D01–D15 local subset, C01–C20 local subset; public/interface/doc questions separate. Order is a proposed queue, not an instruction to apply all automatically.

For each rename:
- Show old name, definition, proposed replacement, scope, actual references and reasons; obtain review of semantic name if unclear. Apply just that binding and references in one small commit. No public keys, comments with historical meaning, algorithm/operations, test expectations, formatting sweep or dependency changes.
- Static verify exact token-level delta (only selected NAME tokens in selected function, plus separately approved explanatory prose if any), compare syntax/AST after reversing the binding, check for collisions, closures, keyword names and introspection, review diff. Never use repository-wide regex substitution. If uncertain, stop.
- Preserve direct assignments, list updates, del and temporal ordering; do not introduce new aliases or alter reference retention. No experiments/timing in N1a; subsequent verification budget requires approval. Cheap static checks per rename and an approved targeted regression/exact replay batch can avoid full CUDA campaigns per variable. For shared paths cover all four modes CPU/CUDA, FP32/64 as appropriate; for e-prop local names both Bellec/Frenkel, hard/soft, clamp, noise, autapse, frozen families, delayed/partial batch and quantized/unquantized. Full 1935 regression once per accepted group, not per token unless required; exact captured comparison against immutable P5 and R1 as appropriate, no new tolerance. No timing campaign for pure naming.
- Maintain rename register with commit, old/new, location, static checks and validation status; do not claim scientific acceptance from static review alone. Do not modify previous pinned harnesses or production pin. Stop after each change for review; no automatic continuation.

**Disposition:** N1a static audit documented; E01 through E14 implemented in separate approved commits, static verification passed, runtime validation pending. E15 remains unimplemented. This living inventory update is documentation only; no test run, experiment, P6 implementation, schema migration or new reference.
