# P2b — final noise replay and selected-model evidence (2026-12-11)

## Provenance and scope
L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; measured HEAD 7f8c9570e5c42a3e975a2053f7d90797c00d4c36; replay harness SHA256 4e9bcf65cab0ff1eb7b14be6d4ce4684ec8957c905f977ec6e9f7a3ac4ea19de; imported timing harness SHA256 44851dabc2a74f62c2dd79f2042907301f99b0b2139177db0b36939db723bd6c.
Archive rsnn_p2b_replay.zip SHA256 162cfcfafff94aa080fcd70fc5a1f8540d84225b2aa42887eeea509254289f90.
- rsnn_p2b_replay_cpu.json SHA256 38129465ad3727cd56b313dbc1b1fc952eefba5ce2a7106584650751b9edc376
- rsnn_p2b_replay_cuda.json SHA256 423da845f272010e71e211f3f4d29680bf31e2c32fd4a3c8a0b6f411046731de

Both COMPLETE, four cases/device, top-level errors empty; six deliberately exercised CLI reload attempts fail and are recorded inside successful diagnostic cases. Python 3.11.15, torch 2.13.0+cu130, CPU and CUDA, BPTT FP64 B=4,T=256,H=12, 8-bit, seed42, two CPU threads. Input SHA256 e4d3c1b20712d87002907b049920485695b37713b54e2e087d299d7953a42d38, labels and all initial weight hashes equal across devices. Synthetic train and validation only, one epoch/arm; ForbiddenTest sentinel not accessed (otherwise raises). No actual test data or production edits. Report provenance retained in results/rsnn_performance/p2b locally; no raw reports committed.

## A11 noise distribution and replay
16 two-layer forward runs/device, 256 timesteps each, 4096 draws/layer. All 8192 draw records identical between devices (not independent replicate samples); all scalar CPU tensors, nominal 1.0, std .1. CPU RNG changes and CUDA RNG stays unchanged. Statistics recomputed/checked from report draws; SciPy descriptive KS against prespecified N(1,.1^2), skewness and excess kurtosis calculated from raw arrays.

| Statistic | Hidden | Readout |
|---|---:|---:|
| N | 4096 | 4096 |
| Mean | .9989809051 | 1.0011345045 |
| Sample std | .1001949484 | .0991403201 |
| Min | .6405531079 | .6671681339 |
| Max | 1.3657139059 | 1.3864968761 |
| Lag-one correlation (within sequences) | -.0103158371 | .0077925271 |
| Skewness | .0111637772 | .0134415842 |
| Excess kurtosis | -.0253016367 | -.0056180074 |
| KS statistic | .0137281539 | .0112267079 |
| KS p (assuming independent draws) | .4192119085 | .6758933475 |
| Nonpositive observed | 0 | 0 |

Same-timestep cross-layer correlation -.0094956179. Sample consistent with Gaussian; not proof of distribution or independence. S01 clarification required: existing L0 samples fresh scalar per layer/timestep, shared across neurons and batch, no observed nontrivial temporal/cross-layer statistical correlation. User previously referred to intentional correlation; preserve actual convention unless explicitly requests statistical correlation. No clipping introduced; nonpositive Gaussian tail policy remains open for normalized e-prop surrogate and P2d/P3. Zero observations at 10% does not rule out nonpositive draws, especially larger noise.

All four replay checks true on both devices: exact draw replay, wrapped trace replay, unwrapped trace replay and same post-run RNG with/without instrumentation. Replay covers first forward at same seed; not whole-training resume. Cross-device comparison: all 16 output and hidden spike hashes match, none of 16 hidden/readout membrane hashes match. Magnitude unknown from hashes; A27 follow-up remains necessary, no claim of large divergence in this case.

## A01/A06 actual selection, A23 RNG
Actual train() one epoch per arm, expected-accuracy selection, train evaluation disabled, same fixture, synthetic validation (time reversed inputs and shifted labels). Identical final, selected and trusted-reloaded weight hashes within every device/arm; selected and reloaded evaluation records exact. None and zero final weight hashes equal within device. CPU and CUDA training losses agree to roundoff (~1e-15), not bitwise cross-device weight equivalence.

| Noise % | CPU training loss | Online training accuracy | Epoch selection expected accuracy | Final layer std (both) | Selected/reloaded layer std (both) | Draws final/selected per validation |
|---|---:|---:|---:|---|---|---|
| None | 5.238218751310261 | .25 | .125 | None | None | 0/0 |
| 0 | 5.238218751310261 | .25 | .125 | 0 | None | 512/0 |
| 10 | 6.002058719087740 | .25 | .25 | .1 | None | 512/0 |

Reevaluation expected accuracy final/selected/reloaded .125 for None/zero and .25 for 10%; legacy accuracy .25 in every case. No accuracy change due to copy demonstrated by this particular four-sample fixture; W1 injected fixture already established changed spike behavior. No general accuracy claim or noise advantage from these synthetic numbers. A01 now confirmed on actual selected-model path and persistence: full-object serialization preserves the already incorrect copied noise setting. A06 measured previously, not separately timed here.
3 noise arms x 3 models = 9 expected and 9 legacy evaluations/device. Expected mode preserves all observed RNG hashes, legacy changes CPU RNG for all cases (even None, includes DataLoader/ties), CUDA RNG unchanged. No attribution of all legacy RNG change to threshold sampling. Noisy final has identical draws in expected and legacy at same explicit seed in this single-batch fixture; existing expected-mode fork restores state but does not define an independent persistent validation RNG stream or fixed across-epoch seed schedule. Expected accuracy integrates classification ties, not stochastic threshold draws.

## A09 inference loader empirically confirmed
All six actual CLI _prepare_layers_for_inference calls (3 noise arms x 2 devices) raise _pickle.UnpicklingError, unsupported global utils.neuron_models.recurrent_layer, weights_only default True. Actual call in scripts/braille_reading_rsnn.py:414 omits weights_only. All six trusted, self-generated full-object checkpoints reload with explicit weights_only=False; matching weights/config and evaluation records. This is a compatibility defect in current environment, not evidence of corrupted checkpoints. No change to production code, no automatic unsafe fallback. Proposed P3 migration: versioned tensor-only checkpoint plus explicit model metadata, strict schema/shape validation, backward-compatible opt-in trusted legacy import only. Never load arbitrary untrusted pickles. P2f additional persistence coverage (frozen parameters, config/dtype/device, export, resume semantics) remains gated.

## P2b evidence gate and proposed decisions
W1–W3, W2 profile and replay/selection measurement objectives complete. W3 forward median reductions 11.08% CPU/9.47% CUDA, total 4.06%/5.28%, not approved speedup; W2 profile establishes massive runtime operation counts, not causal callsite timing. Keep A25 e-prop memory retention and A27 cross-device differences open for P2d/P2c. Do not equate exact same-device zero-noise snapshots with complete training replay. No production correction, R1, P2c authorization or formal P2b closure.

Request explicit user approval of these proposed policies before P2b closure:
1. Preserve S01 actual sampling convention: one Gaussian draw per layer/timestep shared across neurons and batch; separate draws across time/layers, not introduce statistical autocorrelation. Percent of nominal threshold. Zero/None numerically equivalent and zero should consume no noise RNG in corrected policy; maintain explicit metadata distinguishing configuration if needed.
2. Adopt S02 sampled soft reset (subtract realized threshold; hard reset unchanged). Existing reset spike-detach policy retained unless independently approved; nonpositive threshold surrogate normalization open for P2d.
3. Copy model configuration/weights faithfully, without RNG consumption; do not silently disable noise. Preserve configured noise by default when evaluating selected or reloaded models; nominal/noise-disabled evaluation explicit and labeled. Decide stochastic evaluation repetitions/seed schedule separately; expected accuracy only integrates ties.
4. Isolate random streams for initialization, data order, training threshold noise, evaluation threshold noise and metric tie-breaking (including train vs eval where necessary). Replay from documented master seed and serializable states; matched comparison draws/order independent of unrelated diagnostics, copy and eval. Historical seeded trajectories may change; compare against L0, no promise of legacy stream identity. Implementation details and multibatch baseline precede any correction approval.
5. A09 correction tracked for P3 with safe migration and opt-in trusted legacy import; no blanket weights_only=False default. P2f additional persistence audit remains.

After explicit P2b closure and P2c authorization: independent dynamics fixtures for recurrent and FF, monotone signed decay, refractory/reset/clamp ordering, actual trace first divergence and matched gradient checks for A27 (linear vs exponential). No e-prop scaling until P2d. Preserve evidence and existing Poetry environment.
