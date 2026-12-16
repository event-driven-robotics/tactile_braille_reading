# P5e.2 — Same-forward expanded input reuse and lifetime

**Authorized 2026-12-16; candidate and bounded validation prepared, local execution pending.** R1 frozen e49821cb75b5a862a5d229a7efc80fb40e5a36eb; accepted P5e.1 predecessor b9f5068dbe5c80b2faf5978c58590e772ede63f4; P5e.2 candidate bf71ca9397a97c00e30552bf85658324b04344da. [Source/configuration review](rsnn_performance_p5_plan.md), [P5e.1 closure](rsnn_performance_p5e1_protocol.md).

## Scope

Historical tracked parameter configurations request 2, 4 and 8 copies; CLI and canonical W2 default 1. This is configuration evidence, not proof of executed runs. Existing expand_input_copies returns input itself for one copy, otherwise tile((1,1,copies)), preserving the complete feature order. Existing forward retains its tile until return; native manual training creates another tile and retains its local eprop_input until the next assignment, potentially overlapping batches. This candidate uses a separate private keyword-only _eprop_input_sink alongside the accepted _eprop_weight_sink (the weight tuple contract is unchanged). Fresh empty destination per native manual batch, filled with the actual expanded_inputs only after successful forward and finite checks; pop once before grads_batch and delete the expanded local immediately after gradients, before Adamax. No additional tile, cache, layer/params field, clone, reshaping arithmetic, projection folding or public return changes. Reject BPTT, autograd-enabled or nonempty input sink; missing/duplicate handoff fails closed. BPTT and evaluation do not use the sink. Existing input/weight dimensions, no-copy alias, quantization, feature order, mathematical gradients, RNG, integrity and monitoring semantics unchanged. Native training forward wrappers must propagate the additional private keyword.

At B128/T3700/I24 FP32, copies=2/4/8 materialize tiles of 86.719/173.438/346.875 MiB per allocation; this is logical size, not guaranteed peak saving. Two calls become one per native e-prop batch (including copies=1, where neither call allocated a tile). Reuse and explicit release are combined; no separate release-only or release-forward-and-recreate variant is implemented. Potential overlap of prior-batch storage is a hypothesis until observed. No speed or memory claim yet.

## Exact-first gate

52 new expected CPU/CUDA targeted tests:
- 16 independent feature ordering/alias cases for 1/2/4/8 copies, FP32/64, noncontiguous source, dtype/device/stride and invalid count.
- 32 actual native Bellec/Frenkel cases, FP32/64, all four copy counts, two distinct batches (4+3 of seven samples), unquantized/binary/8-bit, frozen families, noisy thresholds, autapses, delayed supervision and requested histories as applicable. Assert single native expansion, current forward tensor identity, exact gradient input pointer/order/stride/width, and weak references showing no tile object retained at optimizer or next forward for copies>1. No test-only optimizer change.
- 4 guard cases: invalid/nonempty/autograd/BPTT sink, nonfinite input does not populate sink, missing native input handoff aborts before optimizer.

W1: 10 configurations per device (eight e-prop cases across both modes and copy counts, plus exponential and linear BPTT controls), three updates each on 11 synthetic samples (4+4+3), T65, H12, six classes. 20 independent three-revision configurations, 40 exact scientific comparisons, 180 tiny native updates. Include FP32/64, binary/8/64-bit/unquantized, factorized and extended, frozen feedback/hidden/output-only, reset/clamp/noise/autapses, requested/unrequested histories, late supervision. Use separate Git-verified R1, P5e.1 and candidate exports with immutable accepted P4 capture helper. Its original fixture hardcodes 24 input weight columns; new diagnostic-only width-aware construction wraps the existing factory temporarily (24*copies columns, FP64 seeded weights scaled by sqrt(width), original class restored before capture). Copy counts and architecture identical across compared arms; no historical helper modification. Exact actual forward/gradients/optimizer/master/RNG/metric records; no tolerance relaxation.

## Initial two-update memory diagnostic (not a timing screen)

Only after targeted and W1 pass: serial independent P5e.1/candidate CUDA Frenkel processes; same first128 audited training rows and unchanged source/preprocessing hashes, H12, T3700, I24 original, 2 copies (48 expanded features), FP32 8-bit, one epoch with two consecutive complete B64 batches, four updates total. B64 deliberately partitions the existing audited B128 subset without duplication or extra dataset rasterization, while preserving two same-epoch updates to reveal cross-batch overlap. Each expanded tile has 45465600 logical bytes (43.359375 MiB). No warmup, repeated timing, held-out use, H450 or real 4/8-copy stress run. Exact paired scientific captures required.

Observe expansion helper calls in the actual forward and manual paths, before/after allocator counters and logical/storage sizes, pointer and stride, weak reference liveness on return/optimizer/next forward, and actual gradient input pointer. No tensor clones or references retained by instrumentation. Reset peaks at disjoint batch preparation, forward, between forward/manual (including manual expansion where applicable), manual gradient, post-gradient through optimizer and inter-batch/post-final gaps. Record prefix, per-scope entry/exit and peaks, batch-scope maxima, gap peaks (including next input transfer), instrumented aggregate maximum of all scopes. Capture snapshots are outside forward/manual scopes but may affect other scopes; phase synchronization and diagnostic instrumentation change timing. Weak references establish tensor-object liveness, not complete allocator storage ownership; reserved bytes reflect cache. Instrumented aggregate is not an uninstrumented whole-training peak or general speed/non-regression result. Keep original P5 practical 5% clean whole-peak criterion for any eventual performance claim. Review diagnostic to decide whether one limited clean confirmation is justified, whether to retain only for verified allocation/release semantics or defer; no full suite or further campaign automatically. If retained, full suite expected 1935 (1883 + 52), conditional on review. No P6 or cumulative comparison until separately approved.

## Local execution

```bash
cd ~/code/tactile_braille_reading
git switch research/rsnn-performance
git pull --ff-only
bash scripts/research/run_rsnn_p5e2_input_validation.sh \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

Permanent evidence under `results/rsnn_performance/p5/p5e2_inputs/run_*`, targeted JUnit, source/environment preflight, raw per-worker scientific and phase records, comparison.json, report.md, logs, exit status, adjacent ZIP and SHA256. Worker failures retain partial per-case records where possible. Disposable source exports and fixture only; no raw dataset committed or archived. No production changes beyond candidate pin, no dependencies/precision changes, remote jobs, merge, held-out evaluation or P5e.1 rerun. Static source review completed; local syntax, runtime, scientific equivalence and phase memory remain unverified. No acceptance or performance claim.


## Initial diagnostic results — 2026-12-16

Archive `results/rsnn_performance/p5/p5e2_inputs/run_20261216_173946_8Ff0VO.zip`, SHA256 `80d44a251bb63c90cb8c4678cb3375bdf8cc27b24832da10b48c59cb52bd077a`; comparison.json SHA256 `831011934455611472edcb9adb920a59e52b5519fd9f6ae906483d014fedefd9`. CRC passed, 107 ZIP entries, exit 0, READY_FOR_REVIEW / COMPLETE / MEMORY_DIAGNOSTIC_READY_FOR_REVIEW. Clean start/end checkout ca0bb1380d1711d8628598fb6a104734bd36c04f; candidate bf71ca9397a97c00e30552bf85658324b04344da. Preflight/source/end identical, exported production hashes identical start/end, all eight worker manifests agree with pinned production/helper/probe hashes and stable environment. Verified blob counts R1/P5e.1/candidate 98/115/118. RTX A500 Laptop GPU, torch 2.13.0+cu130, NumPy 2.4.6, two Torch threads, CUDA matmul TF32 false. Dataset and ordered input/label hashes unchanged; held-out rasterized/evaluated false.

Independently parsed targeted.xml: 52 distinct tests, zero failures/errors/skips, 6.765 s JUnit, 6.76 s console. All 16 ordering/alias, 32 native identity/lifetime, two input sink guard and two missing handoff tests passed. Independently compared all 60 W1 raw arms (20 three-revision configurations, 40 exact pairs, 180 native updates) and both W2 raw arms (one exact two-update pair, four total updates). Config/input/label/scientific/capture fields exactly equal; two captured batches, forwards and optimizer updates in each W2 arm. Recomputed batch/aggregate maxima from phase/gap entries and checked summary equality.

| Scope | P5e.1 peak allocated bytes | P5e.2 peak allocated bytes | Saving MiB |
|---|---:|---:|---:|
| Batch 1 (forward determines peak) | 157655552 | 157655552 | 0 |
| Batch 2 (forward determines peak) | 241092096 | 194618880 | 44.3203125 |
| Instrumented aggregate | 241092096 | 194618880 | 44.3203125 |

Aggregate reduction 19.2761259166%. Aggregate reserved 264/222 MiB (cache, not live storage). Both first-batch forward entry 22.009 MiB; second-batch forward entry 109.719/65.719 MiB (44 MiB difference). First forward exit 65.702/109.702 MiB because predecessor releases first forward tile whereas candidate carries it into manual gradient; manual gradient entry 109.706 MiB in both. The predecessor repeats manual expansion then keeps one tile through optimizer and next forward; candidate has one forward expansion per batch, no tile object live at optimizer or next forward, and actual gradient input pointer matches the forward expansion. Each tile has 45465600 logical/storage bytes (43.359375 MiB) and observed allocated delta 46137344 bytes (44 MiB). Predecessor creates 90931200 logical tile bytes per batch, candidate 45465600, 50% reduction in cumulative materialized tile bytes, not necessarily live memory. Second-forward and aggregate peak difference 46473216 bytes is close to one allocator tile plus 335872 bytes; do not attribute the remainder uniquely without further evidence. Both variants use identical two-copy architecture. No separate release-only control; observed improvement is for the combined reuse/release candidate.

**Review disposition:** strong instrumented evidence of removing cross-batch overlap; all scoped exact and targeted gates passed. Recommend retaining subject to a final full W0 suite (1935 tests) and user approval of bounded clean confirmation. For the latter, one uninstrumented two-batch CUDA Frenkel pair at the exact same B64/T3700/H12/two-copy configuration, independent P5e.1/candidate exports, identical audited rows, no phase resets, weakrefs, captures or extra synchronization inside timed training, exact final scientific record against each other and their respective diagnostic records. Measure clean whole-training allocated/reserved peaks; use 5% practical memory threshold for this narrow observed pair; a single pair is not a repeated performance or timing non-regression study. No additional timing campaign, larger network or real 4/8-copy run recommended. Full regression conditional on reviewed evidence/approved retention; could combine into one runner with exact science and memory gate before W0 if explicitly approved. No full W0 yet. No P5e.2 acceptance, P6 or cumulative P5 comparison authorization implied. No further production changes in this review. Local backup and CI not independently verified.


## Retention approved subject to clean confirmation and W0 — 2026-12-16

User approved P5e.2 retention conditional on one clean two-batch memory comparison and the full 1935-test regression suite, without additional timing campaigns. Candidate production pin bf71ca9397a97c00e30552bf85658324b04344da unchanged. Initial diagnostic and its 52 targeted/40 exact W1 pairs retained; no repeat of the diagnostic or W1 requested. R1 remains frozen.

Final probe `scripts/research/rsnn_p5e2_final_probe.py` (0f0dba224fe7babfce19e1b0224e663e894dd853) and runner `scripts/research/run_rsnn_p5e2_final_validation.sh` (8cce11fb9ed9907b585588bb394c2ac727b8da89) use the original local ZIP directly, with its previously recorded whole-file SHA256, CRC, comparison.json hash, and these independently rechecked raw W2 member hashes:

- W2/cuda0/p5e1/frenkel_c2.json: 6d5e0e5b305974381acb664c1e0268a359b39cd782e3ee84fc9ec71f7af47bc3
- W2/cuda0/candidate/frenkel_c2.json: 0f801740a281dad7a8b5470fa094d19b4dc4b8522ade13b338db37bda775d5a5

Require clean branch, unchanged production/lock/helper/diagnostic/test identities, accepted diagnostic status and complete exact comparisons, matching stable environment and audited dataset/preprocessing/ordered membership. Allow only new final scripts and Markdown after the measured diagnostic checkout ca0bb1380d1711d8628598fb6a104734bd36c04f. Export each pinned production revision independently, verify tracked blobs, import roots and source hashes. Reuse unchanged width-aware fixture construction, original first128 training rows, B64/T3700/H12/I24 (48 expanded features), two copies, FP32 8-bit, Frenkel, one epoch and two full batches per arm. Serial fresh processes, exactly four native training updates total. Use P4 train_arm(capture=False), no capture hooks, phase resets, weakrefs or extra within-training synchronization, no warmup or repeated measurements. One peak reset at native train entry; record whole native training allocated/reserved peak at end before post-training scientific snapshots. Native timing fields incidental only; do not infer timing performance or non-regression. Compare final scientific record, input/label hashes and configuration exactly across the two clean arms and each against its own diagnostic record; no new tolerance or altered training.

Conditional W0 gate: clean pair exact and at least 5% lower allocated peak (integer-byte check 100*candidate <= 95*predecessor). If not met, stop, preserve evidence and review; no automatic retry or full suite. If passed, run full scripts/tests once, exactly 1935 tests (1883 inherited +52 new), zero failures/errors/skips, exit 0, unchanged clean checkout. The 5% gate is for this observed pair only, not a replicated statistical estimate or a general memory/timing non-regression claim. No new H450/4/8-copy real stress run, CPU timing control, P6, cumulative comparison or held-out use.

```bash
cd ~/code/tactile_braille_reading
git pull --ff-only
bash scripts/research/run_rsnn_p5e2_final_validation.sh \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

Original diagnostic ZIP must remain at `results/rsnn_performance/p5/p5e2_inputs/run_20261216_173946_8Ff0VO.zip`. No extraction needed. Final evidence under `results/rsnn_performance/p5/p5e2_inputs/final_validation/run_*`, including comparison.json, both clean raw records, logs, full.xml and JUnit counts if gate reached, report.md, exit status, adjacent ZIP and SHA256. No production changes in this step. Final runner statically reviewed; local execution pending. Review returned evidence before marking accepted.


## Final clean confirmation and closure — 2026-12-16

Archive `results/rsnn_performance/p5/p5e2_inputs/final_validation/run_20261216_180451_1cCkhM.zip`, SHA256 `f231fde0e761d6251808f3437cdfec9f89dca35aaa06877cb9f3c558f6098db4`. ZIP CRC passes, exit 0, READY_FOR_REVIEW; comparison COMPLETE / READY_FOR_FULL_REGRESSION. Clean start/end checkout 2cb6202e720f30a97d1a5e7adab68d6848402de4; production pin bf71ca9397a97c00e30552bf85658324b04344da. Source and stable environment start/end agree; both worker manifests checked against production/helper/probe hashes, verified blobs 115/118. Exactly two clean native updates per arm, no capture hooks. Reopened original diagnostic ZIP independently, verified whole-file, comparison.json and both W2 member SHA256 pins, and checked config/input/label/final scientific records exactly equal across both clean arms and their respective historical arms. Audited ordered training subset unchanged, held-out rasterized/evaluated false. No timing campaign or extra diagnostic runs.

| Clean native training metric | P5e.1 | P5e.2 |
|---|---:|---:|
| Peak allocated bytes | 241092096 | 194618880 |
| Peak reserved bytes | 276824064 | 232783872 |
| End allocated bytes | 11397632 | 11397632 |

Clean allocated peak reduction 46473216 bytes (44.3203125 MiB, 19.2761259166%), exceeds 5% practical gate. Both clean peaks and reserved peaks exactly reproduce instrumented aggregate peaks. Scope: RTX A500 Laptop GPU, torch 2.13.0+cu130, FP32 8-bit, Frenkel, B64/T3700/H12/24 original features/2 copies, two consecutive batches from audited 128 training rows. Reserved reduction is allocator cache behavior, not additional live tensor saving. Independently parsed full.xml: 1935 distinct tests, all 52 new P5e.2 cases included, zero failures/errors/skips; 52.561 s JUnit, 52.58 s console.

**Disposition: accepted under the user-approved conditional retention decision.** Exact-science and full regression gates passed; verified one fewer expansion call and elimination of cross-batch tile retention; observed clean whole-training allocated peak saving for this specific two-copy workload. No replicated performance estimate, general CPU/CUDA timing non-regression, speedup or larger-network/other-copy-count realistic memory claim. No further P5e.2 runs required. Local backup and CI not independently verified. P5.0–P5e.2 individual work packages now accepted; cumulative P5 comparison against immutable R1 remains separately gated, not yet performed. Semantic naming audit, streaming, P6/P7 and merge remain separate.
