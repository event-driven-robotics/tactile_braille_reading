# P5a — Fixed-shape refractory counter update

**Authorized 2026-12-16**, after accepting P5.0. R1 remains the immutable source e49821cb75b5a862a5d229a7efc80fb40e5a36eb; P5b–e, streaming e-prop and P6/P7 remain separately gated. The [approved P5 methodology](rsnn_performance_p5_plan.md) and [exact-first contract](rsnn_performance_p4_reference.md) apply. This is a candidate, not an accepted optimization.

## Hypothesis and implementation

R1 feedforward/recurrent layer update_refractory_perdiod_counter uses boolean-indexed decrement of positive counters followed by boolean-indexed assignment at emitted spikes and redundant slice assignment. Dynamic indexing can create variable-size indices and CUDA synchronization; this is a hypothesis, not a measured cause. Candidate production commit d3fcd7668db9f31c90b14b854e208daeb8b027c3 changes precisely those two helpers:

```python
batch_slice.sub_((batch_slice > 0.0).to(batch_slice.dtype))
if spk.shape != batch_slice.shape:
    raise IndexError("Spike mask must match the refractory counter slice")
batch_slice.masked_fill_(spk > 0.0, ref_per_value)
```

The counter is an in-place integer state; positive values decrement by one, nonpositive values are retained, positive emitted spikes overwrite with int(ref_per). The comparison remains strict >0 (not a Boolean cast). Existing slice aliases original storage, outside rows/columns untouched. The explicit shape check avoids accidental mask broadcasting and retains failure after decrement for oversized masks; exact error wording for invalid direct calls is not a scientific invariant. The supported forward path uses same-device binary spike masks matching the slice. No change to eligibility, membrane/synapse dynamics, refractory mask timing, RNG, quantization, autapse topology, gradients, dtype or mandatory integrity checks. No new parameter or algorithm backend.

Scalar expected-value tests cover both layer classes on CPU and CUDA, positive/zero/negative counters including int32 extrema, direct durations -2/0/1/3 (negative only for helper compatibility, not a new supported forward setting), zero-sized and partial noncontiguous slices, overwrite/decrement order, reset, invalid mask and None, positivity comparison including nonbinary values, and a 10-step emission oracle. 76 new tests expected with CUDA, 1712 full. An isolated CPU PyTorch 2.10 check of the old/new operations passed for int32/int64, partial and empty slices and extreme/scalar values. This is not a local execution of the repository suite or CUDA performance verification.

## Stage 1 — Initial screen

Run on the research branch in the existing Poetry environment:

```bash
git pull --ff-only
bash scripts/research/run_rsnn_p5a_refractory_validation.sh \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

Order: syntax gate, 76 independent tests, W1 exact scientific comparison, then W2 only if all pass. No full W0 upfront. The harness independently exports Git-tracked utils and scripts from immutable R1 to a disposable directory and verifies every exported blob SHA, then copies only the unchanged P4 measurement helper and the new comparison controller. Candidate and R1 use separate Python processes, with local imports validated, clean candidate source, exact two-helper diff verified, accepted P4/P5.0 harnesses unchanged, same interpreter/dependencies/environment. No current-source forward module is shared with the reference. The immediate predecessor is R1, so only two arms needed. Source, harness, lock and environment hashes/metadata retained. No actual reference branch checkout or user working-tree modifications.

W1 initial: four FP32 anchors plus four targeted stress configurations from accepted P4 (filtered linear/exp BPTT, noisy clamp/autaptic Bellec and frozen autaptic Frenkel), plus three refractory zero/None/one cases. 11 configurations per device ×2 arms ×3 native updates =132 total updates. All captures match exactly (inputs/labels, forward histories, emitted spikes, refractory masks, realized thresholds, clamp, RNG, scores, per-update gradients, optimizer state and final masters, loss/accuracy and metrics). Direct independent oracle covers explicit counter values. No post-hoc tolerances. The remaining six P4 W1 cases per device (four FP64 anchors, factorized Bellec/Frenkel) are held until confirmation.

W2 primary arms: CUDA BPTT exponential and CUDA Frenkel, native audited B128/T3700/H12/I24/C6/FP32/8-bit with refractory3, same P4 workload. R1/candidate each get one captured diagnostic, one uninstrumented warmup, three minimally instrumented fresh native training repeats: 20 single-batch updates in all (12 measured). Each measured pair counterbalances order AB, BA, AB; both worker processes remain resident for warmup benefit, but only one trains at a time, unused CUDA allocator cache released while idle. Idle CUDA context memory can affect free memory; record it and do not claim absolute P4-to-P5 peak differences as optimization. No external jobs interfered with. Single audited train batch prepared once on CPU, verified and shared through a disposable local tensor file; no raw real data in permanent evidence or held-out evaluation. All captured W2 histories and gradients exact between revisions; every warmup and timing arm exactly matches its own captured final scientific records. Timing excludes setup, data preparation, process startup, diagnostic snapshots and idle cleanup, includes same native loader/forward/gradient/optimizer/checks/metrics as P4. Compare contemporaneous R1, not archived timings from a different session.

Report median paired ratio (candidate/R1), per-arm medians/IQR/ranges, faster pair count, allocated/reserved memory and raw samples. Proposed practical screen already approved: at least 5% paired median runtime reduction and ≥2/3 faster pairs on at least one primary arm; no unexplained >5% regression in another arm. Relative range >10% in either arm flags inconclusive/targeted extension, not statistical significance. Memory is reported but P5a is runtime-targeted. Disposition PROMISING, NO_CLEAR_BENEFIT, INCONCLUSIVE_EXTEND_TARGETED or REVIEW_REGRESSION. No automatic candidate acceptance.

## Stage 2 — Only if initial results justify it

Review the initial archive first. If one arm is noisy/uncertain, selectively repeat five fresh matched pairs, not all arms:

```bash
bash scripts/research/run_rsnn_p5a_refractory_validation.sh --mode frenkel --repeats 5 \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

Choose the mode based on actual evidence; the targeted runner repeats the inexpensive initial W1/targeted gate as a new independent attempt. Do not silently pool timing samples from different sessions or ignore the original other-arm result. For a promising screen and user-reviewed scope, confirm:

```bash
bash scripts/research/run_rsnn_p5a_refractory_validation.sh --stage confirm \
    --screen-report results/rsnn_performance/p5/p5a_refractory/run_.../comparison.json \
    --trusted-encoded data/100Hz/mechanoreceptor_encoded.pkl
```

Supply the actual retained screen path. Confirmation verifies the screen's independent 76 tests, W1 scope, source/harness/lock/environment (allows documentation-only commits after review), performs remaining six W1 cases per device (72 native updates total across both arms), then a relevant CPU W2 control chosen by largest qualifying CUDA reduction (10 updates including diagnostics/warmups, six measured). Run full 1712-test suite once only if CPU control is nonregressing and not noisy. A noisy CPU control or regression warrants review rather than automatic full rerun. No new artifact schema/interface change; existing production consumer/regression tests suffice for this isolated change. Review evidence, caveats, all relevant prior attempts and cumulative R1 comparison before user acceptance. No R1 promotion, P5b, H450 or workstation workload.

## Evidence

Permanent unique local directories results/rsnn_performance/p5/p5a_refractory/run_* with comparison.json, per-arm raw exact captures/timing records, worker environment and logs, targeted/full JUnit and test logs as applicable, report.md, exit code, source start/end status, ZIP and SHA256 adjacent. Preserve failures and raw data records without overwriting prior P3/P4/P5.0. Temporary reference source and audited tensor batch are disposable and outside the archive. Runner handles normal failure/interrupt packaging; abrupt termination can leave raw records only. No raw dataset, secret or large outputs committed to Git. The assistant cannot check out the full repository or execute CUDA in its environment; local syntax, regression, exact replay and paired timing remain pending. No measured speedup yet.


## Accepted results and independent re-audit — 2026-12-16

P5a explicitly accepted by the user after three attempts. The [independent evidence audit](rsnn_performance_p5ab_evidence_audit.md) confirms all 46 archived exact W1 pair comparisons (34 unique case/device, 12 repeated), all 44 W2 raw arms, 76 targeted and 1712 full tests. CUDA paired reductions 14.65% BPTT exponential and 5.54% Frenkel, allocated/reserved peaks unchanged. Initial CPU control noisy; final five-pair CPU reduction 1.53%, both ranges below 10%, W0 passed. Preserve all three archives and their SHA256 values in the audit registry. No universal speedup, causal synchronization or peak-memory reduction claim. P5a closed, R1 unchanged; current P5b/P5c gate in tracker.
