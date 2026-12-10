# RSNN learning and evaluation development plan

**Status:** approved; implementation in progress.  
**Baseline:** main at `cb206777c81069aa14e540af39dacf9a9c52f0e1` (includes offline HPO analysis).  
**Development branch:** `feature/rsnn-metric-diagnostics`.  
**Updated:** 2026-12-10.

## Goal and constraints

Develop scientifically interpretable, robust training and model selection for tactile Braille RSNNs (BPTT, Frenkel/Bellec e-prop, quantized and unquantized). Multiclass classification is the normal use case; binary G/H is a focused corner case. All mathematical definitions and implementations must support arbitrary class counts C >= 2. Test with 3+ classes, including noncontiguous tied winners, ties that exclude the true class, and unequal class frequencies; binary tests supplement, not replace, multiclass tests.

Prioritize scientific correctness and clean APIs/naming over backward compatibility. Keep historical artifacts distinguishable from new experiments; do not silently reinterpret them. Make intentional changes to the optimization objective explicit and versioned. Test data must never select epochs, repetitions, hyperparameters or stopping decisions. Early stopping redesign remains a separate workstream; do not merge without approval.

The previous NNI experiment `tvm4lyk7` is stopped (user confirmation). Its completed outcomes can inform choices, but keep the historical configuration/results intact. No new experiment launch without agreement.

## Progress tracker

| ID | Priority | Status | Work item | Acceptance criteria |
|---|---|---|---|---|
| D0 | P0 | Done | Verify baseline and isolate branch | Branch contains latest main and offline analysis |
| D1 | P0 | In progress | Normalize hidden-neuron L2 penalty by batch before squaring | Invariant to duplication of batch, correct value/gradient, L1 unchanged; document changed coefficient meaning |
| D2 | P0 | Pending | Analyze completed HPO snapshot | Validate coverage, seeds, objective; quantify delayed learning, ties hypotheses, loss plateaus; identify representative learning rates; no test-based analysis |
| D3 | P0 | Pending | Separate loss components | Named NLL, raw and weighted regularizers, train/validation histories; correct weighting and gradient tests |
| D4 | P1 | Pending | Shared classification scores and diagnostics | Correct windows, multiclass margins, tie fractions, output silence, hidden activity; e-prop readout explicitly non-spiking |
| D5 | P1 | Pending | Expected accuracy and RNG isolation | Sample-weighted exact ties, no draw for selection; discrete predictions separately; deterministic tests for fixed scores |
| D6 | P1 | Pending | Validation-only selection and HPO integration | Best validation epoch and mean-of-repetition maxima; final epoch without validation; no test access during selection; consistent NNI reports |
| D7 | P1 | Pending | Persist metric schema and update offline analysis | Per-repetition NPZ/JSON, variable-length histories, score/metric/objective metadata, lightweight artifact modes; historical input identified |
| D8 | P2 | Pending | Review training accuracy cost and API naming | Prefer online pre-update statistics and end-of-epoch evaluation when justified; no full-dataset evaluation per update in new workflow; isolate RNG effects and document changes |
| D9 | P1 | Pending | Full regression and documentation | CPU suite, BPTT/e-prop/STE, numerical validity, RNG, model selection, persistence, offline analysis; review PR |
| D10 | P2 | Pending | Controlled full-budget follow-up | Agree settings after D2 and D9; investigate regularization coefficient calibration, margins, tie noise, delayed learning |

Update status to Done only when implementation and evidence satisfy acceptance criteria. Record commit hashes and test commands/results below.

## D1: regularization design (approved change)

For hidden spike tensor z[B,T,H], define n[i,h] = sum_t z[i,t,h].
- L1 raw = mean over samples and hidden neurons of n[i,h] (unchanged).
- Old L2 raw = mean_h (sum_i n[i,h])^2.
- New L2 raw = mean_h (mean_i n[i,h])^2.
- Total BPTT loss = classification NLL + lambda_1 * L1 raw + lambda_2 * L2 raw.

Normalize by actual batch size **before squaring**. For a fixed batch the new L2 equals the old L2 divided by B^2, so the existing numeric coefficient has a different effective strength. At B=128 the ratio is 1/16384. Do not silently multiply the coefficient to restore the previous strength; calibrate it empirically. The penalty remains a square of the mean spike count (not the mean of per-sample squared counts), and uses the full hidden sequence. No BPTT regularizer is added to e-prop. Time normalization is a separate scientific choice, not part of this fix.

## D2: experiment evidence

Historical experiment ID: tvm4lyk7. Previous snapshot observations: delayed learning, repeated ln(C) loss, identical seeded accuracy curves and possible tie-sampling inflation. These are hypotheses, not diagnoses; the old total loss cannot be decomposed without recorded components. Inspect the final export and distinguish old versus normalized L2 objectives. The binary chance level is 1/2 only for this experiment; in general all-tied expected accuracy is 1/C. Compare class frequencies and per-class performance for multiclass experiments.

## D3–D7: metric definitions and selection

For scores s[i,c] (sum of output spikes for BPTT, sum of membrane softmax probabilities for e-prop), use the same classification window as prediction, including delayed_output. NLL = mean_i (logsumexp_c(s[i,c]) - s[i,y_i]). E-prop NLL is a monitoring quantity, not its manual gradient objective.

For each sample: correct score = s[i,y_i]; strongest competitor = max_{c != y_i} s[i,c]; margin = correct score minus strongest competitor. Track mean and exact median margin, sign fractions, mean correct and strongest incorrect scores, fraction with multiple max-score winners, silent output fraction (BPTT only), and hidden spikes per sample per neuron over the full sequence. Consider macro/per-class accuracy and margins when class counts are imbalanced; use explicit weighting and never silently substitute macro for micro accuracy.

Expected correctness = 1/k if the true class is in the set of k exact maximum-score winners, else 0. Mean across samples; no sampling needed. Works for any C >= 2. Preserve random and deterministic discrete prediction policies independently of expected accuracy; label confusion matrices accordingly. Expected accuracy is the recommended future HPO metric, explicitly configured initially. Keep legacy default as approved until deliberately changing default in a documented decision; no obligation to preserve unnecessary interfaces.

Enable diagnostics by default. Distinguish online pre-update training diagnostics from existing full-dataset post-update training accuracy. Use sample-weighted validation loss and diagnostics; initially retain batch-average training loss aggregation for exact decomposition, revisit sample weighting explicitly. Weighted BPTT regularizer terms are zero for e-prop; raw terms not applicable. Use descriptive names and versioned schema. Record selected epoch, first maximum epoch, completed epochs, score type, evaluation mode, loss-objective version, and selected vs final metrics. Last equally good epoch remains the approved tie policy initially. HPO objective = mean across repetitions of maximum validation accuracy. No-validation workflow uses final epoch; expected training mode initially requires validation. Do not change early stopping algorithm in this workstream.

## Evidence and decision log

- 2026-12-10: User approved design, confirmed experiment stopped, requested immediate L2 normalization, relaxed backward-compatibility constraints, and clarified multiclass-first design.
- 2026-12-10: verified baseline and created development branch from current main. No merge or experiment launch.
