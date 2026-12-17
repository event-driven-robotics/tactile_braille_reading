# Joint binary RSNN HPO

Updated on the merged P3/P5/N1 baseline (main 80acfc536fa244bc55b7c9d8ea479c14c7073577,
PR #14). Historical L0 608fb6d is not eligible. No changes to the existing
training pipeline. Prior HPO results are historical, not directly comparable
with corrected input mapping, RNG and neuron dynamics.

## Protocol
- One TPE experiment, 1000 trials; 50 initial random jobs; maximize the mean of
  three best validation expected accuracies. One independently initialized network
  per pair, three recurrent hidden neurons, 50 epochs each, BPTT, 8-bit weights.
- Six distinct A-Z letters drawn once from pair seed 42, without replacement.
  Fixed pair ordering and training seeds 42/43/44, fixed split seed 42.
- Positive loguniform learning rate 1e-4 to 1; hidden spike L1 (reg_spikes)
  and L2 (reg_neurons) 1e-6 to 0.1. Zero is excluded from the primary space;
  optional separate control experiments use --control zero-l1/zero-l2/zero-both.
- Existing mechanoreceptor encoded data, batch 128, linear decay, lower bound -1,
  early stopping off, training-set epoch evaluation off. Other settings inherited
  from the existing backbone. FP32, default-off autapses, hard reset, zero
  threshold noise, no synaptic filtering, one input copy, physical taxels 0–11,
  1 ms bins are explicit. No checkpoint/trace artifact saving during search.
- Pair trainings run sequentially inside each NNI trial on the same assigned GPU.
  The shared backbone evaluates test data locally after each pair; no test scores
  enter NNI or the joint summary. This is not a strictly blinded test protocol:
  do not inspect test diagnostics until hyperparameters are frozen.
- 3000 network trainings, 150000 network epochs, excluding controls/retraining.
  One seed per pair makes seed and pair effects inseparable; confirm selected
  parameters across fresh seeds and ideally additional held-out pairs afterward.

## Merged-baseline validation gates

1. Use a clean checkout of this branch containing PR #14. Run the targeted tests
   and the full repository suite (scripts/tests); record the actual counts and
   any skips/failures. Historical P5 evidence is not a new HPO regression result.
2. Check local dataset SHA-256. The audited legacy file is
   cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02.
   A canonical versioned producer file also works. Any other unversioned row
   file needs an independently justified --source-channel-base and
   --source-schema-provenance. Do not infer the base from event IDs.
3. Dry run, then two-trial smoke with all three pairs. Require six full pair
   runs, two joint summaries, expected-accuracy schema v5, canonical data
   manifests, matching launch dataset identity and stable per-pair split and
   preprocessing fingerprints across both trials. The legacy backbone's
   outer hpo_summary schema label remains v4; its repetition metadata and the
   joint summary are authoritative here.
4. Benchmark only representative H3/B128 binary BPTT workloads on the actual
   workstation, starting with one trial per GPU; measure throughput and peak
   memory under concurrency before selecting campaign slots. P5 WSL H12
   timing results cannot determine H3 workstation concurrency.
5. Freeze source, dataset and configuration before launch. Do not combine old
   and new trials in a single NNI experiment. Run final confirmation/retraining
   separately; test diagnostics remain local and should not be inspected during HPO.

## Commands (from repository root, active pytorch environment)
    python -m pytest -q scripts/tests/test_nni_binary_joint_hpo.py scripts/tests/test_nni_training_hpo.py
    python -m pytest -q scripts/tests
    python -m utils.nni_binary_joint_hpo --dry-run
    python -m utils.nni_binary_joint_hpo --quick --port 8082
    # Only after regression suite, smoke test and GPU capacity check:
    python -m utils.nni_binary_joint_hpo --port 8082 --concurrency 2 --gpu-indices 0 1 --trials-per-gpu 1

Quick uses all three pairs, two epochs and two trials. Stop/check existing NNI
experiments and port conflicts first. GPU allocation defaults are conservative,
not benchmarked. Do not edit tracked source or the dataset while a run is active;
use a dedicated checkout if development continues. Launch records the git commit,
dataset SHA-256, software versions, exact pair labels, seeds and search settings.
Each completed pair is checked against realized v5 metadata, regularization,
class map, dataset identity, preprocessing and split fingerprints. The trial
command explicitly enters the pinned checkout rather than relying on NNI's
working directory.
Tracked source changes fail subsequent trial startup; the dataset is hashed once
at launch, not on every trial. The local scheduler requires an unset
CUDA_VISIBLE_DEVICES (use explicit GPU indices).

## Outputs
results/<group>/manifest.json defines the run.
results/<group>/<NNI-trial-id>/joint_summary.json exists only after all three
trainings complete the requested epoch count. Each <NNI-trial-id>__pair_N sibling
contains the existing backbone hpo_summary.json and epoch metrics.
NNI intermediate values are partial means after each completed pair, not
epoch-wise comparable objectives. No assessor or early termination is configured.
Final NNI metrics contain only validation scores; select by default.
Export joint summaries and check all failures, boundaries, and per-pair
performance before retraining three final models with artifacts enabled.
Final-model retraining and strict test holdout support are not implemented here.
