# P3 D08/D28/D29 — Selected-model persistence and safe restoration

2026-12-15. D25/D27 accepted with documented caveats (25/31 decisions; 1d31870 and 41e83bb). Scientific predecessor 179a1830bb94fd6b8dc742c73d58723a0f046719. This candidate does not change scientific equations, optimizer, HPO objective or early-stopping policy. No R1.

## Contract

- D08: Versioned selected-model checkpoint, containing detached, independent, contiguous CPU FP32/64 master tensors (not quantized proxies), finite JSON metadata, three SHA256 master checksums. No executable layer objects, gradient history, scratch state, optimizer or RNG in new checkpoints. Explicit restricted `torch.load(..., map_location="cpu", weights_only=True)`; no automatic unsafe fallback; application safe-global registrations rejected. Restricted loading is not a security sandbox, authenticity check or resource-limit guarantee. Existing encoded dataset pickle and legacy results NPZ are trusted-input formats, not certified arbitrary-file inputs.
- D28: require corrected data preprocessing version and exact ordered feature/copy/class maps, grid, encoded file content identity, dtype, dimensions, quantization, neuron/learning configuration, supervision and trainable matrix flags. Validate canonical metadata and all shapes/dtypes/finiteness/checksums before any destination copy. Reconstruct layers with fresh scratch state and independent master tensors, local disposable initialization generator. No implicit precision conversion or guess from equal shapes. The selected source split seed and ordered train/validation identity must match after actual loader execution. Default restoration reuses the saved split even if source run used multiple independently derived splits. Explicit conflicting split seed fails; new test memberships risk source-training leakage. This conservative policy intentionally does not certify transfer to different encoded files, alternate class/feature layouts or new splits. Programmatic raw-array initialization remains only for synthetic calls without realized data metadata, with exact dtype, shapes and finite masters.
- D29: `--resume-run-id` and aliases mean selected-model inference (`--inference-only`) or fresh warm-start training; never exact optimizer/RNG/epoch/iterator continuation. Inference restores model state, not a particular historic stochastic evaluation realization. Evaluation noise/seed and reporting policy remain invocation-specific; same-device exact replay requires matching realized RNG. Warm start keeps source split/scientific configuration and starts optimizer and run RNG schedule anew (same explicit seed can restart the same schedule). Runtime batch size/device, seed, epoch count, LR and reporting choices may change within existing supported constraints. Changing learning dynamics/precision/trainability requires a separate protocol. Model-only format cannot be exact-continuation checkpoint; full transactional training-state continuation deferred.
- New authoritative `best_model_*.pt` filenames retain historical naming. `--resume-model-name` required for ambiguous multi-model folders (no mtime guess). Source parameter JSON remains needed by CLI for runtime defaults/data path; checkpoint itself carries scientific configuration. Validate against realized data, not blindly against pre-load source JSON. New `model_import.json` records source metadata and weights, source rep/split, origin and import mode. Source rep is one-based; data and failure manifests zero-based. Capture selected-repetition metadata immediately, not last repetition parameters.
- Exclusive same-directory temporary write, file fsync, hard-link publication; output files never silently overwrite. Initial/quantized NPZ exports are numerical inspection/export artifacts, not master checkpoints. Write exports first, authoritative model last. Required run parameter JSON saved exclusively; data manifest failures and checkpoint read/save/compatibility failures raise and write failed_rep_N.json where output storage permits. Per-file atomic publication is not a multi-file transaction or directory-fsync/power-loss guarantee; earlier files can remain on failure. Source files never modified. Any source run failure marker overrides otherwise readable model files and blocks CLI import or legacy migration. No artifact requirement in save_artifacts_for=none. NNI HPO/early stop behavior unchanged apart from persistence errors no longer silently suppressed.
- `scripts/load_experiment_data.py` inspects restricted checkpoint metadata/masters and numerical NPZ weights; historical metrics NPZ still requires trusted local inputs, and notebook/hardware consumers are separate (D31). Do not use old notebook loaders on the new format.

## Explicit trusted legacy migration

Only clean source commits 179a183, 1d31870, 41e83bb (same accepted D25/D27 scientific source) are eligible. Earlier unknown/shifted input maps or older scientific contracts are not accepted. The user must verify the exact local legacy pickle, source experiment_parameters.json and matching data_manifest_rep_N.json. The script checks source commit/clean flag, one-based filename/zero-based manifest, absence of source failure markers, grid, fingerprint/ordered membership, checksum, dtype and actual layer scientific attributes/trainability. Only after explicit trust and checksum verification does the separate migration command use weights_only=False. This executes pickle code: use only for known trusted local files. Hashes/provenance are not signatures. New output must not exist; keep legacy bytes unchanged. Legacy evidence checksums embedded in new checkpoint. Example:

```bash
LEGACY=/path/to/best_model_50_neurons_A_B_rep_1.pt
RESULTS=/path/to/source/results/run
SHA=$(sha256sum "$LEGACY" | cut -d' ' -f1)
poetry run python scripts/migrate_rsnn_checkpoint.py \
    --legacy "$LEGACY" --source-results-dir "$RESULTS" \
    --output /path/to/converted_model.pt --expected-sha256 "$SHA" \
    --trust-legacy-pickle
```

Only after verifying the original provenance and trusting the pickle. To use the converted checkpoint with CLI, place it in the source model run folder under a new .pt filename and select it explicitly with --resume-model-name; keep original results/experiment_parameters.json. Do not overwrite or automatically convert all old models.

## Prospective acceptance

New dedicated tests scripts/tests/test_rsnn_checkpoint.py: 48 exact round-trip/warm-start cases (four learning modes x FP32/64 x none/binary/8-bit x CPU/CUDA); 21 scientific mismatch cases; 14 corrupted payloads; legacy/executable pickle side-effect guard; exclusive publication and injected write failure; two entrypoint helper cases; selected-repetition/split/import manifest; explicit trusted migration. Expected 89 new tests with CUDA (65 CPU-only), 1254 full with CUDA (1165 previous + 89). Existing six actual-training integration cases retain all original scientific assertions, replace legacy roundtrip with selected-model format, and compare actual fresh warm-start training against direct master initialization, including exact loss, accuracy, initial/selected masters and private RNG. Existing data-gate rejection remains. No tolerance relaxation.

End-to-end probe scripts/research/rsnn_p3_checkpoint_probe.py runs CLI and NNI entrypoint on deterministic generated data in independent temp directories, two source repetitions with different splits, verifies the selected checkpoint against its own data manifest, then inference and one new warm-start epoch, exact initial master export, original checkpoint SHA unchanged, conflicting split rejected and failure marker. CPU and CUDA separately. Generated data only; no real held-out data touched. Logs/JSON portable; no general speed/convergence claim.

## Local validation

```bash
git pull --ff-only
git status --short
git rev-parse HEAD
poetry run python -m compileall -q utils scripts
poetry run python -m pytest scripts/tests/test_rsnn_checkpoint.py scripts/tests/test_training_integration.py -ra -vv
poetry run python -m pytest scripts/tests -ra -q
```

Only after both suites pass run the end-to-end probe on CPU and CUDA and preserve logs, JSON and test logs. Use a fresh output directory per validation run; probe refuses existing log directory. Runtime tests pending user-run WSL; no acceptance of D08/D28/D29 yet. Native FP16/BF16/mixed precision still rejected. No R1. Next remaining D26/D30/D31 connectivity/monitoring after explicit acceptance.

## Formal acceptance — 2026-12-16

User accepted D08/D28/D29 with documented caveats; 28/31 P3 decisions accepted. Validated source 0fb04b13d11020bdec692e0876d54776c2692b77 (syntax-only correction after 8fcb411). Dedicated 89/89 passed in 11.26 s (earlier terminal log); actual-training integration 8/8 in 5.48 s; full suite 1254/1254 in 49.21 s. Evidence archive rsnn_p3_checkpoint_bfz6KO.zip SHA256 5cb23868bf5030a117e38cef62bb144a2e3e5e2bc5eaf361656e713bbace505c, clean working tree, exit 0. Permanent local destination results/rsnn_performance/p3/checkpoint/rsnn_p3_checkpoint_bfz6KO/ (experimenter retains archive and logs).

CPU and CUDA reports COMPLETE, both CLI and NNI: source training, selected-repetition identity, original split inference and fresh warm start passed; initial masters exact, source unchanged, conflicting split returned nonzero with persistence failure marker. All four selected repetition 1; later-repetition selection not independently exercised end-to-end. Matched CLI/NNI masters within device; no cross-device bitwise claim. Synthetic production data only; temporary models intentionally removed, archive is evidence not a reusable checkpoint. Exact continuation deferred; trusted migration narrowly certified; cross-dataset transfer not certified; per-file exclusive publication is not multi-file transaction or power-loss guarantee; notebook/hardware/metrics consumers separate. No R1, HPO or early-stopping redesign. Next D26/D30/D31. All final-package validation evidence (including failed attempts) must be written directly under results/rsnn_performance/p3/ in unique run directories.
