# RSNN research integration — scientific closure and merge gate

**Accepted by explicit user decision on 2026-12-18 (E4/E5), with all documented caveats. PR #16 remains unmerged; explicit merge authorization is required.** This closes the scoped scientific integration, not the independent historical research questions or future experiments. See [living inventory](rsnn_research_integration_plan.md) and [executed protocol](rsnn_research_integration_validation.md).

## Immutable identities and evidence

| Item | Identity |
|---|---|
| Original main after PR #14 | 80acfc536fa244bc55b7c9d8ea479c14c7073577 |
| CI01 main / comparison base | bb3f1d4dc67944a10761acd9b858e237a98a2367 |
| Comparison base tree | 3a498e897f79095b96cb93563117f5a872a23a03 |
| Original PR #13 source | 19981c385272f195758cd03a7fcde4805242720d |
| Original common ancestor / L0 | 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7 |
| Frozen R1 | e49821cb75b5a862a5d229a7efc80fb40e5a36eb |
| Accepted P5 | bf71ca9397a97c00e30552bf85658324b04344da |
| Accepted N1 | 802c237bcb6ebb146d28eb0417038035d4bf228b |
| Validated integration candidate | 55af088c11dec3781d242aed80c94c0d019562ba |
| Validated candidate tree | 84e5bae71019a4f8edeb2bbd475531a67d07c9be |
| Acceptance runner SHA256 | 2b735858a694c90085c23c5dabbc1af12c520844a84872725a01025f41c2d773 |
| E4/E5 ZIP SHA256 | 0b46c7a55b1f0745d4abffd85dbe6eed9a35bf8f27709e47eda4e96e38c21418 |
| comparison.json SHA256 | adc422d228014086b7e2f95f39c08a1fa7a8397ec64d323b93239779f8fb470e |
| Full JUnit SHA256 | 33948e75c29d75027545fcc81840312b54cbec080da940a5ad5fc1ead67b9af0 |
| Full test identity/outcome record SHA256 | 536804a2066e46a901e5723ad2433e77d8cc9ac63b35fcafb3d86001530df033 |
| Sorted baseline nodeid digest | 046eea7ac4a52d8cb20f731dcce3d4afb5dc1c7be0abf265a748f0adbe029abc |
| Nested E2 ZIP SHA256 | d5d11e25382642f4ca9a98e6f862421f45ef3df5ad34229a19310164cfa179a8 |

Original evidence: `results/rsnn_research_integration/validation/run_p313w7oj/` and adjacent ZIP/sidecar. Uploaded ZIP independently reopened (154 distinct entries, CRC passed, exit 0, COMPLETE / READY_FOR_REVIEW). Sidecar was not uploaded; archive digest calculated directly. Preserve original archive and do not overwrite or regenerate it. Local permanent copy and external backup not independently checked. E2 original remains in environment_qualification; nested original E2 archive rechecked. The environment is HomeStation-E2, Python 3.11.15, torch 2.13.0+cu130, NumPy 2.4.6, RTX 3070 SM86, two Torch CPU threads, highest matmul precision, CUDA matmul TF32 disabled. Original historical Poetry lock unavailable; this is an independent qualification, not environment identity with earlier experiments. See registered lock and manifest hashes in the inventory.

## Scientific acceptance

| Comparison | CPU | CUDA | Total |
|---|---:|---:|---:|
| Main / candidate, observations disabled | 18/18 | 18/18 | 36/36 |
| Candidate sample on/off | 8/8 | 8/8 | 16/16 |
| Candidate gradient on/off (BPTT) | 4/4 | 4/4 | 8/8 |
| Candidate combined on/off (BPTT) | 2/2 | 2/2 | 4/4 |
| Total | 32/32 | 32/32 | 64/64 |

100/100 short synthetic native executions and 300/300 updates. All raw pairs independently re-compared, including configuration, input/label/validation identity, captured forward/gradient/optimizer/master and scientific records, RNG and selection. Only new diagnostic fields excluded from old-field scientific comparison. Four additional combined/sample-only journal pairs match exactly (reuse, not extra training). Prior evidence review checked 20 sample journals, 40 epoch records, 280 observations, 12 gradient-enabled configurations, 18 sampled epochs and 50 gradient-family norm comparisons; maximum component residual 0.1203% of the prospective bound. Existing diagnostic tolerances are not scientific trajectory tolerances. No test-set selection, real-data experiment, HPO, stopping experiment or timing campaign.

Runner reports 268/325 verified tracked blobs (main/candidate), ten complete capture workers, stable environment, protected source, bounded AST/call-expression checks and export re-verification. Scoped changed definitions: train_snn.build_and_train/train, validate_snn._evaluate_classification/compute_classification_accuracy, data_loader.load_and_extract (record-only attachment), classification_metrics.ClassificationMetrics/epoch_jsonl_writer/runtime_metadata. No exhaustive proof of all dynamic call paths or every internal eligibility array. No new performance or peak-memory guarantee, particularly with observations enabled.

E2: 1935/1935 baseline regression, zero failures/errors/skips. E5: 2051/2051 distinct tests passed (1935 baseline + 116 additions), zero failures/errors/skips; JUnit 150.521 s. Independently verified exact inclusion and equality of baseline IDs to nested E2, all collected candidate IDs executed, all recorded setup/call/teardown phases passed. [Final candidate CPU CI run 50255429048](https://github.com/event-driven-robotics/tactile_braille_reading/actions/runs/50255429048), job 155000666370: 1280 passed, 412 CUDA-unavailable skips, zero failures, 20 warnings, 63.43 s, ACCEPTED_GE. CPU CI is not CUDA evidence.

## Disposition and merge gates

All 67 original research paths accounted for. RI-001–RI-017 accepted **within the integration scope and the validation boundaries above**, superseding earlier open integration statuses in the chronological tracker. Retain v5 producer/v1 aggregate/v2 companion distinctions, invocation-specific observation defaults, legacy evidence identities, the breaking N1 keyword migration, and all accepted P3/P5/N1 scientific behavior. Historical external reader/adapter/replay dependencies and local source archives are not newly certified on corrected inputs. Preserve deferred E04/E07 consumer review, R03 provenance/NNI status, I01/I02/I03 corrected-input research, and separately approved N work. PR #11, CI02, P6/streaming and HPO remain separate. No reference promotion.

Remaining integration actions only: (1) verify closure descendant has identical non-Markdown tracked paths, modes and blobs to 55af088c; (2) review CI for that exact head and confirm main/base and PR identities have not moved; (3) obtain explicit merge approval; (4) merge only after approval and verify resulting main tree; (5) with authorization, close superseded PR #13 without deleting or rewriting its source branch. Keep PR #16 draft until the merge gate is explicitly authorized. No new workstation regression or experimental campaign is required for a documentation-only descendant. If any non-documentation delta or base drift is discovered, stop for review. Original reference and candidate pins remain immutable.
