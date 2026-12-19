# M5c.2 — completed validation and production non-adoption

**Decision accepted 2026-12-19: scientifically verified research candidate; current guarded production implementation not adopted.** No practical acceptance exception. This document integrates the accepted findings only, not the research branch's implementation, tests, validation runners or sharding plugin. The accepted research closure remains the authoritative detailed record: [M5c.2 continuation and closure](https://github.com/event-driven-robotics/tactile_braille_reading/blob/3f1f25dfa910e43cdb3bd95df58611a4ff362239/docs/rsnn_memory_m5c2_continuation.md). See also [original M5c feasibility](rsnn_memory_m5c_feasibility.md). The production baseline at preparation is 7108add8c4bdce38576901e1c88d0858371c3dce (tree 4a04246eeffd7e7f866dc83bb1dfd8a14fc65799); no production or dependency delta is authorized.

## Immutable research and evidence identities

Preserve the complete research branch `research/rsnn-memory-m5c2-validation` and all historical commits. The research branch must not be merged into main. The following identities are recorded in the accepted closure:

| Research identity | Commit / tree |
|---|---|
| Original production-candidate execution | a7646ddb0695c1a45bf8ac384d44ae9458779f51 / e5e5b117bf84d43dea1dc411f8232a18835c193f |
| Successful continuation execution | 12b87018f3c9b463d6ca5d9c97e672d4c554089e / c3e97beaa283a535411c2672f177516ded24ccce |
| Accepted documentation-only closure | 3f1f25dfa910e43cdb3bd95df58611a4ff362239 / 9f303c2e489a2e3a5ef95616fb75379b6e3064e7 |
| Reference train source blob | 77291cea62f5529f720bc767f6ec2428217d67c7 |
| Declined candidate train source blob | 5d4d0a948b54be3052bfbd0925fd76531e1d5c7d |

External evidence retained at the original M5c.2 worktree's `results/rsnn_memory_m5c2/` directory, with original sidecars:

| Archive | SHA256 |
|---|---|
| validation_2x43zs6b.zip | edf2b1183521b28d92a613a956cce451d43328fb70d85d0291d04ef0925b8bfa |
| continuation_m4yq77w2.zip | b49b01357908825210a3746185eb3eeec856296a4ae410b89293cc47dc842b63 |

Both archive checksums passed again during the user's local synchronization to the closure commit. Accepted review recorded 30/30 original and 240/240 continuation internal checksums, unchanged historical source exports and environment/runtime fingerprints; original archive and sidecar retained inside the continuation. Detailed internal evidence identities, exact inventory, raw measurements, failure evidence, historical source references and protocol are preserved at the linked immutable closure. Archives are external, not tracked additions to main.

## Accepted scientific and resource-bounded regression outcome

- Original focused scientific campaign: 400/400 unique passing tests. Actual optimized-route activation, private fresh-result ownership, exact recurrence and gradients, excluded-route fallback, signed-zero/nonfinite behavior, fault visibility, native optimizer state and RNG preservation accepted within tested scope.
- Original full-regression process externally killed by the WSL kernel on 2026-12-19 at 15:30:26 (global OOM, Python PID 27272); no completed full JUnit or performance arm. Its 2786 progress markers were not accepted as formal regression evidence.
- Successful continuation: all 3405 tests (existing 3005 plus 400 candidate-specific) in 27 fresh serial processes, 26 shards of 128 and final 77. Exact collected node-ID inventory, per-shard JUnit and all 10215 setup/call/teardown outcomes verified, zero omissions, duplicates, failures, errors, skips or xfails. Original separate focused report preserved; its tests included once in the new full inventory.
- 98 host-resource boundary observations, minimum available RAM about 3 GiB, minimum free swap zero, no new detected OOM kills. Sharding resolved this execution's interruption without changing source, tests, dependencies or oracle tolerances.

For comparable large workstation validations, retain deterministic full inventory collection, bounded serial fresh-process execution, exact identity and outcome verification, original reports and memory/OOM monitoring as a methodology candidate. A 128-case shard bounds process lifetime, not peak memory. Process/session/module fixtures and caches reset at shard boundaries, so detection of cross-test state or order dependencies is not equivalent to a monolithic run. The accepted 3405-test result applies to the research candidate, not the unchanged main test inventory. No executable harness, new CI requirement or revised acceptance floor is introduced by this document.

## Native whole-training results

All 20 approved measurement processes completed: four allocation/scientific capture, twelve counterbalanced lightweight timing (three pairs per mode) and four diagnostic. Workload B128/T3700/I24/H12/C6, FP32/Q8, hard reset, clamp/refractory, two full batches, one epoch, no evaluation. Full native science exact for allocation pairs, final science exact in timing arms; same-forward handoffs, prior optimizations, Adamax, recordings and RNG preserved. The candidate activated in both batches of both allocation arms. Earlier independent M5c feasibility established elimination of redundant clamp-result allocations (7077888 cumulative operator-accounted bytes per 32 steps, not peak memory saving).

| Metric | Bellec R / G | Frenkel R / G |
|---|---:|---:|
| Peak allocated bytes | 156176896 / 156176896 | 156176896 / 156176896 |
| Peak reserved bytes | 169869312 / 169869312 | 169869312 / 169869312 |
| Allocated / reserved reduction | 0% / 0% | 0% / 0% |
| Median paired lightweight wall-time change | -1.17% | +0.60% |
| Ratio-of-medians lightweight change | -2.86% | -0.06% |
| Faster lightweight pairs | 2/3 | 1/3 |

Peak allocated 148.94189453125 MiB, reserved 162 MiB. The peak precedes eligibility in the second hidden-forward phase; see [M5a localization](rsnn_memory_m5a_localization.md). Existing practical memory screen (at least 5% allocated saving in one mode, neither above 5% regression) not met. Median paired lightweight runtime regression review trigger (>5%) not reached in either mode, but three of six pairs faster, one Bellec pair above 5% regression and mixed timing evidence. Instrumented eligibility host-region durations improved descriptively in the single diagnostic pair per mode (Bellec approximately -6.39%, Frenkel -2.35%); not primary whole-training evidence or summed GPU kernel time. No consistent whole-training speedup, larger-H benefit, CPU performance or statistical non-regression claim.

## Disposition and next gate

M5c.2 remains independently scientifically verified but the current guarded implementation is **not adopted**: no practical memory improvement, inconsistent primary timing gains and additional qualification/compatibility complexity. No threshold waiver, automatic retry, larger-H campaign, guard simplification or production integration.

Retain [M5c.1](rsnn_memory_m5c_feasibility.md), [M5b.1](rsnn_memory_m5b_partial_evidence.md), [M2c.1](rsnn_memory_m2c_feasibility.md) and [scoped S3b](rsnn_streaming_s3ab_feasibility.md) independently, preserving all prior rejected/discontinued/deferred decisions, including [S3a2](rsnn_streaming_s3a2_feasibility.md). Combined candidates remain unauthorized.

After documentation-only integration and successful post-merge CI, the user authorizes a read-only comparative reassessment of M5c.1, M5b.1 and M2c.1 against the actual whole-training peak and accepted performance evidence, reconciled with scoped S3b and parallel research. Recommend the next task by expected practical benefit, scientific risk and implementation complexity. Stop at design review: no production changes, candidate combinations, threshold changes or additional experiments.
