# M5c.2 — resource-bounded validation continuation

User-approved preparation only. Original execution a7646ddb0695c1a45bf8ac384d44ae9458779f51, tree e5e5b117bf84d43dea1dc411f8232a18835c193f, candidate train blob 5d4d0a948b54be3052bfbd0925fd76531e1d5c7d. Main baseline 7108add8c4bdce38576901e1c88d0858371c3dce remains unchanged. This continuation adds three files only; all 421 original paths, blobs and modes preserved, including original runner, tests, production, benchmark, summary, scientific assertions and acceptance thresholds. No merge or numerical execution authorized yet.

## Accepted partial evidence and diagnosis

Original archive `validation_2x43zs6b.zip` SHA256 edf2b1183521b28d92a613a956cce451d43328fb70d85d0291d04ef0925b8bfa; preserve exact sidecar and archive. ZIP CRC and 30/30 manifest entries verified; manifest SHA256 4f5cb44d18efefd31ed2c3907cf1ac81cc3e8f0f82121d4fe803fc510a60ae60. Focused XML SHA256 d7793ce134c062f4a8dbfad69179eeb5158c2c4379b98802d14f9a885a2a6ddd, 400/400 unique passing tests, no failures/errors/skips, 36.292 s. Accepted as separate completed focused campaign, do not repeat it. Interrupted full-regression log SHA256 3aee832ccdcdd2ccac75b8e1d413ac2a2a56ee193da7616437ec2dc2a6fd8c9f; 2786 progress markers, not accepted as completed tests; no JUnit, exit 1, SIGKILL 9. No performance arm reached.

User supplied kernel evidence on 2026-12-19: 15:30:26 HomeStation global_oom, killed Python PID 27272, anon-rss 1889012 kB, file-rss 328 kB, shmem-rss 83968 kB. After termination WSL RAM total 7.7 GiB, available 3.3 GiB; swap 2.0/2.0 GiB; cgroup memory.max=max, memory.peak 7826518016 bytes, oom_kill=1; no systemd-oomd entries. GPU idle at observation, 1605/8192 MiB. This confirms host OOM, not a recorded numerical assertion failure. Competing development-process RSS is not unique physical memory. No process termination, WSL configuration, swap, dependencies or scientific code changes proposed.

## Deterministic complete regression

New runner requires exact original archive and sidecar, verifies archive and internal checksums, identities, exit and focused report; copies archive and sidecar unchanged into continuation evidence, exposes focused XML unchanged, original interrupted log and failure evidence. Scope check requires direct parent original execution and exactly three additions. Re-export and verify original production/historical sources, reconstruct prior pins, compare 16 source exports and two environment/runtime files byte-for-byte to original archive. Original qualified environment verifier, compilation, observer reversibility, original eligibility reference binding retained. Preflight runs in a fresh child to avoid retaining torch in the controller.

After separate approval only: one full collection using actual qualified pytest configuration and historical source export environment, save ordered unique 3405 nodeids and SHA256. Reject externally injected PYTEST_ADDOPTS/PYTEST_PLUGINS. Deterministic consecutive chunks of at most 128 nodeids in original collected order: 26 x 128 and final 77, 27 fresh serial regression processes; no xdist, no random order, no omitted tests, no reruns. 128 is a conservative process-lifetime bound, not a RAM ceiling or performance acceptance threshold. Actual per-shard ordered collection must match the pinned slice before execution. Fail fast (-x) on first failing test. Separate evidence-only plugin records actual collection and setup/call/teardown outcomes and puts exact nodeid in JUnit property (xunit1 output for shards, no scientific change). No extra standalone focused execution; its 400 tests are included once in the complete cumulative inventory. Each shard independently checked before next; new OOM counters fail the gate, record MemAvailable, SwapFree, cgroup events and global OOM counter before/after collection/shards/measurements, including after child failure. No automatic remediation or retry. Shards cannot guarantee against another OOM, especially under competing load; free available resources before approved execution.

Independent fresh-process union check reads plan, exact collected IDs, each shard actual collection, JUnit exact nodeid properties and all successful setup/call/teardown reports. Reject missing/duplicate/unexpected IDs, JUnit key collisions, failures, errors, skips and xfails. Match new cumulative focused-test JUnit identities to original accepted 400-test report. Create clearly derived aggregate full_regression.xml with 3405 actual case records in original inventory order (not a monolithic run); original summary count check retained. Preserve all raw reports, per-shard XML/logs, plan and memory boundaries. Fresh-process execution resets process/session/module fixture and cache lifetime at shard boundaries; cannot claim identical cross-test process state/order-dependency detection to monolithic regression. All scientific assertions, test cases, parameters, historical pins and tolerances remain unchanged.

## Original performance and acceptance contract

Only after complete verified regression union, run exact original summary.ORDER (4 allocation/scientific capture, 12 counterbalanced lightweight, 4 diagnostic; 20 fresh serial processes) using original benchmark and checker modules, unchanged workload, thresholds, reference/candidate sources and final summary. No automatic retention or additional measurements. Existing >=5% whole-training allocated saving in at least one mode, neither >5% regression; median paired lightweight regression >5% triggers review. Preserve M5c.1/M5b.1/M2c.1/scoped S3b independent; all combined/rejected/deferred packages unchanged.

Runner flags --prepare-only (scope/archive/preflight only, no collection or numerical validation) or --execute-approved (requires subsequent approval) and --original-archive path. Preserve partial evidence and checksum archive on failure, no restart/resume/retry logic. Controller cannot guarantee packaging if it too is externally killed or WSL stops. Preparation source-reviewed only, workstation compilation and runtime not yet verified.

**Stop at continuation protocol review gate.**


## Completed validation and accepted disposition — 2026-12-19

**Status: scientific validation accepted; current guarded M5c.2 production adoption declined.** The user authorized the continuation at the pinned execution commit, accepted all 3405 cumulative regression cases and all 20 native measurement processes, and explicitly declined a practical acceptance exception. This appended assessment supersedes the earlier outstanding preparation/execution status. Preserve all earlier protocol text, the original unsuccessful execution, the successful continuation and their source identities. Closure is documentation-only on the research branch; main remains unchanged.

### Immutable evidence

Preserve the following external archives and exact sidecars in the original worktree's results/rsnn_memory_m5c2 directory. They remain external evidence, not newly tracked repository artifacts. Preserve raw contents, historical exports, all test inventories and reports, host-resource observations, measurement records and original failure logs. The original archive and sidecar nested inside the continuation are byte-identical to the original supplied artifacts.

| Artifact / identity | Value |
|---|---|
| Original archive validation_2x43zs6b.zip SHA256 | edf2b1183521b28d92a613a956cce451d43328fb70d85d0291d04ef0925b8bfa |
| Original internal manifest SHA256 | 4f5cb44d18efefd31ed2c3907cf1ac81cc3e8f0f82121d4fe803fc510a60ae60 |
| Original focused.xml SHA256 | d7793ce134c062f4a8dbfad69179eeb5158c2c4379b98802d14f9a885a2a6ddd |
| Interrupted full-regression log SHA256 | 3aee832ccdcdd2ccac75b8e1d413ac2a2a56ee193da7616437ec2dc2a6fd8c9f |
| Continuation archive continuation_m4yq77w2.zip SHA256 | b49b01357908825210a3746185eb3eeec856296a4ae410b89293cc47dc842b63 |
| Continuation internal manifest SHA256 | 51276259347f3399380788ef735cf39f26034dc3d96f57372a8308c7ba15d951 |
| collected.json SHA256 | 6fdc82ea4a3a668f8b2250ee89b0b62ca1a14950cd720f00400f8a10173c3ba2 |
| shard_plan.json SHA256 | e04efd3f55558db1d0f605c9ae96bef3d0f9712944a22615618012ede08f92b2 |
| Aggregate full_regression.xml SHA256 | 980d2ebc2d6653842043db730ea69b4218c82e19878a9065e03ba2d00d88f7ed |
| regression_coverage.json SHA256 | 97816eaf14e567bf8558ffc4bf4811bd9f425f7ab518c48971f15e47126a9672 |
| host_memory.jsonl SHA256 | 01b064cdb47336502f21367688831e6cfa7803aa9cc6d06adbcb01bb16571c40 |
| m5c2_summary.json SHA256 | 236fa9889a2686cb71bfe22527bcbc57342d00513d5b4a876e76803f9d358d83 |
| environment.txt SHA256 | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| runtime.txt SHA256 | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| Original execution commit / tree | a7646ddb0695c1a45bf8ac384d44ae9458779f51 / e5e5b117bf84d43dea1dc411f8232a18835c193f |
| Successful continuation commit / tree | 12b87018f3c9b463d6ca5d9c97e672d4c554089e / c3e97beaa283a535411c2672f177516ded24ccce |
| Immutable main baseline commit / tree | 7108add8c4bdce38576901e1c88d0858371c3dce / 4a04246eeffd7e7f866dc83bb1dfd8a14fc65799 |
| Original R / candidate G train source blobs | 77291cea62f5529f720bc767f6ec2428217d67c7 / 5d4d0a948b54be3052bfbd0925fd76531e1d5c7d |

External checksums match, ZIP CRC passes, 241 unique continuation members including the manifest, 240/240 internal entries verified. Original nested archive 31 members including manifest, 30/30 internal checksums; both original artifacts preserved exactly. Continuation exit 0. Sixteen source exports and environment/runtime fingerprints unchanged; historical source pins and oracle tolerances retained. No numerical experiment repeated during evidence review or closure.

### Regression and resource outcome

Original focused campaign 400/400 accepted independently (36.292 s); it was not repeated as a separate campaign. Original interrupted monolithic run SIGKILL due to user-supplied kernel-confirmed WSL global OOM, 2786 progress markers but no formal full-regression acceptance. Successful continuation collected 3405 ordered unique IDs, 27 fresh serial processes (26 x 128 and final 77); all 3405 actual collected and JUnit identities exactly cover the inventory, including all 400 original focused identities. Independent review reconstructed all 27 JUnit reports and 10215 setup/call/teardown records; no failures, errors, skips, xfails, missing, duplicate or unexpected cases. Derived aggregate JUnit matches raw cases in order. Sum of recorded test-session durations 312.739 s, not end-to-end wall time. Existing 3005-test floor plus 400 new cases preserved. No additional standalone focused campaign.

98 resource-boundary records (preflight, collection, 27 shards, 20 measurement processes, before/after). Minimum MemAvailable 3140604 KiB (about 3.00 GiB), minimum SwapFree 0 KiB. Global and cgroup OOM-kill counters remained 1 throughout; no new detected OOM. Sharding resolved the observed interruption on this execution, not a universal host-memory ceiling or prevention guarantee. Fresh process/session/module fixture and cache lifetime differs from monolithic testing; this evidence does not establish identical detection of cross-test state or order dependencies. User explicitly accepted this methodological difference. Recommend deterministic serial fresh-process regression with exact collected identity checks and memory monitoring for comparable large HomeStation validations; no new execution authorized.

### Native scientific validation and practical performance

All 20 approved serial measurement processes completed in exact original order: memory Bellec R/G, Frenkel G/R; lightweight rounds 1/2/3 Bellec R/G, G/R, R/G and Frenkel G/R, R/G, G/R, interleaved by round; diagnostic Bellec G/R, Frenkel R/G. Original workload B128/T3700/I24/H12/C6 FP32 Q8 hard reset, clamp/refractory, two full batches, one epoch, no evaluation. R independent original eligibility namespace; G actual guarded implementation. Existing production optimizations unchanged in both arms. Full native science exact for allocation pairs, final science exact in all timing arms. Actual G qualification [true,true] per mode, R no qualification decisions. Forward/recording evidence, gradients, masters, Adamax, metrics and RNG identical; prior M4b ownership and M2a 7400 direct hidden writes per batch retained, existing bounded integrity predicate coverage unchanged. Focused tests establish actual in-place vs out-of-place gate activation and fresh private result ownership, original excluded-route behavior, error visibility, exact signed-zero/nonfinite arithmetic and native replay. Accepted isolated M5c feasibility evidence established redundant gate-result allocation elimination (7077888 cumulative bytes per 32 steps, not peak saving); no new operator profiling. No universal cross-device or resource-exhaustion equivalence claim.

| Mode | R peak allocated bytes | G peak allocated bytes | R peak reserved bytes | G peak reserved bytes |
|---|---:|---:|---:|---:|
| Bellec | 156176896 | 156176896 | 169869312 | 169869312 |
| Frenkel | 156176896 | 156176896 | 169869312 | 169869312 |

All four reproduce prior whole-training peak (148.94189453125 MiB allocated, 162 MiB reserved), first observed at second-batch forward exit before evidence capture, before optimized eligibility. Allocated and reserved reductions 0% in both modes. Required >=5% allocated saving in at least one mode not met; neither mode regresses. No practical memory exception.

Raw primary lightweight train wall seconds:

| Mode | Arm | Round 1 | Round 2 | Round 3 |
|---|---|---:|---:|---:|
| Bellec | R | 19.22879028799798 | 19.57211989500138 | 19.564077623999765 |
| Bellec | G | 19.003658409998025 | 18.192821570002707 | 20.67479901200204 |
| Frenkel | R | 18.720411612001044 | 17.945649540997692 | 19.552959125001507 |
| Frenkel | G | 18.832915858998604 | 18.195301373998518 | 18.70902600300178 |

| Mode | Paired changes (%) | Median paired change (%) | Ratio-of-medians change (%) | R / G relative ranges (%) | Faster pairs |
|---|---|---:|---:|---|---:|
| Bellec | -1.170806, -7.047261, +5.677351 | -1.170806 | -2.864532 | 1.754898 / 13.060524 | 2/3 |
| Frenkel | +0.600971, +1.391155, -4.316140 | +0.600971 | -0.060819 | 8.585867 / 3.408058 | 1/3 |

Negative change is faster. Neither median paired change exceeds the existing +5% runtime regression review trigger. Three of six pairs faster, one Bellec pair >5% regression, substantial Bellec candidate variation. No consistent whole-training speedup or statistical non-regression claim. Raw single-pair diagnostic combined host eligibility durations (both batches): Bellec R 8.641694883 s, G 8.089619167 s; Frenkel R 7.652976082 s, G 7.473080039 s. These descriptive instrumented regions support the local mechanism but are not primary runtime evidence, nor summed GPU busy time. No larger-H or CPU performance claim; no additional measurements authorized.

### Formal disposition

- Accept completed scientific validation, all 3405 cumulative tests and all 20 native measurements. Accept actual optimized-route activation, private fresh-result ownership and elimination of redundant clamp-result allocations within the tested scope.
- **Do not adopt the current guarded M5c.2 implementation into production.** Retain as a scientifically verified research candidate on this branch. Whole-training memory improvement screen failed, runtime review screen passed but improvement inconsistent, and guard/compatibility complexity remains. No practical acceptance exception; no automatic retry, larger-H investigation, guard simplification or further experiment.
- Retain M5c.1, M5b.1, M2c.1 and scoped S3b independently. Preserve rejected and discontinued dispositions (including M5c.3, M5b.2, M2c.2, S3a P1/P2 and chunked 8/32/64); combined candidates and all other deferred packages remain unauthorized.
- Preserve both archives and sidecars, source pins, regression inventories, raw evidence, qualified environment and the complete research branch. No production modification, dependency change, acceptance threshold change, or merge into main. This appended documentation does not change the execution identities or authorize integration of any part of the production candidate.

**Stop at accepted M5c.2 closure review gate.**
