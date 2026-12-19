# M5b partial feasibility evidence and profile-only continuation — 2026-12-19

User accepted the scientific feasibility and nine completed local performance arms as verified partial evidence. No candidate adoption or production implementation authorized. Stop at completed M5b evidence review. Original campaign remains failed (exit 1), with nine successful performance arms and first profile R attempted, not accepted. Do not repeat correctness, memory or lightweight timing. Keep M5b.3, M2c, M2b, M3c, S4, offloading, recomputation and interleaving deferred.

## Immutable evidence

Original feasibility_20261219T100816Z_KhIjlQ.zip SHA256 a279054e7508778a05fb6f09893e7590291f6ca11e79ef95dbc32ebc503bc586; internal SHA256SUMS SHA256 1d81a83391497709549bbde5a8168562c10f19554ae7be39ebca54b447f24754; correctness.jsonl SHA256 418f778772ad6a6ff44dff7b0fa62a6498aaea1fd71743a6c871f54e4fd04233. All 63 internal checksums and external sidecar match. Original candidate f04a1d4105da7aa96b94f5c3f0e239c2eb0e1c8d / 8651ca42165384c06d2c198b0c288de3162750d0; four exported integrated production source blob identities match. Qualified environment recorded in archive. Keep original archive and sidecar unchanged; continuation nests exact copies and records separate identities.

All 409 unique case records (truth 128, single 148, multi 32, empty 16, native clean 24, native fault 32, excluded network 20, excluded direct 9), 1227 recorded arm evidence hashes, recorded exact flags, selected expected outcomes, chronological predicate calls, history writes and publication order independently revalidated from saved evidence; not newly executed. All nine completed performance records independently checked for bank identity, original source, allocation bounds, storage, release, copy counts and timing fields. Scientific evidence is limited to tested configurations, not a production or full-training equivalence claim.

## Exact isolated allocation evidence

R/S/A entry and returned allocated 196608 bytes each. Filled allocated 3985408 / 204800 / 3985408; filled increments 3788800 / 8192 / 3788800. Peak allocated 3996160 / 216576 / 3996160; peak increments 3799552 / 19968 / 3799552. Peak reserved 4194304 / 2097152 / 4194304. R/A retain 7400 scalar tensors, S two vectors, all 7400 logical/distinct storage bytes. S 7400 explicit scalar writes; R/A zero. All released after return. S exact local allocated-peak reduction 3779584 bytes = 3.6044921875 MiB (3.604492 MiB rounded). Persistent filled increment reduction 3780608 bytes = 3.60546875 MiB, 99.7838% of original filled increment. Logical bytes unchanged; this is allocator overhead reduction, not whole-training savings. A no measured allocation gain.

## Raw local wall and process CPU seconds

| Arm | Wall round 1 | Wall round 2 | CPU round 1 | CPU round 2 |
|---|---:|---:|---:|---:|
| R | 1.8345816889996058 | 1.9635890660001678 | 1.1355347 | 1.3005835000000001 |
| S | 2.031844885999817 | 1.8537500530001125 | 1.3097905 | 1.2515814999999995 |
| A | 1.8190968610006166 | 2.391725645000406 | 1.0924114999999999 | 1.8177725000000002 |

Paired wall change S +10.7524891468735%, -5.593788176046299%; A -0.8440522486318436%, +21.8037768906685%. Descriptive median change S +2.3017444353989003%, A +10.864486554693453%. Two inconsistent rounds, no statistical speedup/non-regression, no whole-training practical-screen determination. Preserve acceptance thresholds.

## Profile failure investigation and authorized repair

Original R captured 3170 events; summary has step count 32, isfinite 128, all 160, stack 32 and cudaLaunchKernel 704. Raw region missing literal M5b::raw; two averaged records named wchar_t b::ra::* each count 32, plus duplicate synaptic entries each 32. This is consistent with C++ demangling of annotation labels and separate host/device grouping; raw events and device-qualified averages were not saved because the assertion raised KeyError before serialization. Exact origin of mangled records cannot be established from failed summary alone; do not relabel or accept that profile. Original summary and traceback immutable.

Repair only Profile annotations and evidence serialization/checking: plain unique timestep labels without C++ punctuation, device-qualified averages, raw records saved before annotation checks subject to unchanged 250000 events/32 MiB bounds. CPU exact per-step region counts, nesting/order and three raw plus one synaptic isfinite events per timestep, independent CUDA counts and actual other CUDA records. No merged CPU/CUDA dictionary overwrite, no guessed alias, no weakening, no altered predicate arithmetic, generated candidate sources or window (1024–1055). Captured but invalid data preserved on failure. Changed annotations have diagnostic overhead; do not compare profiler timings as primary runtime. No additional profiling outside these three arms.

Continuation runner requires pinned archive and internal manifest checksums, source identity and scope, exact original environment and GPU, read-only revalidation of all saved cases/arms and generated sources before new execution. Only fresh serial profile R/S/A, fail-fast, separate output archive with new checksums and original archive nested. Final combined review uses original nine completed arms plus three new accepted profiles; original failed attempt excluded from accepted order but retained in immutable archive. No automatic progression or merge. Workstation execution and final review still required.
