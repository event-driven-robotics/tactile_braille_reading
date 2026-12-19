# M5a — bounded hidden and eligibility performance localization

## Authorization and identities

M5 read-only audit accepted at c0d22c6787e66f711d472fea398603f9310a5cb0 (tree 753dc3b31ee49a8e6deb6e2a4019c51f9b739509), preserved on research/rsnn-memory-m5-audit. PR29 post-merge Health Check 50467323180 independently verified successful, including full regression and clamp-boundary check. Immutable integrated M4b 64ebb7a1ced1fdc20a89d13c3dd2ed28ca9d8020, tree 177a56125fbb66cef478bae6f0a34d1a1df23cf6, 3005-test floor. All existing production/test/research files unchanged; audit documentation plus five new research artifacts. No numerical optimization, changed dependency, or new experiment launched during preparation.

The accepted M4b successful archive is mandatory: validation_20261219T082808Z_JfXRPk.zip, SHA256 fefd56a2865c6bb643940ba8308e69e6dcb8ea4238e8f81539059c4d0ab5b423. Runner verifies archive, CRC, all 61 internal hashes and extracts only the two accepted candidate memory JSONs plus manifest. No need to rerun M4b. Default archive path in original M4b worktree; optional single absolute path to the same archive. If unavailable, stop before training. Verify five exported source Git blobs, four current sources and pre-M4b training source d45488ee265915cdbcfc3d9f29d50f4a66419163 required by the accepted M4b harness.

## Six-arm protocol

Exactly six fresh serial Python processes: lightweight Bellec/Frenkel, memory Bellec/Frenkel, profile Bellec/Frenkel, one each. Same accepted synthetic fixture B128/T3700/I24/H12/C6 FP32 Q8 hard reset/clamp/refractory, one input copy, two full batches, one epoch, no evaluation, qualified Python3.11.15/torch2.13.0+cu130/CUDA13/RTX3070. No extra repetitions or H450 experiments. Lightweight runs the unchanged M4b candidate timing probe; archive raw native batch/epoch timings, synchronized training wall and CPU time, throughput. Memory uses accepted M4b candidate memory harness with additional inner observations. Profile uses accepted M4b candidate diagnostic timing harness plus coarse inner CUDA events and bounded operator capture. No timing inference from heavy memory or profiler arms, no baseline/candidate speedup or practical optimization screen for M5a.

The 15 coarse insertion statements and 47 total profiling insertion statements are pinned to immutable source lines (zero-based). Verify exact source hashes, byte restoration by removing inserted callback lines, AST identity after removing inserted callback expressions, full source compile and isolated function compile. Compile code before measurement; bind globals at invocation after nested M4b observers are installed. Never modify production on disk, remove or reorder statements, alter arithmetic, flags, RNG, masks, publication or handoffs. The only runtime additions are scoped research callbacks and profiler/event observation. All existing M4b memory checks remain active, including actual M2a direct writes, M1b projection lifetimes, both M3b bounded checks and M4b history/input release. Lightweight/profiling compare exact final science subset; memory compares full science (histories, layouts, handoffs, gradients, masters, Adamax, metrics and RNG) against accepted archived M4b. Gate every completed arm before starting next.

## Allocation observation

Sample inner hidden entry, initialization, direct allocation/loop entry, loop completion, raw finite check entry/acceptance, synaptic check acceptance, each sequential refractory/clamp/threshold publication and exit. 11 samples and 10 intervals per batch. Old layer records inspected via weakrefs and metadata, not retained tensors; at second batch all previous attrs must remain attached until original publication points, separately verify identity transitions and report actual weakref liveness. Loop-completion logical/distinct storage per device for both scalar-flag lists, both mask lists, CPU threshold scalars and direct FP histories. Do not equate logical storage with allocator rounding or Python object memory. Eligibility entry, state-init entry, loop entry/completion with carried storage metadata, finalization and exit: six samples/five intervals per batch. 34 inner samples/30 intervals per memory arm, in addition to original outer M4b observations. Record live allocated/reserved and cumulative peaks; one reset only in existing M4b train wrapper. Exact phase peak only if high-water increases or interval bounds coincide. Validate bounds independently. If accepted 156176896/169869312 byte whole peaks not reproduced, report instrumentation discrepancy; no historical attribution without matching evidence. Additional coarse synchronization can affect allocator behavior, and metadata callbacks have host overhead.

## Computational observation

Detailed profiling strictly limited to batch 2 zero-based t=1024..1055 inclusive, 32 consecutive hidden steps and 32 consecutive eligibility steps per mode (four windows total). Explicit profiler enter before first selected step and exit after last selected step; no schedule encompassing other timesteps, no per-step device synchronization. Actual sampled step labels counted 32; profiler may synchronize at its own boundaries, record enter/exit host costs. No shape/stack recording (avoid unnecessary retention), CPU/CUDA activities with memory events. Named nonoverlapping host regions within windows distinguish recurrent contraction, membrane, threshold, indexed spike assignment, refractory suppression/update, reset, raw/synaptic predicates and recording; eligibility state, surrogate, traces, gradient contractions/accumulation and carry. Coarse CUDA events for projection, hidden, readout recurrence/stack/softmax, internal activity, eligibility and outer training transaction. 60 inner samples and 54 within-group intervals per profile arm, plus 65 outer diagnostic intervals. Forward and inner groups overlap; do not sum inclusive elapsed times or treat stream elapsed as GPU kernel busy time. Event and operator summaries retain raw CPU/device times and memory fields where available, event names/device types, associated kernel records, host/device event intervals and counts; actual CUDA device events required. Cap each window at 250000 events and 32 MiB raw JSON; fail closed if unsupported, missing CUDA records or cap exceeded, preserve partial summary and failure archive. No full Chrome trace, record-shapes retention, new dependencies or fallback broader capture. CPU/CUDA profiler capability checked before any numerical arm. The selected window is not a representative sample of every timestep or workload. Profiler instrumentation, event creation, host range markers and boundary synchronization perturb timings; only lightweight wall time is primary descriptive evidence.

## Review and preservation

Runner verifies source scope, exact accepted archive and qualified environment, then static gates before all six arms. Independent arm checker validates scientific equality, actual region coverage, ownership, local bounds, window counts, raw event limits and timing fields. Summary reports allocator reproduction and exact peak-producing inner intervals when available, lightweight raw times, diagnostic timing/operation evidence and reference identity. Exit status, all files, source exports, checksums and partial evidence archived even on failure. No automatic acceptance or next optimization. Full regression not rerun here because all existing files identical and integrated CI passed; preserve 3005-test floor for any future production change. Computational time and memory co-primary; future optimization screens unchanged. Stop at M5a evidence review. M5b/M5c/M2b/M2c/M3c/S4/offloading/recomputation/interleaving not authorized.


## Formal acceptance — 2026-12-19

User accepted measurement-only M5a. Validated measurement commit 99929fd2fe36468fbf9ada87678f245eafd40f32, tree 3a1693627e88755c36f50a3b63bd5f4ab74d2708, immutable integrated M4b 64ebb7a1ced1fdc20a89d13c3dd2ed28ca9d8020 / 177a56125fbb66cef478bae6f0a34d1a1df23cf6, accepted audit c0d22c6787e66f711d472fea398603f9310a5cb0 / 753dc3b31ee49a8e6deb6e2a4019c51f9b739509. PR29 post-merge CI 50467323180 passed. Archive results/rsnn_memory_m5a/localization_20261219T090219Z_WH70sG.zip, 1715760 bytes, SHA256 9d9f911b5034071226439f0de69bb0ad7d70ad7b5f9243b54171f50a3df5cc57. Independently reopened: external sidecar exact, CRC clean, 51 unique manifest entries verified, 52 total members, exit 0. Preserve original archive and sidecar, accepted M4b archive/manifest and all prior references. Five exported Git blobs independently recomputed: neuron_models.py be5c748572667f05556f48416232e8c7a7354b9c; train_snn.py 77291cea62f5529f720bc767f6ec2428217d67c7; snn.py e1440d40243cff8b8679a67ff3ee573203cebd68; rsnn_integrity.py 600aed2f03fa5a0aad5cd772268a26ac7b6d837d; baseline_m4b_train_snn.py d45488ee265915cdbcfc3d9f29d50f4a66419163. Qualified environment unchanged, pip check, compilation, two complete reversible AST/compile configurations and advertised CPU/CUDA capability passed. No regression rerun because integrated 3005-test floor and all existing files preserved. Six arms complete: both memory arms full exact scientific objects against accepted M4b JSONs, lightweight and profiling arms final exact scientific subset (not per-batch hashes). Actual M2a 7400 writes per batch, M1b forward-local lifetime, M3b bounded region coverage at both checks, M4b released histories/input and same object/storage input handoff preserved. Four profiler windows, each second batch t=1024..1055 inclusive, 32 steps, no additional capture. No candidate optimization, no practical acceptance screen or measured speedup.

### Allocation and ownership

Both modes reproduce exact M4b whole allocated peak 156176896 bytes = 148.94189453125 MiB, reserved 169869312 bytes = 162 MiB, train exit allocated 19928576. 34 inner allocation samples/30 bounds per mode in addition to 68 outer transaction samples/67 intervals. First final high-water interval second-batch hidden_synaptic_check_accepted -> hidden_refractory_published. Entry and exit 150493696 bytes, peak 156176896, transient increment 5683200 bytes = 5.419921875 MiB (one logical boolean history). Phase-local attribution to refractory stack and attribute replacement, not an isolated CUDA kernel. Subsequent clamp/threshold interval peaks are bounded, not exact. First hidden peak 150460928, second hidden peak 156176896; difference 5715968 (5.451171875 MiB) including other live differences. Both first and second recurrence intervals establish new exact peaks, 139121664 and 150535680 bytes. Eliminating assembly alone exposes recurrence peak 143.561... MiB, about 3.61% conditional whole-peak headroom; do not claim a measured M2c saving.

| Hidden boundary | B1 allocated | B1 high-water | B2 allocated | B2 high-water |
|---|---:|---:|---:|---:|
| Entry | 77406208 | 126387200 | 89156096 | 150460928 |
| Initialized | 77426688 | 126387200 | 89176576 | 150460928 |
| Loop entry | 123899904 | 126387200 | 135313920 | 150460928 |
| Loop complete | 139079680 | 139121664 | 150493696 | 150535680 |
| Raw check entry | 139079680 | 139121664 | 150493696 | 150535680 |
| Raw check accepted | 139079680 | 139121664 | 150493696 | 150535680 |
| Synaptic check accepted | 139079680 | 139121664 | 150493696 | 150535680 |
| Refractory published | 144762880 | 144762880 | 150493696 | 156176896 |
| Clamp published | 150446080 | 150446080 | 150493696 | 156176896 |
| Threshold published | 150460928 | 150460928 | 150493696 | 156176896 |
| Exit | 135260672 | 150460928 | 135293440 | 156176896 |

Previous refractory, clamp and threshold records remain attached and alive at B2 entry through both deferred integrity checks. After refractory publication previous refs [false,true,true]; after clamp [false,false,true]; after threshold [false,false,false]; newly published refs match current attrs. Preserve exact sequential publication and rejected-forward behavior, no premature deletion or atomic rollback promise.

At each loop completion, independently measured per-group logical/distinct storage: 3700 raw bool scalars 3700 bytes, 3700 synaptic bool scalars 3700 bytes (CUDA); 3700 refractory and 3700 clamp masks each 5683200 bytes CUDA; 3700 threshold CPU scalars 14800 bytes; one each contiguous membrane/spike history 22732800 bytes CUDA. Distinct within group, not a sum of allocator blocks. Loop live increase 15179776 bytes (14.4765625 MiB), less both mask lists leaves 3813376 bytes (3.63671875 MiB). Profiling regions raw-state and synaptic integrity each show +16384 net device-memory accounting per 32 steps in both modes; 512 bytes/retained flag in sampled accounting, not logical size. Extrapolation 7400*512=3788800 bytes (3.61328125 MiB) if behavior holds full batch, not isolated full-batch measurement; remaining live difference 24576 bytes unattributed. Flag allocation and dispatch worth separate feasibility assessment.

Eligibility carried derivative storage 221184 bytes (216 KiB) both modes, filtered 221184 Bellec/0 Frenkel, filtered spikes and initial previous spikes each 6144. Final previous-spike view references existing 22732800-byte hidden history, no new allocation of that storage. Eligibility phase peaks bounded by earlier high-water, not exact.

### Raw timing and profile evidence

Primary lightweight timings below are single descriptive observations of unchanged science. Compare no campaign-to-campaign speedup or non-regression. Profiling and memory times diagnostic only. Native timing_batch_count=[2], evaluation/validation=[0.0] for all arms; mean=median in each two-batch epoch. All seconds except samples/s.

| Arm | Train wall | Process CPU | Builder wall | Samples/s | Batch 1 | Batch 2 | Native epoch | Native optimization | Native mean/median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lightweight Bellec | 19.66088967199994 | 19.5974836 | 20.221469090000028 | 13.020773946185276 | 9.654100755999934 | 8.48009489199967 | 18.1391383629998 | 18.135837052999705 | 9.067097823999802 |
| Lightweight Frenkel | 19.593265183000312 | 19.7659417 | 19.850873571999728 | 13.065714040460854 | 8.949516525000035 | 9.625456982000287 | 18.579941716999656 | 18.57666831100005 | 9.287486753500161 |
| Profile Bellec | 20.12475109299976 | 20.3718333 | 20.327512576000117 | 12.720654224093616 | 8.940935077000177 | 10.1030789739998 | 19.04798775800009 | 19.045503454000027 | 9.522007025499988 |
| Profile Frenkel | 21.143486606000806 | 21.3425327 | 21.386635386999842 | 12.107747637390313 | 9.299246362999838 | 10.84665176099952 | 20.150499135000246 | 20.14758062799956 | 10.07294906199968 |

Memory-arm native epoch / optimization / mean=median: Bellec 19.56249589900017 / 19.559002888999657 / 9.778408741999783; Frenkel 17.914184804999422 / 17.91204909099997 / 8.9549434380001. No primary runtime claim from those arms.

| Window | Events | CUDA records | Raw file bytes | Profiler enter host ns | Profiler exit host ns |
|---|---:|---:|---:|---:|---:|
| Bellec hidden | 8770 | 1728 | 4863741 | 29801561 | 42353244 |
| Bellec eligibility | 8034 | 1344 | 4424598 | 1258798 | 36411454 |
| Frenkel hidden | 8770 | 1728 | 4866106 | 22989137 | 45009872 |
| Frenkel eligibility | 7426 | 1184 | 4037784 | 1076899 | 32022460 |

33000 events, 5984 CUDA records including annotations; do not count annotated GPU regions as kernels. All limits passed. Operator summaries and all raw events, exact timestamps, CPU/device timing/memory fields, kernel associations and provenance retained in four raw JSONs and four summary JSONs identified by SHA256 below. These full raw records are authoritative; no need to duplicate 17+ MiB event payload in Git. Per-profile 65 outer and 54 inner timing intervals (238 total) transcribed below as integer host nanoseconds and round-trip CUDA float32 milliseconds. Forward outer/inner group overlaps, do not add inclusive totals. Profiler boundary overhead and CPU dispatch perturb timing; sampled 32 consecutive steps not a representative estimate for every step/H. CUDA stream elapsed includes host gaps, not kernel busy time.

Hidden loop elapsed ms B1/B2: Bellec 4227.27392578125 / 4801.50927734375, Frenkel 4473.85888671875 / 4788.54443359375. Eligibility loop Bellec 3906.6357421875 / 4866.4189453125, Frenkel 4049.00146484375 / 5211.77001953125. B2 includes profiler overhead. Raw-state and synaptic integrity named host-region sums (ms) Bellec 28.949408 / 8.576179, Frenkel 17.984659 / 6.076290, both retain +16384 bytes net per region. Largest combined named hidden group, approximately 35-40% of sampled named host-region durations, not whole-training fraction. Both hidden windows counts: isfinite 128, all 160, cudaLaunchKernel 1376, einsum 32, index_put_ 32, copy_ 192; no nonzero recorded, one cudaDeviceSynchronize per window (boundary effect possible). No evidence of per-step device-wide synchronization from spike assignment. Eligibility gradient region approx 27.353/27.407 ms; trace 17.827/11.320 ms; surrogate 11.606/11.152 ms; state 5.062/5.598 ms (Bellec/Frenkel). Eligibility einsum/bmm 128 each/mode, mul 448/352, add 160/96, launch 1152/992. Gradient contractions/accumulation dominant named host region; trace recurrence also important, especially larger H; no measured alternate-operation benefit. Preserve all predicates and recurrence. M5b research-only deferred scalar storage vs predicate aggregation feasibility prioritized; M2c independent and still deferred.

#### Outer raw timing intervals
| Interval | Bellec host ns | Bellec CUDA ms | Frenkel host ns | Frenkel CUDA ms |
|---|---:|---:|---:|---:|
| 0:train_entry -> 1:batch_received | 1102606505 | 1102.5526123046875 | 1008018344 | 1007.723876953125 |
| 1:batch_received -> 1:transfer_entry | 370600 | 0.0017920000245794654 | 123900 | 0.01759999990463257 |
| 1:transfer_entry -> 1:transfer_complete | 10889287 | 10.908063888549805 | 12281883 | 12.311488151550293 |
| 1:transfer_complete -> 1:batch_check_entry | 64900 | 0.0016319999704137444 | 77000 | 0.056063998490571976 |
| 1:batch_check_entry -> 1:batch_finite_entry | 10531589 | 10.607616424560547 | 9264188 | 9.302240371704102 |
| 1:batch_finite_entry -> 1:batch_finite_accepted | 3500596 | 3.4641919136047363 | 3458695 | 3.433216094970703 |
| 1:batch_finite_accepted -> 1:batch_check_accepted | 41300 | 0.0010239999974146485 | 48600 | 0.002047999994829297 |
| 1:batch_check_accepted -> 1:zero_grad_complete | 141500 | 0.174112007021904 | 147500 | 0.18643200397491455 |
| 1:zero_grad_complete -> 1:forward_entry | 52400 | 0.045152001082897186 | 48000 | 0.030719999223947525 |
| 1:forward_entry -> 1:network_activity_entry | 4698092794 | 4698.21875 | 4912801584 | 4912.9697265625 |
| 1:network_activity_entry -> 1:network_activity_accepted | 30401296 | 30.463647842407227 | 27145242 | 27.119552612304688 |
| 1:network_activity_accepted -> 1:forward_exit | 195300 | 0.11683200299739838 | 130401 | 0.10444799810647964 |
| 1:forward_exit -> 1:returned_activity_entry | 39200 | 0.040991999208927155 | 37500 | 0.030719999223947525 |
| 1:returned_activity_entry -> 1:returned_activity_accepted | 3202199 | 3.2442240715026855 | 2822404 | 2.8346240520477295 |
| 1:returned_activity_accepted -> 1:returned_scope_exit | 35100 | 0.001728000002913177 | 54100 | 0.05212799832224846 |
| 1:returned_scope_exit -> 1:history_unpack_complete | 21665597 | 21.772287368774414 | 19485531 | 19.56345558166504 |
| 1:history_unpack_complete -> 1:score_entry | 70300 | 0.0010239999974146485 | 76900 | 0.0009919999865815043 |
| 1:score_entry -> 1:score_complete | 19742798 | 19.782655715942383 | 24997039 | 25.04400062561035 |
| 1:score_complete -> 1:eligibility_entry | 121700 | 0.04726399853825569 | 170500 | 0.13036799430847168 |
| 1:eligibility_entry -> 1:eligibility_complete | 3907297114 | 3907.455810546875 | 4050176055 | 4050.290283203125 |
| 1:eligibility_complete -> 1:handoff_cleanup_complete | 38600 | 0.6973440051078796 | 38500 | 0.02252800017595291 |
| 1:handoff_cleanup_complete -> 1:loss_complete | 8465190 | 7.825407981872559 | 8421289 | 8.492032051086426 |
| 1:loss_complete -> 1:monitoring_complete | 57276927 | 57.336830139160156 | 68237939 | 68.23833465576172 |
| 1:monitoring_complete -> 1:pre_update_entry | 55100 | 0.021503999829292297 | 57900 | 0.005119999870657921 |
| 1:pre_update_entry -> 1:pre_update_accepted | 749499 | 0.7034879922866821 | 649701 | 0.6625279784202576 |
| 1:pre_update_accepted -> 1:optimizer_step_entry | 94000 | 0.07884799689054489 | 202501 | 0.20479999482631683 |
| 1:optimizer_step_entry -> 1:optimizer_step_complete | 139195423 | 139.24453735351562 | 138936330 | 139.00083923339844 |
| 1:optimizer_step_complete -> 1:optimizer_wrapper_complete | 116400 | 0.11878400295972824 | 141701 | 0.08191999793052673 |
| 1:optimizer_wrapper_complete -> 1:masters_accepted | 587799 | 0.5529599785804749 | 610201 | 0.609279990196228 |
| 1:masters_accepted -> 1:optimizer_state_accepted | 900499 | 0.9123839735984802 | 919901 | 0.9584640264511108 |
| 1:optimizer_state_accepted -> 1:m1_cleanup_entry | 596899 | 0.5652480125427246 | 823301 | 0.8161280155181885 |
| 1:m1_cleanup_entry -> 1:m1_cleanup_complete | 40900 | 0.0030720001086592674 | 42901 | 0.0030720001086592674 |
| 1:m1_cleanup_complete -> 2:batch_received | 27893665 | 28.30847930908203 | 29314048 | 29.675519943237305 |
| 2:batch_received -> 2:transfer_entry | 159100 | 0.004095999989658594 | 106300 | 0.0030720001086592674 |
| 2:transfer_entry -> 2:transfer_complete | 17808277 | 17.663999557495117 | 9310915 | 9.061375617980957 |
| 2:transfer_complete -> 2:batch_check_entry | 117400 | 0.02252800017595291 | 34000 | 0.04403200000524521 |
| 2:batch_check_entry -> 2:batch_finite_entry | 497000 | 0.5181440114974976 | 361701 | 0.34406399726867676 |
| 2:batch_finite_entry -> 2:batch_finite_accepted | 7368090 | 7.505919933319092 | 9597816 | 9.669631958007812 |
| 2:batch_finite_accepted -> 2:batch_check_accepted | 157800 | 0.0030720001086592674 | 50800 | 0.0030720001086592674 |
| 2:batch_check_accepted -> 2:zero_grad_complete | 243800 | 0.26521599292755127 | 130700 | 0.11366400122642517 |
| 2:zero_grad_complete -> 2:forward_entry | 79700 | 0.06758400052785873 | 44500 | 0.08089599758386612 |
| 2:forward_entry -> 2:network_activity_entry | 5151395579 | 5152.06689453125 | 5527325203 | 5528.73388671875 |
| 2:network_activity_entry -> 2:network_activity_accepted | 11145208 | 10.633407592773438 | 26427868 | 25.180511474609375 |
| 2:network_activity_accepted -> 2:forward_exit | 129400 | 0.08931200206279755 | 162800 | 0.09574399888515472 |
| 2:forward_exit -> 2:returned_activity_entry | 40400 | 0.052032001316547394 | 42300 | 0.052928000688552856 |
| 2:returned_activity_entry -> 2:returned_activity_accepted | 9864007 | 9.896896362304688 | 23691271 | 23.763904571533203 |
| 2:returned_activity_accepted -> 2:returned_scope_exit | 62100 | 0.022592000663280487 | 71200 | 0.0031999999191612005 |
| 2:returned_scope_exit -> 2:history_unpack_complete | 145500 | 0.16515199840068817 | 144500 | 0.15382400155067444 |
| 2:history_unpack_complete -> 2:score_entry | 32200 | 0.0030720001086592674 | 31000 | 0.0031999999191612005 |
| 2:score_entry -> 2:score_complete | 94800 | 0.4397760033607483 | 94400 | 0.9215999841690063 |
| 2:score_complete -> 2:eligibility_entry | 48700 | 0.0032319999299943447 | 47300 | 0.0031999999191612005 |
| 2:eligibility_entry -> 2:eligibility_complete | 4867577433 | 4867.42724609375 | 5212704423 | 5212.06982421875 |
| 2:eligibility_complete -> 2:handoff_cleanup_complete | 46200 | 0.055424001067876816 | 44700 | 0.05484800040721893 |
| 2:handoff_cleanup_complete -> 2:loss_complete | 229601 | 0.23712000250816345 | 216801 | 0.2043199986219406 |
| 2:loss_complete -> 2:monitoring_complete | 1492702 | 2.8277440071105957 | 1525103 | 2.9930880069732666 |
| 2:monitoring_complete -> 2:pre_update_entry | 32000 | 0.0031999999191612005 | 32300 | 0.0031999999191612005 |
| 2:pre_update_entry -> 2:pre_update_accepted | 2585405 | 1.2852799892425537 | 2668706 | 1.2515840530395508 |
| 2:pre_update_accepted -> 2:optimizer_step_entry | 84500 | 0.07676800340414047 | 88700 | 0.08265600353479385 |
| 2:optimizer_step_entry -> 2:optimizer_step_complete | 397701 | 0.37625598907470703 | 434401 | 0.4233599901199341 |
| 2:optimizer_step_complete -> 2:optimizer_wrapper_complete | 55400 | 0.07472000271081924 | 58300 | 0.07017599791288376 |
| 2:optimizer_wrapper_complete -> 2:masters_accepted | 1949803 | 1.9648640155792236 | 557202 | 0.5604159832000732 |
| 2:masters_accepted -> 2:optimizer_state_accepted | 865302 | 0.8571199774742126 | 861801 | 0.8632640242576599 |
| 2:optimizer_state_accepted -> 2:m1_cleanup_entry | 438501 | 0.43331199884414673 | 426401 | 0.4307839870452881 |
| 2:m1_cleanup_entry -> 2:m1_cleanup_complete | 46700 | 0.03299200162291527 | 44801 | 0.02284800074994564 |
| 2:m1_cleanup_complete -> 2:train_exit | 4360808 | 4.387423992156982 | 5243111 | 6.307136058807373 |

#### Inner raw timing intervals
| Interval | Bellec host ns | Bellec CUDA ms | Frenkel host ns | Frenkel CUDA ms |
|---|---:|---:|---:|---:|
| 1:hidden_entry -> hidden_initialized | 19508379 | 19.584192276000977 | 15112479 | 15.153727531433105 |
| 1:hidden_initialized -> hidden_loop_entry | 577199 | 1.2417919635772705 | 709399 | 1.334656000137329 |
| 1:hidden_loop_entry -> hidden_loop_complete | 4227859413 | 4227.27392578125 | 4474201634 | 4473.85888671875 |
| 1:hidden_loop_complete -> hidden_raw_check_entry | 69300 | 0.03455999866127968 | 260400 | 0.06275200098752975 |
| 1:hidden_raw_check_entry -> hidden_raw_check_accepted | 4191999 | 4.312511920928955 | 3535606 | 3.596640110015869 |
| 1:hidden_raw_check_accepted -> hidden_synaptic_check_accepted | 2779600 | 2.672384023666382 | 2716304 | 2.668351888656616 |
| 1:hidden_synaptic_check_accepted -> hidden_refractory_published | 1678300 | 2.0206079483032227 | 2229503 | 2.292288064956665 |
| 1:hidden_refractory_published -> hidden_clamp_published | 1544700 | 1.3184640407562256 | 1591103 | 1.669119954109192 |
| 1:hidden_clamp_published -> hidden_threshold_published | 2181599 | 2.0592639446258545 | 2140203 | 1.9835200309753418 |
| 1:hidden_threshold_published -> hidden_exit | 18222098 | 18.396255493164062 | 20340132 | 20.51478385925293 |
| 1:eligibility_entry -> eligibility_state_init_entry | 253700 | 0.2128639966249466 | 428001 | 0.43724799156188965 |
| 1:eligibility_state_init_entry -> eligibility_loop_entry | 218200 | 0.23756800591945648 | 350301 | 0.3389439880847931 |
| 1:eligibility_loop_entry -> eligibility_loop_complete | 3906502416 | 3906.6357421875 | 4048853153 | 4049.00146484375 |
| 1:eligibility_loop_complete -> eligibility_finalized | 120999 | 0.08908800035715103 | 201200 | 0.159743994474411 |
| 1:eligibility_finalized -> eligibility_exit | 49400 | 0.11980800330638885 | 52800 | 0.05939200147986412 |
| 1:forward_input_projection_entry -> forward_input_projection_complete | 88059202 | 88.13465881347656 | 79805192 | 79.85282897949219 |
| 1:forward_input_projection_complete -> forward_hidden_entry | 601599 | 0.535968005657196 | 598000 | 0.5485759973526001 |
| 1:forward_hidden_entry -> forward_readout_projection_entry | 4278822587 | 4278.9423828125 | 4523064463 | 4523.189453125 |
| 1:forward_readout_projection_entry -> forward_readout_projection_complete | 293300 | 0.3092480003833771 | 388201 | 0.4063360095024109 |
| 1:forward_readout_projection_complete -> forward_readout_recurrence_entry | 401700 | 0.3399679958820343 | 514001 | 0.4609600007534027 |
| 1:forward_readout_recurrence_entry -> forward_readout_recurrence_complete | 242530074 | 254.11276245117188 | 235509567 | 248.09762573242188 |
| 1:forward_readout_recurrence_complete -> forward_readout_stack_entry | 71700 | 0.02969600073993206 | 72400 | 0.0010239999974146485 |
| 1:forward_readout_stack_entry -> forward_softmax_entry | 2990699 | 0.5713919997215271 | 2953605 | 0.5519359707832336 |
| 1:forward_softmax_entry -> forward_softmax_complete | 27773696 | 18.704383850097656 | 17188427 | 7.1190080642700195 |
| 1:forward_softmax_complete -> forward_activity_entry | 79300 | 0.029952000826597214 | 75300 | 0.09529600292444229 |
| 1:forward_activity_entry -> forward_activity_accepted | 30560496 | 30.583839416503906 | 27272442 | 27.219743728637695 |
| 1:forward_activity_accepted -> forward_exit | 53400 | 0.02969600073993206 | 42101 | 0.02252800017595291 |
| 2:hidden_entry -> hidden_initialized | 594099 | 0.5683199763298035 | 340600 | 0.3399679958820343 |
| 2:hidden_initialized -> hidden_loop_entry | 75800 | 0.06860800087451935 | 74500 | 0.10956799983978271 |
| 2:hidden_loop_entry -> hidden_loop_complete | 4801344573 | 4801.50927734375 | 4788390433 | 4788.54443359375 |
| 2:hidden_loop_complete -> hidden_raw_check_entry | 65901 | 0.02319999970495701 | 88000 | 0.0798719972372055 |
| 2:hidden_raw_check_entry -> hidden_raw_check_accepted | 6065804 | 6.237343788146973 | 5540793 | 5.6341118812561035 |
| 2:hidden_raw_check_accepted -> hidden_synaptic_check_accepted | 4651603 | 4.516960144042969 | 5032995 | 4.943424224853516 |
| 2:hidden_synaptic_check_accepted -> hidden_refractory_published | 1751701 | 3.846656084060669 | 2404997 | 3.7637760639190674 |
| 2:hidden_refractory_published -> hidden_clamp_published | 1583401 | 2.774048089981079 | 2281897 | 2.594399929046631 |
| 2:hidden_clamp_published -> hidden_threshold_published | 3403003 | 0.10335999727249146 | 2480997 | 0.78438401222229 |
| 2:hidden_threshold_published -> hidden_exit | 18394113 | 18.788511276245117 | 18345679 | 18.701887130737305 |
| 2:eligibility_entry -> eligibility_state_init_entry | 198500 | 0.18796800076961517 | 171200 | 0.028511999174952507 |
| 2:eligibility_state_init_entry -> eligibility_loop_entry | 266501 | 0.22819200158119202 | 256499 | 0.1111999973654747 |
| 2:eligibility_loop_entry -> eligibility_loop_complete | 4866224532 | 4866.4189453125 | 5211969124 | 5211.77001953125 |
| 2:eligibility_loop_complete -> eligibility_finalized | 120600 | 0.09804800152778625 | 115700 | 0.08211199939250946 |
| 2:eligibility_finalized -> eligibility_exit | 59900 | 0.048128001391887665 | 57800 | 0.052319999784231186 |
| 2:forward_input_projection_entry -> forward_input_projection_complete | 256600 | 2.0992000102996826 | 203400 | 2.1094400882720947 |
| 2:forward_input_projection_complete -> forward_hidden_entry | 5657693 | 3.976191997528076 | 9899716 | 8.046591758728027 |
| 2:forward_hidden_entry -> forward_readout_projection_entry | 4838379098 | 4838.564453125 | 4825239592 | 4825.52197265625 |
| 2:forward_readout_projection_entry -> forward_readout_projection_complete | 311900 | 8.000736236572266 | 298699 | 1.0721919536590576 |
| 2:forward_readout_projection_complete -> forward_readout_recurrence_entry | 12287909 | 4.370272159576416 | 2913297 | 1.9879679679870605 |
| 2:forward_readout_recurrence_entry -> forward_readout_recurrence_complete | 277433394 | 277.4634704589844 | 676934989 | 676.9469604492188 |
| 2:forward_readout_recurrence_complete -> forward_readout_stack_entry | 79700 | 0.048448000103235245 | 81500 | 0.04831999912858009 |
| 2:forward_readout_stack_entry -> forward_softmax_entry | 3201503 | 3.307744026184082 | 3290696 | 3.350208044052124 |
| 2:forward_softmax_entry -> forward_softmax_complete | 200900 | 0.6899200081825256 | 157900 | 1.5123519897460938 |
| 2:forward_softmax_complete -> forward_activity_entry | 33800 | 0.0030720001086592674 | 45400 | 0.0032319999299943447 |
| 2:forward_activity_entry -> forward_activity_accepted | 11248208 | 10.680671691894531 | 26604368 | 25.233600616455078 |
| 2:forward_activity_accepted -> forward_exit | 40500 | 0.022592000663280487 | 45900 | 0.022784000262618065 |

### Evidence manifest (SHA256)

| File | SHA256 |
|---|---|
| accepted_m4b_SHA256SUMS.txt | 9a52137078d9c450dcd1ea4742cfba9ba67f33455f39689675757119f37dd379 |
| accepted_m4b_archive_identity.txt | 74b45e9db5548a2f3778a87fc6d70a00fff599cd510df96dc437bc8f08281c30 |
| audit_delta.txt | d952b58277cdc9040230811b45c0ab5949cbde56276caf185a1754b2da269eb8 |
| audit_identity.txt | 51a6763e744c69f0c2f075f6ab3cf8b97f7cb18f64ef30a673086d80e0d17547 |
| baseline_identity.txt | 9459734bf2e38070b5b2420412bb10709c7fb5c1082ea2c5d9d6ca89c92b8837 |
| candidate_identity.txt | db2215ad68595f0948b9f69e87acd89f5a7bdaf0117ee3ff6696c7c56c2ae467 |
| delta.txt | 753ddf6ae7828655c788d335a5d99a4b4e60eb6c4c950ce01cfb3c97a36608ad |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa |
| pre_m4b_identity.txt | 9274c36e98797ad48747ee78813ead84b7cfdc50efdb01bfb4673642cbfb9020 |
| accepted_archive.log | f2f86a244bd93276c3544a885b568f3bac2f319b08fcac1313cad6985728b833 |
| check_lightweight_bellec.log | 1c5d77e23868a6022a6998cb5bf5a81730a0b27fc158bcbfc6c4634dad971fb4 |
| check_lightweight_frenkel.log | bc333a1623ee37da4535eb2be5c8a7c50e994234c930a0d489c1d0fa88ea1e83 |
| check_memory_bellec.log | 1163eef55e3fd29d0f2a99ec6f7b2514201d719e08fb3f37108db612f0e10423 |
| check_memory_frenkel.log | bf879329fa697ed5ad6a326a664942053f03c4afeef4b09d73b44c41bb5f1b7f |
| check_profile_bellec.log | d1e1dd810ea89e81297545a57cfd2dc2bdabdd57fda7107f5a3724def82ac95f |
| check_profile_frenkel.log | b3a27f4ed91417fc60a2845854c9c86889e9e0a98dd58108b7c7d8a5bda1a7cc |
| compile.log | a60ac9f132bbb69a5fbf98124cf5d711bc00330b01bcc0c58d385ed13c2dc2f9 |
| lightweight_bellec.log | 7abe4ff8df115e781cc9beaf76c70c6aca33b2c1811c7677182945395f70975a |
| lightweight_frenkel.log | c9ca341bda6df463dcb6313da27030b49ea2e005fbb782b89d3dff3074517c6d |
| memory_bellec.log | 6008271568611a6e93277c59a1b862dcfd7cf60438c9d711a89312faee5a41c0 |
| memory_frenkel.log | 7f9b36b29cda9c1a00b82457e1aeec2c869afc2e09bb4cc7959838782d490870 |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| profile_bellec.log | a0a5217e12557f060ccdfd9518e646c22cd5aceb5b7ec2115814264309cd58f8 |
| profile_frenkel.log | 94d6a2945698771dc35923562b1c673bae5bc84b6915d58b12dc314774f90ab4 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| scope.log | ffa72154865b38de64e023079699104895235677b40fa6e2a33c246b811dafae |
| static.log | 0a2e30bc5e7ee9139b02599088761b29e7d8093c3c5453cff8198e269b11e334 |
| summary.log | d764d52ea27c996097d01f6fa73b7fdb90f88cec311a0500cd3317c41b323101 |
| baseline_m4b_train_snn.py | c24999755002c1e37481f076171de65e91de986a173080bdf0a633ca7a4c279e |
| neuron_models.py | 100bb3b6a35c5e759496021e9c8a90a2b9c46684e488edbcea0f2dab77c03ec4 |
| rsnn_integrity.py | 28013b94447dc0513d6c3d51853ba514424a8e0ed082bcb4ee5f538c150ccb2d |
| snn.py | 1e066b0dc7d5e6b7a4713cdbeb6a2c2fab0684c4d7d98baa82a5b2ca97b6c66f |
| train_snn.py | 80a16c8eaed2487a75b8753aff659e6221acd306ffa35ec141579fe72c92b064 |
| accepted_memory_bellec_candidate.json | 5d7d3bd634694d4fc1767c184465fa07c80cb640369eae73a6e326cd424fc250 |
| accepted_memory_frenkel_candidate.json | 879529aa078e17fa1d2443eaf2d4aa54a95c98a849432012fc6b3428dd582b2d |
| lightweight_bellec.json | 20dca7452eb9eb195b3038eb4197404fc64390b126b7de518813d3c2118f0f9d |
| lightweight_frenkel.json | 3b44cee6b2f15dd7aa470cde46dd2030fb70f645c2e09dcad0e3784f5f91a4c3 |
| m5a_summary.json | 4b8b2f16b33a97e3083be977fe985e6109249f439a067dc213e27501e16fbbbf |
| memory_bellec.json | ed68ea6c9558c433c5434dfbd4cdff0b316887602738e3e4876d05a1223de6ed |
| memory_frenkel.json | 12e0a297aff9a609413a1a5910041fe7320ac48725755a35ccf1933c3e18ae39 |
| profile_bellec.json | d020a47abfe247ee9dc7cc4becd6459768b998f6157de35d5051d774085ece7d |
| profile_bellec_eligibility_operators.json | a8d87e5869aad16864468d83c47f1460c8a36d64df802a7a22c6e6c44ee3b89b |
| profile_bellec_eligibility_operators_summary.json | df1467808018be58cbcf1dd36e6dfa23834c24a338f48e786bdbfd357ef708d5 |
| profile_bellec_hidden_operators.json | 28af3880d24d25eb051b7e08181304d97bfea43a543f8fa0b0da42d9349716f2 |
| profile_bellec_hidden_operators_summary.json | 325184cd4412b12de0b18c65ccec0cf110a4ae900bed2c18dc8f4f5c23464fd5 |
| profile_frenkel.json | 274b208b169b59a597cda3b7a136ec49e012cbbe0a5030cce5aa572ddbe0bd7f |
| profile_frenkel_eligibility_operators.json | dbbbbabc6197b39659a04475a317fc2345f4a207f4a50e91da38bb7223aba2a1 |
| profile_frenkel_eligibility_operators_summary.json | 596504453f6aa6645eed8524a7c77dcb27c33d86edaff6ccc76d4081f771f35c |
| profile_frenkel_hidden_operators.json | b0eeb2621b20dd1e762b678ac9a06158e2fd29fe312f66da625dd7450aa593bf |
| profile_frenkel_hidden_operators_summary.json | 0b3825c740b50a631747bb831bf754df4a3b55af3f2511272c21df3842966cef |

Integration only with unchanged base/head, verified research-only scope, successful PR-specific CI and mergeability, preserve branch. After successful integration, prepare M5b read-only feasibility proposal considering storage and computation independently; no production implementation, new numerical or profiling runs before separate approval. Preserve all finite checks, rejection priority, science, publication, RNG, previous optimizations and 3005-test floor. M2c/M2b/M3c/S4/offloading/recomputation/interleaving deferred.
