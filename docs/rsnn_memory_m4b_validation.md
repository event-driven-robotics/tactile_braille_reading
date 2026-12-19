# M4b — earlier training-local lifetime reduction

## Reference and scope

Approved after PR28 integration. Integrated M4a 914338dd5909836ffc747d62aff59e14c50e2e60, tree b228a475ed6263c6b2cbcbc267a241dc056b27ac; parents 1ef8e10ec9ac6c78abbf8c5a276c1d8bda04723b and cbeeb08c299098aa1e673647812d05d2d56a7482. PR Health Check 50463803728 successful. Preserve all references, branches and accepted 2957-test floor. Immediate immutable train blob d45488ee265915cdbcfc3d9f29d50f4a66419163. M4a measured first monitoring peak 171467776 bytes with live entry 135274496, extra 36193280, not an isolated kernel. First hidden-phase peak 150460928; whole-train reserved 245366784. Scope only utils/train_snn.py, no production changes elsewhere.

Three local release stages in ordinary native manual training, same eligibility predicate as M1 (eprop and neither debug nor extended). Compute one boolean after returned check for consistent release/cleanup. M4b.1 after existing recs[:3] unpack, del recs and _readout_membrane_history; no list mutation. M4b.2 after successful grads_batch and existing mathematical proxy/input handoff cleanup, del hidden_pre_reset_membrane_history, readout_activity, readout_probabilities. M4b.3 at same successful boundary del x_local. Preserve all original arithmetic, checks, RNG, public signatures, return objects, scopes, one-hot/score/handoff/gradient/loss order, monitoring and optimizer, layer-owned histories. Existing M1 boundary still deletes hidden_spike_history and hidden_refractory_mask. No additional freeing of layer masks, no GC, empty_cache, synchronization, copying or changes to consumers. CPU ordinary route also releases local refs; CPU loader may retain storage; no CPU memory claim. Multiple-copy expanded input has separate storage and original handoff deletion remains. Debug, extended, BPTT, evaluation unchanged. No new exception cleanup or rollback; failed consumer prevents its subsequent deletion. Traceback ownership not an acceptance criterion.

Logical H12 opportunity 10.83984375 MiB before eligibility, 86.71875 MiB cumulative before monitoring (2U+V+input). Not a peak prediction. Conditional 20.033691 MiB whole peak headroom before first hidden phase; other phases may dominate.

## Exact gates

Reviewed exact reversible production delta; preserve public signatures and all unrelated functions. Two historical test adapters only: M1 replay helper retains explicit full history alive expectation for historical train functions and uses [False,False,True,False] at optimizer entry for ordinary M4b (probabilities, hidden membrane, spikes, readout membrane). Historical M3b train reconstruction reverses M4b delta first and verifies M3b blob before original reconstruction. Historical M3b pinned replay passes explicit old/new ownership expectation; no scientific comparisons changed. Existing next-forward/eval and mask/layer-record ownership assertions preserved. Export eleven historical source blobs including immediate M4b; no rebasing references. New focused 48 cases: 16 exact native replay CPU/CUDA FP32/64 Bellec/Frenkel, config0/1 (quantization, reset/clamp/refractory/autapses, copies1/2, frozen recurrent, metrics on/off), full and partial batches, two epochs and eval; 8 excluded native routes; 24 faults on rejected second batch (returned activity, missing handoff, post-eligibility, post-monitoring, pre-update and post-update). Actual weakrefs at returned check, score, eligibility, monitoring, optimizer and prior M1 cleanup; exact input/expanded storage alias and CUDA original-input release; no CPU allocator inference. Exact entire scientific replay, no tolerances. Cumulative 3005=2957+48; zero failures/errors/skips on qualified machine. Static executable compile/AST and observer reverse checks before any numerical execution.

## Bounded performance validation

Same established B128/T3700/I24/H12/C6 FP32 Q8 hard/clamp/refractory synthetic workload, two full batches, one epoch, no eval, local_loader, qualified Python3.11.15/torch2.13.0+cu130/CUDA13/RTX3070. Four serial fresh memory arms paired baseline/candidate per Bellec/Frenkel. Both sources verified; M4a research observation statements inserted only into isolated train namespace, source reverse and AST equality verified for each arm. Matched observation boundaries including after history unpack and after full handoff/release. Actual K regions at both activity checks, M2a 7400 writes and M1b weakrefs retained. Original input same object as expanded for one copy, no retained observer tensors. Actual candidate readout membrane dead after unpack; hidden membrane/probabilities/input dead after eligibility cleanup; hidden spikes alive until M1. Compare complete scientific evidence including histories/layouts/gradients/optimizer/metrics/RNG. Raw native timing fields saved separately, heavy observation timing not primary. Reset allocator peak once; independently verify adjacent phase bounds, exact only when high-water increases or endpoints coincide. Report baseline reproduction of M3b, observed whole peak and local release savings. Existing practical screen >=5% allocated reduction at least one mode, neither >5% regression.

After scientific and memory comparisons, four lightweight timing arms plus four diagnostic timing arms, serial fresh processes, Bellec baseline then candidate, Frenkel candidate then baseline in each protocol. Twelve total arms, one pair per mode/protocol. No extra repetitions authorized. Same native workload and code, lightweight only inserts callback copying native batch_seconds list after batch loop; no per-phase synchronization, no hashing/weakref/allocator instrumentation in timed train. Compile source before timing, synchronize before/after train; record train wall and process CPU time, builder wall (includes setup), raw batch seconds, all native timing keys and throughput. Final scientific evidence outside timed train; compare exact final results to memory evidence subset. Diagnostic arms insert same coarse observation statements with CUDA events and host monotonic timestamps, no per-step/chunk synchronization, retrieve after completion. Separate network activity check, native activity check, whole-input finite check, transfer, forward, score, eligibility, monitoring, optimizer and cleanup. CUDA event elapsed is stream elapsed, not summed kernel busy time; host intervals may include launch/wait overhead. Diagnostic timing not primary; no runtime claim from synchronized heavy memory arms. Prospective >5% median lightweight wall-time increase in either mode triggers review; one sample per arm is descriptive, not statistical non-regression evidence. Report raw ratios and both screens independently; no automatic acceptance. Alternating order across modes is limited order control, not replication. Repeat only with separate approval. No broad timing sweep or research training.

Stop at M4b validation/evidence gate. M3c/M2b/M2c/S4/recomputation/offloading/interleaving deferred. No numerical execution claimed at preparation.


## First validation attempt — harness failure, not accepted (2026-12-19)

Candidate 9a46696cf4ada648562b1012c03fff36a85fda33, tree d947dd15b306000121a2a5098e81fdfa3b9e786d. Archive results/rsnn_memory_m4b/validation_20261219T082008Z_y3ihfR.zip, 147359 bytes, SHA256 d8b850a2f4a365e30594e56e27ff6cf63b591b398e0bf6be38611a54afbec46c; supplied sidecar matches, ZIP CRC and 29/29 internal checksums pass. All eleven exported historical source Git blobs independently verified, including immediate train d45488ee265915cdbcfc3d9f29d50f4a66419163. Qualified environment and pip check pass. Static 12 PASS records plus six reversible observer AST cases pass. Focused 0/48 passed (48 identical IndexError failures; no skips, 17.86 seconds incidental), XML SHA256 982af3576fe33091ef3e8cecb4b87b97be4bea47dcdf9f65d77c09791a8ee97f, log SHA256 7e5ae74bf8aecd34c6f016f18c7e1b129035465d9f7b5e546f35da6a784d5bc7. Exit 1; full regression and all twelve measurement arms not reached. Preserve this failed archive and original commit, not scientific acceptance.

Cause: M4b baseline arm compiled pinned train before exercise installed its nested replay observers. Its private globals snapshot included the outer ownership observer but not the inner replay forward/gradient/pre-update/evaluation/loader wrappers. Adamax step is patched on the shared optimizer class, so the inner step observer was reached with its refs list empty. Correct only the new M4b harness: compile the unchanged hash-verified reference at actual invocation (same approach as M3b), verify bindings in the decorated function's underlying globals, then execute. No production modification, changed baseline, weakened assertion, reduced test count or changed measurement protocol. Retry focused and cumulative gates with same environment before any performance arms. Further failures, if any, require independent review. 


## Formal acceptance — 2026-12-19

User accepted all three M4b stages. Validated corrected candidate b0e18669b1a36769ea7416d20e9ac3624ff8c41d, tree a79093a40dc48b458a1e3b859bd8ec40ec75d8b3; immutable integrated M4a base 914338dd5909836ffc747d62aff59e14c50e2e60 / b228a475ed6263c6b2cbcbc267a241dc056b27ac. PR28 post-merge CI 50464164155 passed. Production train blob 77291cea62f5529f720bc767f6ec2428217d67c7. No executable changes in acceptance; retain failed attempt and correction commits, both archives and supplied sidecars. Successful archive results/rsnn_memory_m4b/validation_20261219T082808Z_JfXRPk.zip (498234 bytes), SHA256 fefd56a2865c6bb643940ba8308e69e6dcb8ea4238e8f81539059c4d0ab5b423, exit 0. Both archives independently reopened, CRC clean, external SHA256 matches, internal manifest 29/29 failed attempt and 61/61 success (unique names). All eleven historical exported Git blobs verified: baseline_m1_train_snn.py c3f126333a94f0992c3bd8934a02c485f3784ae0; baseline_m1b_snn.py 1e299a066cd811f267b681fddfd257783e53ed8a; baseline_m2a_neuron_models.py a390ba10ea0a60e4c9fdcf77c729c76165598033; baseline_m2a_snn.py 380f4d1b212a80457226cbcefe226643bae92ee3; baseline_m3b_rsnn_integrity.py 113c2b1566501abab919f841c3e8a606e26c3ba6; baseline_m3b_snn.py dd11e3473a7c865ad58023500b90de16835f818a; baseline_m3b_train_snn.py b65cda49ef117c167b5a78b27a8fe27cd56c934d; baseline_m4b_train_snn.py d45488ee265915cdbcfc3d9f29d50f4a66419163; baseline_neuron_models.py eb69f863221ff937ca9bcbb70b5c350ee37df642; baseline_snn.py 8743141870e4cc4dcf7d7314f04dab7455161ab1; baseline_train_snn.py c7ce2319108529041aff9affa52ce57083c924f0. Qualified external environment $HOME/.local/share/rsnn-envs/integration-ri-qualified/.venv, Python3.11.15, torch2.13.0+cu130, CUDA13, RTX3070, pip check passed. Preserve environment manifest. 12/12 static, 6/6 observer AST, 48/48 focused (15.50s), 3005/3005 cumulative (183.01s, 20 existing warnings), unique JUnit identities, zero failures/errors/skips. Twelve arms completed: full scientific objects exact in four memory arms (histories, layouts, handoffs, layer records, gradients, masters, Adamax, metrics and RNG); eight timing arms exact final scientific subset, not full per-batch hashes. No new tolerances.

### Accepted memory and ownership

Identical raw allocator bytes per mode:

| Measurement | Baseline | Candidate |
|---|---:|---:|
| Whole allocated peak | 171467776 | 156176896 |
| Whole reserved peak | 245366784 | 169869312 |
| First hidden phase peak allocated | 150460928 | 150460928 |
| Second hidden peak allocated interval | [134621696,171467776] | [156176896,156176896] |
| Train exit allocated | 19928576 | 19928576 |
| Distinct returned storage | 68198400 | 68198400 |
| B1 after unpack live | 135266816 | 123900416 |
| B1 after handoff cleanup live | 135269888 | 42995200 |
| B1 monitoring entry live | 135274496 | 42999808 |
| B1 monitoring exit live | 135287296 | 43012608 |
| B1 monitoring allocated peak interval | [171467776,171467776] | [43012608,150460928] |
| B1 monitoring reserved peak | 207618048 | 169869312 |
| B1 M1 cleanup live | 66087424 | 19950080 |
| B2 after unpack live | 134285824 | 123927040 |
| B2 after handoff cleanup live | 134285824 | 43354624 |
| B2 monitoring entry live | 134285824 | 43354624 |
| B2 monitoring exit live | 134297600 | 43366400 |
| B2 M1 cleanup live | 66099200 | 19961856 |

Allocated saving 15290880 bytes = 14.58251953125 MiB (8.917642% approximately; 8.918% rounded), reserved 75497472 bytes = 72 MiB (30.769231%). Both pass practical screen. Readout membrane released after unpack (B1 saving 11366400 bytes), hidden membrane, probabilities and input after successful handoff cleanup (B1 saving 92274688 bytes = 88 MiB; B2 90931200 = 86.71875 MiB). B1 excess 1.28125 MiB relative to logical opportunity is allocator difference, not attribution to a tensor. B1 cleanup saving 46137344 bytes = 44 MiB. All four candidate batches verified original/expanded input same object/storage 45465600 bytes, all four histories available during validation, after unpack [true,true,true,false], after eligibility cleanup [false,false,true,false], all four dead at M1 cleanup. Input dead after eligibility on CUDA; previous input released before next transfer. Historical baseline retains all through optimizer and input to next binding. Multiple-copy, CPU/CUDA, excluded and fault paths tested; no CPU RSS claim. M2a 7400 writes/batch, M1b projection and step weakrefs, M3b both activity checks actual K coverage: seven tensors/check, four large with 18 bounded regions and three small whole checks. 16 checks across four memory arms/two batches/two checks, 288 bounded regions, 48 small whole checks; prior histories dead at next forward. 68 samples and 67 transaction bounds per arm verified. Monitoring no longer sets maximum; first candidate monitoring peak upper bound 150460928, saving at least 20.033691 MiB. Exact whole peak 156176896 = 148.94189453125 MiB first reached in second hidden phase, entry live 89156096 with cumulative peak 150460928, exit live 135293440. First hidden exact 143.49072265625 MiB. Second baseline hidden peak only interval, cannot infer regression. Reserved peak 162 MiB. No isolated kernel attribution. Cumulative pre-M1 allocated 281.104980 -> 148.941895 MiB (47.02%); reserved 350 -> 162 MiB (53.71%); descriptive cross-campaign only.

### Raw computational-time evidence

One paired sample per mode; no statistical non-regression or reproducible speedup claim. Bellec change +3.63246319656%, Frenkel -2.72696560872%; neither exceeds +5% prospective review threshold. No extra repetitions or reruns. Timings are separate from exact scientific evidence. All timing arms native batch count [2], train evaluation and validation [0.0], one epoch. The following table records the raw values (seconds except samples/s); each native metric has a single epoch entry, and batch durations are the two raw elements of that epoch.

| Protocol mode arm | Train wall | Process CPU | Builder wall | Samples/s | Batch 1 | Batch 2 | Native epoch | Native optimization | Native mean | Native median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lightweight bellec baseline | 18.846500788999947 | 19.024556999999998 | 19.049560450999707 | 13.58342340926324 | 9.099063821000072 | 8.754391146999751 | 17.85722436900005 | 17.855070568999963 | 8.926727483999912 | 8.926727483999912 |
| diagnostic bellec baseline | 19.17350095599977 | 19.555529900000003 | 19.536054755999885 | 13.351760880158535 | 9.33112786799984 | 8.755636187000164 | 18.090432255999986 | 18.08839045500008 | 9.043382027500002 | 9.043382027500002 |
| lightweight bellec candidate | 19.53109299400012 | 19.6497528 | 19.714802947000408 | 13.107305365789937 | 9.444100239000363 | 9.107016080999983 | 18.55509341800007 | 18.552712318999966 | 9.275558160000173 | 9.275558160000173 |
| diagnostic bellec candidate | 20.223886409999977 | 20.5502289 | 20.427252873999805 | 12.658298944629026 | 9.857615234999685 | 9.25425413000039 | 19.115486261000115 | 19.113425862999975 | 9.555934682500038 | 9.555934682500038 |
| lightweight frenkel baseline | 19.06307946600009 | 19.3814411 | 19.29429860600021 | 13.429099976034207 | 9.515029493999918 | 8.435737290000361 | 17.955217968999932 | 17.95255957800009 | 8.97538339200014 | 8.97538339200014 |
| diagnostic frenkel baseline | 19.42143145 | 19.5909081 | 19.602408808999826 | 13.181314706851847 | 9.727899183000318 | 8.715956745999847 | 18.447811529999854 | 18.445571029000348 | 9.221927964500082 | 9.221927964500082 |
| lightweight frenkel candidate | 18.5432358449998 | 18.679522 | 18.7200137599998 | 13.805573209544796 | 9.472525159999805 | 8.086398557999928 | 17.562493019000158 | 17.560413518999667 | 8.779461858999866 | 8.779461858999866 |
| diagnostic frenkel candidate | 18.604884174999825 | 18.809539899999997 | 18.812423071000012 | 13.759827666328507 | 9.331974800000353 | 8.263114760999997 | 17.599835761000122 | 17.59675756100023 | 8.797544780500175 | 8.797544780500175 |

Heavy memory-arm native timing fields (diagnostic only; no runtime comparison): epoch/optimization/mean/median seconds, count 2 and evaluation/validation 0.0 in each arm:
- Bellec baseline 17.974277548999908 / 17.972269748000144 / 8.98491627400017 / 8.98491627400017.
- Bellec candidate 17.87255581799991 / 17.870132616999854 / 8.933797058499977 / 8.933797058499977.
- Frenkel baseline 18.442822609999894 / 18.44045191000032 / 9.218879955000148 / 9.218879955000148.
- Frenkel candidate 17.73845773200037 / 17.735925231999772 / 8.866665065999996 / 8.866665065999996.

All 65 consecutive diagnostic intervals per arm, raw host elapsed seconds / CUDA stream elapsed milliseconds (not summed kernel busy time). Batch-number prefixes distinguish first/second batches. No phase timing in lightweight arms. Forward interval includes internal activity validation, so do not sum overlapping durations.

| Interval | Bellec baseline | Bellec candidate | Frenkel baseline | Frenkel candidate |
|---|---|---|---|---|
| 0:train_entry -> 1:batch_received | 1.1262184 / 1126.0250244140625 | 1.149256862 / 1149.1273193359375 | 0.995462928 / 995.1739501953125 | 1.026592792 / 1026.33837890625 |
| 1:batch_received -> 1:transfer_entry | 0.0001824 / 0.002047999994829297 | 0.000189701 / 0.0019839999731630087 | 0.0001229 / 0.002047999994829297 | 0.0001565 / 0.13078400492668152 |
| 1:transfer_entry -> 1:transfer_complete | 0.0128059 / 12.782848358154297 | 0.016184705 / 16.185344696044922 | 0.014242305 / 14.267616271972656 | 0.014503885 / 14.428256034851074 |
| 1:transfer_complete -> 1:batch_check_entry | 0.0000784 / 0.045823998749256134 | 0.0000903 / 0.02598400041460991 | 0.0001424 / 0.061216000467538834 | 0.0000918 / 0.02566399984061718 |
| 1:batch_check_entry -> 1:batch_finite_entry | 0.0170153 / 17.035263061523438 | 0.007065802 / 7.114367961883545 | 0.009185403 / 9.20678424835205 | 0.008495492 / 8.57100772857666 |
| 1:batch_finite_entry -> 1:batch_finite_accepted | 0.0034065 / 3.403775930404663 | 0.003465201 / 3.471359968185425 | 0.003463701 / 3.4359359741210938 | 0.003503197 / 3.4885759353637695 |
| 1:batch_finite_accepted -> 1:batch_check_accepted | 0.0000672 / 0.08432000130414963 | 0.0000823 / 0.05539200082421303 | 0.0000569 / 0.04681599885225296 | 0.000059599 / 0.0010239999974146485 |
| 1:batch_check_accepted -> 1:zero_grad_complete | 0.0002468 / 0.20572799444198608 | 0.0002746 / 0.2764799892902374 | 0.0001959 / 0.19379200041294098 | 0.0001669 / 0.19148799777030945 |
| 1:zero_grad_complete -> 1:forward_entry | 0.0000998 / 0.10316800326108932 | 0.0001027 / 0.17843200266361237 | 0.0000643 / 0.06617599725723267 | 0.0000682 / 0.05734400078654289 |
| 1:forward_entry -> 1:network_activity_entry | 4.863787522 / 4863.96630859375 | 4.925679278 / 4926.25048828125 | 4.967152846 / 4967.31982421875 | 4.763200485 / 4763.36865234375 |
| 1:network_activity_entry -> 1:network_activity_accepted | 0.050703336 / 50.67366409301758 | 0.053674613 / 53.226497650146484 | 0.029392616 / 29.373151779174805 | 0.03208558 / 32.065086364746094 |
| 1:network_activity_accepted -> 1:forward_exit | 0.000072 / 0.03481600061058998 | 0.0000953 / 0.027648000046610832 | 0.0000685 / 0.03993599861860275 | 0.0000665 / 0.038015998899936676 |
| 1:forward_exit -> 1:returned_activity_entry | 0.000045 / 0.048128001391887665 | 0.0000634 / 0.04710400104522705 | 0.0000407 / 0.04918399825692177 | 0.0000418 / 0.040832001715898514 |
| 1:returned_activity_entry -> 1:returned_activity_accepted | 0.003131302 / 3.1418240070343018 | 0.011349203 / 11.482111930847168 | 0.003913602 / 3.9505600929260254 | 0.002798098 / 2.8193280696868896 |
| 1:returned_activity_accepted -> 1:returned_scope_exit | 0.0000418 / 0.025407999753952026 | 0.0001771 / 0.11468800157308578 | 0.0000916 / 0.0798719972372055 | 0.0000501 / 0.026399999856948853 |
| 1:returned_scope_exit -> 1:history_unpack_complete | 0.036581126 / 36.63462448120117 | 0.036307909 / 36.29056167602539 | 0.024065113 / 24.12646484375 | 0.021197587 / 21.284832000732422 |
| 1:history_unpack_complete -> 1:score_entry | 0.0000743 / 0.02457600086927414 | 0.0000787 / 0.07577600330114365 | 0.0001074 / 0.03788800165057182 | 0.0000782 / 0.0010239999974146485 |
| 1:score_entry -> 1:score_complete | 0.023679917 / 23.728544235229492 | 0.034601008 / 34.79654312133789 | 0.021943712 / 22.143999099731445 | 0.023753184 / 23.798784255981445 |
| 1:score_complete -> 1:eligibility_entry | 0.0001331 / 0.0896959975361824 | 0.0001273 / 0.002047999994829297 | 0.000186701 / 0.05734400078654289 | 0.0001191 / 0.07289600372314453 |
| 1:eligibility_entry -> 1:eligibility_complete | 3.958133336 / 3958.278076171875 | 4.418697322 / 4418.73388671875 | 4.414334255 / 4414.44775390625 | 4.117208015 / 4117.361328125 |
| 1:eligibility_complete -> 1:handoff_cleanup_complete | 0.0000594 / 0.06963200122117996 | 0.0000653 / 0.020479999482631683 | 0.0001296 / 0.10956799983978271 | 0.0000678 / 0.021503999829292297 |
| 1:handoff_cleanup_complete -> 1:loss_complete | 0.009954307 / 9.955327987670898 | 0.004932201 / 4.981760025024414 | 0.010207005 / 10.233856201171875 | 0.009128494 / 9.184255599975586 |
| 1:loss_complete -> 1:monitoring_complete | 0.094950769 / 97.25132751464844 | 0.097708826 / 97.73977661132812 | 0.067221138 / 69.47532653808594 | 0.101534437 / 101.54188537597656 |
| 1:monitoring_complete -> 1:pre_update_entry | 0.0000857 / 0.005119999870657921 | 0.0000593 / 0.004095999989658594 | 0.0000633 / 0.004095999989658594 | 0.0000662 / 0.020479999482631683 |
| 1:pre_update_entry -> 1:pre_update_accepted | 0.003493602 / 1.3527040481567383 | 0.0007278 / 0.7659519910812378 | 0.002714602 / 0.449535995721817 | 0.002020699 / 2.0398080348968506 |
| 1:pre_update_accepted -> 1:optimizer_step_entry | 0.000217701 / 0.1669120043516159 | 0.0001015 / 0.07372800260782242 | 0.0001534 / 0.14643199741840363 | 0.0001586 / 0.15667200088500977 |
| 1:optimizer_step_entry -> 1:optimizer_step_complete | 0.206086549 / 206.0738525390625 | 0.202013652 / 202.07513427734375 | 0.133636975 / 133.71084594726562 | 0.206794071 / 206.89202880859375 |
| 1:optimizer_step_complete -> 1:optimizer_wrapper_complete | 0.0001328 / 0.09318400174379349 | 0.0001289 / 0.0798719972372055 | 0.0001307 / 0.11776000261306763 | 0.0001352 / 0.09830400347709656 |
| 1:optimizer_wrapper_complete -> 1:masters_accepted | 0.0006336 / 0.6379520297050476 | 0.000580101 / 0.5693439841270447 | 0.0005815 / 0.5335040092468262 | 0.0005953 / 0.5652480125427246 |
| 1:masters_accepted -> 1:optimizer_state_accepted | 0.000788601 / 0.7895039916038513 | 0.0008506 / 0.8908799886703491 | 0.000845501 / 0.8744959831237793 | 0.000941499 / 0.9154559969902039 |
| 1:optimizer_state_accepted -> 1:m1_cleanup_entry | 0.0006086 / 0.6123520135879517 | 0.000609 / 0.5744640231132507 | 0.0007848 / 0.7795519828796387 | 0.0006608 / 0.6676480174064636 |
| 1:m1_cleanup_entry -> 1:m1_cleanup_complete | 0.0000665 / 0.06143999844789505 | 0.0000431 / 0.021503999829292297 | 0.0000561 / 0.0027199999894946814 | 0.000046 / 0.020479999482631683 |
| 1:m1_cleanup_complete -> 2:batch_received | 0.024126718 / 24.665088653564453 | 0.020540305 / 20.987903594970703 | 0.023635914 / 23.745664596557617 | 0.024079585 / 24.4899845123291 |
| 2:batch_received -> 2:transfer_entry | 0.000289 / 0.0030720001086592674 | 0.000171 / 0.004095999989658594 | 0.0001022 / 0.002623999956995249 | 0.000122299 / 0.0030720001086592674 |
| 2:transfer_entry -> 2:transfer_complete | 0.012436209 / 12.236800193786621 | 0.012324904 / 12.116991996765137 | 0.013427207 / 13.532544136047363 | 0.010399394 / 10.147839546203613 |
| 2:transfer_complete -> 2:batch_check_entry | 0.0000837 / 0.020479999482631683 | 0.0000669 / 0.0030720001086592674 | 0.0001016 / 0.004095999989658594 | 0.0000602 / 0.06143999844789505 |
| 2:batch_check_entry -> 2:batch_finite_entry | 0.0003397 / 0.35123199224472046 | 0.0003712 / 0.37273600697517395 | 0.000628501 / 0.6481919884681702 | 0.0003748 / 0.3409920036792755 |
| 2:batch_finite_entry -> 2:batch_finite_accepted | 0.009679207 / 9.743359565734863 | 0.009705802 / 9.81708812713623 | 0.009710705 / 9.729023933410645 | 0.009276394 / 9.374719619750977 |
| 2:batch_finite_accepted -> 2:batch_check_accepted | 0.0000937 / 0.0030720001086592674 | 0.000107 / 0.0030720001086592674 | 0.0000627 / 0.04095999896526337 | 0.0000878 / 0.0030720001086592674 |
| 2:batch_check_accepted -> 2:zero_grad_complete | 0.0001512 / 0.17817600071430206 | 0.0001576 / 0.21606400609016418 | 0.0002036 / 0.2017280012369156 | 0.0001556 / 0.19763199985027313 |
| 2:zero_grad_complete -> 2:forward_entry | 0.0000525 / 0.08191999793052673 | 0.0000496 / 0.0030720001086592674 | 0.0000835 / 0.11878400295972824 | 0.0000506 / 0.0030720001086592674 |
| 2:forward_entry -> 2:network_activity_entry | 4.58676779 / 4587.427734375 | 4.853204782 / 4865.880859375 | 4.926794891 / 4938.412109375 | 4.25512445 / 4265.64404296875 |
| 2:network_activity_entry -> 2:network_activity_accepted | 0.011015605 / 10.541055679321289 | 0.022317004 / 9.822208404541016 | 0.022184506 / 10.729472160339355 | 0.019925201 / 9.555968284606934 |
| 2:network_activity_accepted -> 2:forward_exit | 0.0001384 / 0.04095999896526337 | 0.0001084 / 0.07372800260782242 | 0.0001153 / 0.021503999829292297 | 0.0000771 / 0.020479999482631683 |
| 2:forward_exit -> 2:returned_activity_entry | 0.000047 / 0.058368001133203506 | 0.0000445 / 0.0030720001086592674 | 0.0000462 / 0.07372800260782242 | 0.000048 / 0.06451199948787689 |
| 2:returned_activity_entry -> 2:returned_activity_accepted | 0.010078804 / 10.12019157409668 | 0.011491302 / 11.561984062194824 | 0.009941603 / 9.977855682373047 | 0.0108657 / 10.893312454223633 |
| 2:returned_activity_accepted -> 2:returned_scope_exit | 0.0000878 / 0.06758400052785873 | 0.0001008 / 0.04403200000524521 | 0.0000922 / 0.0655359998345375 | 0.0000595 / 0.020479999482631683 |
| 2:returned_scope_exit -> 2:history_unpack_complete | 0.000166 / 0.15360000729560852 | 0.0001958 / 0.18943999707698822 | 0.0002323 / 0.2252800017595291 | 0.0001187 / 0.1730560064315796 |
| 2:history_unpack_complete -> 2:score_entry | 0.000035201 / 0.0030720001086592674 | 0.0000295 / 0.0030720001086592674 | 0.0000268 / 0.0030720001086592674 | 0.000043 / 0.0030720001086592674 |
| 2:score_entry -> 2:score_complete | 0.0000907 / 0.5294079780578613 | 0.000088 / 0.43724799156188965 | 0.0000853 / 0.4259839951992035 | 0.0000806 / 0.43007999658584595 |
| 2:score_complete -> 2:eligibility_entry | 0.000047 / 0.0030720001086592674 | 0.0000478 / 0.0030720001086592674 | 0.000063 / 0.0030720001086592674 | 0.0000426 / 0.002047999994829297 |
| 2:eligibility_entry -> 2:eligibility_complete | 4.09030795 / 4090.06787109375 | 4.317430237 / 4317.298828125 | 3.698665916 / 3698.53857421875 | 3.917958537 / 3917.834228515625 |
| 2:eligibility_complete -> 2:handoff_cleanup_complete | 0.0000673 / 0.021503999829292297 | 0.0000714 / 0.021503999829292297 | 0.0000777 / 0.021503999829292297 | 0.0001228 / 0.08806400001049042 |
| 2:handoff_cleanup_complete -> 2:loss_complete | 0.0002001 / 0.21196800470352173 | 0.000192099 / 0.21094399690628052 | 0.0001863 / 0.2017280012369156 | 0.0004543 / 0.45977601408958435 |
| 2:loss_complete -> 2:monitoring_complete | 0.002458701 / 5.793791770935059 | 0.001203899 / 1.7408000230789185 | 0.001766701 / 5.232639789581299 | 0.0033055 / 3.4539520740509033 |
| 2:monitoring_complete -> 2:pre_update_entry | 0.0001078 / 0.005119999870657921 | 0.0000298 / 0.0030720001086592674 | 0.0000328 / 0.004095999989658594 | 0.0000391 / 0.07475200295448303 |
| 2:pre_update_entry -> 2:pre_update_accepted | 0.004610601 / 1.3967360258102417 | 0.001868798 / 1.363968014717102 | 0.004704201 / 1.2728320360183716 | 0.004613701 / 4.387135982513428 |
| 2:pre_update_accepted -> 2:optimizer_step_entry | 0.0001499 / 0.1382399946451187 | 0.0000904 / 0.08499199897050858 | 0.0000887 / 0.08191999793052673 | 0.0001496 / 0.14668799936771393 |
| 2:optimizer_step_entry -> 2:optimizer_step_complete | 0.0004032 / 0.3758080005645752 | 0.0003936 / 0.37273600697517395 | 0.0003637 / 0.34303998947143555 | 0.0006373 / 0.6404479742050171 |
| 2:optimizer_step_complete -> 2:optimizer_wrapper_complete | 0.0000571 / 0.07680000364780426 | 0.0000588 / 0.07680000364780426 | 0.000054 / 0.0727040022611618 | 0.0001491 / 0.1515520066022873 |
| 2:optimizer_wrapper_complete -> 2:masters_accepted | 0.0004086 / 0.4126720130443573 | 0.000433399 / 0.43827199935913086 | 0.0004748 / 0.48025599122047424 | 0.0015626 / 1.5652480125427246 |
| 2:masters_accepted -> 2:optimizer_state_accepted | 0.000639901 / 0.6399999856948853 | 0.000906099 / 0.9082880020141602 | 0.001448401 / 1.4663679599761963 | 0.0024138 / 2.4065918922424316 |
| 2:optimizer_state_accepted -> 2:m1_cleanup_entry | 0.0004317 / 0.43724799156188965 | 0.0004103 / 0.4280320107936859 | 0.0004999 / 0.4925439953804016 | 0.0006703 / 0.6812160015106201 |
| 2:m1_cleanup_entry -> 2:m1_cleanup_complete | 0.0000531 / 0.04095999896526337 | 0.0000573 / 0.021503999829292297 | 0.0000607 / 0.043007999658584595 | 0.0000507 / 0.043007999658584595 |
| 2:m1_cleanup_complete -> 2:train_exit | 0.004191301 / 4.217855930328369 | 0.004137596 / 4.164608001708984 | 0.004559201 / 4.580351829528809 | 0.0052305 / 5.243904113769531 |

### Evidence manifests

Successful archive (61 files; SHA256):

| File | SHA256 |
|---|---|
| baseline_identity.txt | 9274c36e98797ad48747ee78813ead84b7cfdc50efdb01bfb4673642cbfb9020 |
| candidate_identity.txt | 04547e208a21ed3946e9579544a8614bb6020f9d4d29343a70195c823f73adb1 |
| delta.txt | 7c36dd51796aa99ae7e7f248d6468f100d5f2b99d4e38990c3a636267f097fb0 |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa |
| m1_baseline_identity.txt | b168c354cc4e42d52f1991926140950fae4766fa5217de8ffb90e1594ea15b58 |
| m1b_baseline_identity.txt | adbd19e9ef0dfb97a71d0cbe32ea996aaec19feb0b35fef185658a352c143507 |
| m2a_baseline_identity.txt | 417cf485d21bad2b737dfc4d1f4f4b0402b8dbefad2664c0e7b9cc633fb00c72 |
| m3a_baseline_identity.txt | a39afe4315aade10436aba7b75bdf3a93a2616dafcb68122258c3bf6e0042604 |
| m3b_baseline_identity.txt | 8469a88b6e82672b96cc9bb66903a646302d2dfd288cc298df34d3c7ec5da162 |
| s1_baseline_identity.txt | d9696178f6a25d54462747f16a609a0d411cc6919969ff2dfec5573a244ba5ea |
| s2_baseline_identity.txt | 9406669132ebc0e90baa2100cdebc680678c1959846874f598071afd49af6bfb |
| full_count.log | b9566e203efc89ad754cbc4961f6c9c8690cd78aafd08ff4c3f8130b7beada85 |
| full_regression.log | 43cd4f0c3e34ccfee2c8d5d1dcf81bd9147a97d4f3aaf079cd1fd2bbc1a6560c |
| m4b_count.log | 5f9f2b4d4325f3732cf1e4c7aa14374a740a3d4acf4ef1eaf5c0139c6cdacaff |
| m4b_focused.log | 2ce0a93f8329f15062ebf0d2ff05b0e971e31d7ed3c906731fd3f085d374b11b |
| memory_bellec_baseline.log | 4d46499f230bbb4342a1a13c29b520c6288cdce5eb182b2abaa0803bd15e85cb |
| memory_bellec_candidate.log | a398298412fad8ac8cf3e7ef0f497c9d06cf6238d37528585c0b1dca30c36f28 |
| memory_frenkel_baseline.log | fe1627555b851e4726e330a19206d713f92dc7793cc5dd6700930b24e2ad02d0 |
| memory_frenkel_candidate.log | 8ed812c6678981360c742dbf96e6fec3691fab95a075ead42c2ab5d0aca262c4 |
| memory_summary.log | bc71cb39e4400601bded8af6ddbf69150ce764448f826b728889f45d1b53f1a7 |
| observer_static.log | a9417ac19619b6336f146edeb5e67d64cb7675900254594936cd93c7a0889e29 |
| performance_summary.log | 4755e7bdb99a20a773154510dffff9f10b222705498623665f0b7d8b1f8fc8ce |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| static.log | 3825af2ea754656e097745ca13c157cdabb1ecb18b6ee75a216abc6f19ec5b10 |
| timing_diagnostic_bellec_baseline.log | e83fe7111c2927e4a80ffd4fd0b3410075bb5814086fd3e9ba9b0021ae5944b6 |
| timing_diagnostic_bellec_candidate.log | 5067b73765d784d22f4b452b8daf095bd1ca8ded86b8bcdb12f77bebd965ea7c |
| timing_diagnostic_frenkel_baseline.log | c0e536ae2953ad49b71f917471fdf2c2c4da13c5ac1f2a1fe33fe9cd28596541 |
| timing_diagnostic_frenkel_candidate.log | 54643b1856f6d4a0f49240b30b79fdeee6059cc0fc66943876d064f4a63e9e91 |
| timing_lightweight_bellec_baseline.log | 485b8cfee416ded89486d5108731a0bbb4f6bc0755144132e5c80cd5734e69ad |
| timing_lightweight_bellec_candidate.log | cc3c6e65bfc5f3b1087e1f62767e944c4168b45497ca94afdf39e946285fd569 |
| timing_lightweight_frenkel_baseline.log | 3e03f8bac552e9f171e01151de4625812ea2b38917da1021b8069a5424aafc41 |
| timing_lightweight_frenkel_candidate.log | ffd11c26dc074d1417d8c01b58617dc6ca4d063f2bd8debcc57a79a411aebe30 |
| baseline_m1_train_snn.py | 7eff8de03218d7b8643fe0f61a72f7613a6e846dce6cf2629ad487edb51e4452 |
| baseline_m1b_snn.py | 92674015c9624e24534c36fa09747c33547556d3accc0d3a5783de7fb4f2d08d |
| baseline_m2a_neuron_models.py | 0ac4b1d21b46fdd29bd6d90ba330bc2be86237cb9b94e8e95cf4a13274dc22f7 |
| baseline_m2a_snn.py | 94a87c39cb0baeafdbd6a68832264af646d984e9293d3fb419407b8c34a10785 |
| baseline_m3b_rsnn_integrity.py | 497426ee31644af78c6bdd7b9adf9695134cd2c7ca0aeaaefaa1a8f1fe502669 |
| baseline_m3b_snn.py | bc2e72310e4e2bc2cd54cefaca66af8241ad40c653728f3cb11f408167b5dd02 |
| baseline_m3b_train_snn.py | c13f619c0bded23981db6382770614c78a73d6d0efe32471ca52914f70a62395 |
| baseline_m4b_train_snn.py | c24999755002c1e37481f076171de65e91de986a173080bdf0a633ca7a4c279e |
| baseline_neuron_models.py | 8437403e79933ff63db896a677e2be9bfeb04224dbdfb10b32697beef0785270 |
| baseline_snn.py | e95dd8c701b8c9507dcaad049d7b423cd4539b51c826baa428e84511369ea38e |
| baseline_train_snn.py | e3d9b519bf11a2aa88b4f046a05349a6453fe2311fb373847da235ba8b336244 |
| full_regression.xml | 31de8160479faaa0bc0c4fa1d283dedef20159e836bf0ddd51df9e849987e170 |
| m4b_focused.xml | 9a83c18410b3e8b2908e859923ea97eba582015e88a33076744bedb22b29660e |
| memory_bellec_baseline.json | 3094c9db2cd056dffea1685a57f332f37586f86009d6572c1aaa04e1623b0770 |
| memory_bellec_candidate.json | 5d7d3bd634694d4fc1767c184465fa07c80cb640369eae73a6e326cd424fc250 |
| memory_frenkel_baseline.json | cecf46454cef4f041b22690c6298ceedfbda2e1000731ca96b8c3a4b9bfa613a |
| memory_frenkel_candidate.json | 879529aa078e17fa1d2443eaf2d4aa54a95c98a849432012fc6b3428dd582b2d |
| memory_summary.json | bc71cb39e4400601bded8af6ddbf69150ce764448f826b728889f45d1b53f1a7 |
| performance_summary.json | 4755e7bdb99a20a773154510dffff9f10b222705498623665f0b7d8b1f8fc8ce |
| timing_diagnostic_bellec_baseline.json | b5a8c9847f3175634f479659c44ab245b114eb9c9c77b1bab5dfb22af7ca6286 |
| timing_diagnostic_bellec_candidate.json | e258ee313845a2c3fad23d88253285bcacd58c9131ca30267d77f09567e54c6f |
| timing_diagnostic_frenkel_baseline.json | 2bc0e67300af8d27d3e72ce2931f89563e51238dde5c2a8c29236be3198d07c9 |
| timing_diagnostic_frenkel_candidate.json | a794d8810195eae8b0f5c75734e02f10520bc6dea3861dbbee7f4623fa2354e3 |
| timing_lightweight_bellec_baseline.json | 48bbe828314dea42d9e3524f0a735ed714985d423b13b6ba52256d47bea15397 |
| timing_lightweight_bellec_candidate.json | 1412135eff77bf85d6f15416ef62a933eb6098bebda47aad53515f9248d5a033 |
| timing_lightweight_frenkel_baseline.json | 82f6ea42a4194330e5e177e2185ba3af6c5d200c3c230f8206276d4e5d94e27d |
| timing_lightweight_frenkel_candidate.json | c73f669bfb7e9195743ccf5c00545cc1cb90e6b3b6ebec616fd96be08704d3c1 |

Failed archive (29 files; SHA256; preserve original sidecar and archive unchanged):

| File | SHA256 |
|---|---|
| baseline_identity.txt | 9274c36e98797ad48747ee78813ead84b7cfdc50efdb01bfb4673642cbfb9020 |
| candidate_identity.txt | d22532070b453458f0cab4dbdabddb97f0fd2e17829d55491e9c394de6d42fd5 |
| delta.txt | 4033a936ada3237c06ab632aaa41591b28918674a866f5ef69437a47d95e3a21 |
| environment.txt | ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067 |
| exit_status.txt | 4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865 |
| m1_baseline_identity.txt | b168c354cc4e42d52f1991926140950fae4766fa5217de8ffb90e1594ea15b58 |
| m1b_baseline_identity.txt | adbd19e9ef0dfb97a71d0cbe32ea996aaec19feb0b35fef185658a352c143507 |
| m2a_baseline_identity.txt | 417cf485d21bad2b737dfc4d1f4f4b0402b8dbefad2664c0e7b9cc633fb00c72 |
| m3a_baseline_identity.txt | a39afe4315aade10436aba7b75bdf3a93a2616dafcb68122258c3bf6e0042604 |
| m3b_baseline_identity.txt | 8469a88b6e82672b96cc9bb66903a646302d2dfd288cc298df34d3c7ec5da162 |
| s1_baseline_identity.txt | d9696178f6a25d54462747f16a609a0d411cc6919969ff2dfec5573a244ba5ea |
| s2_baseline_identity.txt | 9406669132ebc0e90baa2100cdebc680678c1959846874f598071afd49af6bfb |
| m4b_focused.log | 7e5ae74bf8aecd34c6f016f18c7e1b129035465d9f7b5e546f35da6a784d5bc7 |
| observer_static.log | a9417ac19619b6336f146edeb5e67d64cb7675900254594936cd93c7a0889e29 |
| pip_check.log | 9261363b733079a641c2e4cc9bc46ffa1d8336945a87f807b6cf68847dbc9b09 |
| runtime.log | 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42 |
| static.log | 3825af2ea754656e097745ca13c157cdabb1ecb18b6ee75a216abc6f19ec5b10 |
| baseline_m1_train_snn.py | 7eff8de03218d7b8643fe0f61a72f7613a6e846dce6cf2629ad487edb51e4452 |
| baseline_m1b_snn.py | 92674015c9624e24534c36fa09747c33547556d3accc0d3a5783de7fb4f2d08d |
| baseline_m2a_neuron_models.py | 0ac4b1d21b46fdd29bd6d90ba330bc2be86237cb9b94e8e95cf4a13274dc22f7 |
| baseline_m2a_snn.py | 94a87c39cb0baeafdbd6a68832264af646d984e9293d3fb419407b8c34a10785 |
| baseline_m3b_rsnn_integrity.py | 497426ee31644af78c6bdd7b9adf9695134cd2c7ca0aeaaefaa1a8f1fe502669 |
| baseline_m3b_snn.py | bc2e72310e4e2bc2cd54cefaca66af8241ad40c653728f3cb11f408167b5dd02 |
| baseline_m3b_train_snn.py | c13f619c0bded23981db6382770614c78a73d6d0efe32471ca52914f70a62395 |
| baseline_m4b_train_snn.py | c24999755002c1e37481f076171de65e91de986a173080bdf0a633ca7a4c279e |
| baseline_neuron_models.py | 8437403e79933ff63db896a677e2be9bfeb04224dbdfb10b32697beef0785270 |
| baseline_snn.py | e95dd8c701b8c9507dcaad049d7b423cd4539b51c826baa428e84511369ea38e |
| baseline_train_snn.py | e3d9b519bf11a2aa88b4f046a05349a6453fe2311fb373847da235ba8b336244 |
| m4b_focused.xml | 982af3576fe33091ef3e8cecb4b87b97be4bea47dcdf9f65d77c09791a8ee97f |

Integrate only after scope, exact head/base and PR-specific CI verified; preserve implementation branch and all historical references. M5 read-only audit after integration: hidden recurrence temporary allocation and retained layer records, eligibility arithmetic intermediates and kernel-launch overhead. Both memory and computational time co-primary, exact science mandatory. No production modification or experiment authorized; M3c/M2b/M2c/S4/offloading/recomputation/interleaving deferred.
