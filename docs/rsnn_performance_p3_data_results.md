# P3 D18–D22/D24: real-data and regression validation passed

2026-12-15. Archive rsnn_p3_data.zip SHA256 5b6cdcea401001b1e54d1bd1d1edc593a15b5fa6ab38fb2594eb4b2d14f9f7cb, directly inspected, ZIP integrity OK. Members SHA256:
- rsnn_p3_data_tests.txt 200c8304697aa23c3656c80bf2a748a64741fbfaeddb78c842db50e3fddee693
- rsnn_p3_data_full_suite.txt 072b233bc33c6c472398af8caf81e2a6caa5de676ce461ed99ba96cbc0ee8aef
- rsnn_p3_data_cpu.json 343612ff0004d57712288e48daa9136a36ab498a1f1c64c235380591b3f52770
- rsnn_p3_data_cuda.json c140f62b311212f6e33a404284990c1f359f577fe20aa48c7504f8e1591a50c5

Both JSON COMPLETE, errors empty, measured HEAD e44f7ad07d4c93fa394f8a009bc6aa9cc8382056, harness SHA256 c25584859306878f1455d390b82a11d1a336e59d25d46de546cdc646a9628b01. D09 unchanged. Exact audited source hash cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02. Both CPU/CUDA agree on full ordered train/validation membership, legacy/corrected tensor hashes and labels. Actual corrected loader matches independent floor oracle for all selected records under enforced probe assertions; no real held-out event rasterization/evaluation by probe.

## Real-data coordinates
| Split | Legacy occupied | Corrected occupied | Recovered | Changed coordinates | Changed samples |
|---|---:|---:|---:|---:|---:|
| Train |856719|865723|9004|1381562|840/840|
| Validation |241783|243913|2130|391846|240/240|
| Total |1098502|1109636|11134|1773408|1080/1080|

Additional floor changes zero on both splits for the measured 1ms grid. Legacy ordered membership, input and label hashes exactly equal archived P2g references. Corrected FP32 input SHA256 train 1c87d305d504f176862028136d7b6181e7515222b2da18080d27f7ca33a094f4; validation 1c20d7ebf0147c11c487db54cc31ddfa355e918b42f2413e414c5972a55204b8. Ordered membership train cbd30562ad7b465519c940297b8983b3e881b692fcdc7860ef75e20cbce77b8b; validation 778d5195d405503aafea20cdaee1f31a4a0b42dac9ab188e36094f7ba9f93073. All expected P2e coordinates, physical inverse mapping and split/label acceptance targets pass. Not proof of every boundary/schema/provenance case.

## Paired one-epoch training with accepted D09 dynamics
Four complete arms, seven updates each, all final master weights finite. Initial weights equal across all arms; starting/ending RNG fingerprints match within device across input variants. Both arms use same membership/seed and D09, FP32, B128/T3700/H12, 8bit, lr .07944159, BPTT, no held-out evaluation.
| Metric | CPU shifted | CPU canonical | CUDA shifted | CUDA canonical |
|---|---:|---:|---:|---:|
| Online expected accuracy |.16329365|.17222222|.16329365|.17222222|
| Validation expected accuracy |.16666667|.16666667|.16666667|.16666667|
| Total loss batch mean |5.18051658|4.44600914|5.18051658|4.44600918|
| Sample-weighted online NLL |3.82099442|3.61021162|3.82099442|3.61021163|
| Online output silence |.82976190|.51071429|.82976190|.51071429|
| Validation output silence |1|1|1|1|
| Validation hidden mean spike count |.015625|.20208333|.015625|.20208333|
| Wall seconds |122.2445|113.4790|117.6847|120.1269|
| Optimization seconds |118.8182|109.7144|103.8862|103.9893|
| Validation seconds |3.2964|3.6267|13.6171|15.9624|

CUDA peak allocated 472.664/472.652 MiB shifted/canonical. Actual validation all 240 samples, all readout scores zero, full ties, loss ln(6) to FP32 accuracy. Chance accuracy not convergence; online silence reduction not proof of improved classification. Preserve corrected physical representation; revisit trainability in P4, no hyperparameter change or extra HPO/early stop work. Loader time sums selected chunks CPU .415329 ->2.229754s, CUDA-host .468759 ->2.390524s. Different interception and additional hashing/validation/manifest work; descriptive only. Sequential single epoch arms, no speedup claim.

## Original regression blocker (resolved by retry below)
Dedicated log explicitly says ERROR: file or directory not found: scripts/tests/test_event_data_contract.py; collected 0 items. Full suite reports 228 passed in 13.44s (same count as previous D09 suite), does not establish new tests ran, no HEAD or file identity in logs. Remote test file directly fetched at both research/rsnn-performance and exact measured JSON commit e44f7ad07d4c93fa394f8a009bc6aa9cc8382056; blob SHA c51e5de194153c8f4bf7df178a21531fc2436152. Local absence cause unknown, do not assume failed scientific test or successful new suite. Verify checkout/worktree file, restore only missing tracked path if appropriate, rerun dedicated and full suite with HEAD, blob, status, collection and exit codes captured; no need to rerun expensive real-data arms if production/harness unchanged. Preserve original archive and separate retry logs. No new production changes in this review. Data package remains pending acceptance; D09 accepted, D28 gate remains, HPO/early stopping deferred. 


## Regression retry and acceptance recommendation (2026-12-15)

Archive rsnn_p3_data_tests_retry.zip directly inspected, ZIP integrity OK, SHA256 e280c68feaae7e5f0800ddf13a7ae39fb226ede50f5cf9fae2ad5fbc5579681e. Members:
- rsnn_p3_data_tests_retry.txt b817fad6a49d9bf8268f542f92750793df42936aad6899407a52e362b40ffe03
- rsnn_p3_data_full_suite_retry.txt fe7c148e15859ed84e3bb5b677a39d95e21cda53bede5de696b30326156042ba

Both logs identify HEAD 5b02acef28f58ca5d34dbad2e9430279d92c0f90, with no short-status output. Dedicated log records test blob c51e5de194153c8f4bf7df178a21531fc2436152, exactly matching repository file at original measured HEAD e44f7ad07d4c93fa394f8a009bc6aa9cc8382056. GitHub commit comparison confirms retry is three commits ahead, zero behind, with only docs/rsnn_performance_p3_correction_register.md, docs/rsnn_performance_p3_data_results.md and docs/rsnn_performance_plan.md changed. No production, test or harness difference. Original real-data numerical evidence therefore remains applicable; no repeat needed.

Dedicated 100 passed in 6.42s (95 new contract tests plus 5 existing pipeline tests); full suite 323 passed in 9.87s, exactly 95 more than previous 228-test D09 baseline. No failures or skips reported; full suite includes actual CUDA D09 and existing NNI integration tests. Dedicated coverage: 36 physical marker/copy/projection cases, two explicit historical one-based imports, three aggregate boundary tests, six invalid events, six invalid selections, ten invalid contracts, one explicit empty-row compatibility test, one ordered identity and record-only metadata test, four actual NNI producer cases including silence, 18 individually isolated adjacent boundary markers, four exact simulation lengths, one malformed excluded-class test and three historical nested containers. Existing five pipeline cases verify stratified splits and sample-weighted accuracy. All pass. The original missing-file cause is still unknown; blocker resolved without production changes.

Recommendation: accept D18–D22/D24 for implemented scope, with prior measured caveats. Dedicated producer tests exercise NNI FA/SA and sigma-delta, not end-to-end execution of every historical standalone encoder; historical notebooks and hardware address protocol not migrated. Real-data validation covers only audited G–L dataset, 1ms resolution, seed42 train/validation; no new grouping or held-out evaluation. One-epoch validation remains silent/chance in both arms; no converged learning benefit claimed. D28 temporary checkpoint compatibility gate and D31 artifact consumers remain pending, as documented; D23 delayed-output unchanged. No new scientific decision, production edit or R1 approval. User acceptance required before next package D01–D04/D10–D11.

## User acceptance (2026-12-15)

User explicitly accepted D18–D22 and D24 with the documented caveats and authorized D01–D04/D10–D11. Data package closed for its validated scope. Preserve the historical encoder/notebook/hardware limitations, silent one-epoch validation, D28 temporary checkpoint gate and D31 artifact requirements. D09 previously accepted; no R1 promotion.
