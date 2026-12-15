# P3 D18–D22/D24: real-data validation passed, regression evidence incomplete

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

## Regression blocker
Dedicated log explicitly says ERROR: file or directory not found: scripts/tests/test_event_data_contract.py; collected 0 items. Full suite reports 228 passed in 13.44s (same count as previous D09 suite), does not establish new tests ran, no HEAD or file identity in logs. Remote test file directly fetched at both research/rsnn-performance and exact measured JSON commit e44f7ad07d4c93fa394f8a009bc6aa9cc8382056; blob SHA c51e5de194153c8f4bf7df178a21531fc2436152. Local absence cause unknown, do not assume failed scientific test or successful new suite. Verify checkout/worktree file, restore only missing tracked path if appropriate, rerun dedicated and full suite with HEAD, blob, status, collection and exit codes captured; no need to rerun expensive real-data arms if production/harness unchanged. Preserve original archive and separate retry logs. No new production changes in this review. Data package remains pending acceptance; D09 accepted, D28 gate remains, HPO/early stopping deferred. 
