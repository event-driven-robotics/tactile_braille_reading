# P2g.1 realistic FP32 BPTT linear baseline

2026-12-15. Accepted as initial descriptive legacy measurement, not scientific reference or statistical speedup. L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; measured HEAD ad2e645a09b0fa082a9bc91c774cb1fed86ad4a7; harness SHA256 83e60f779b6da4930820e6b10a714e125e9c1f79182d2f8c26d9ff60aec6f785. Archive directly inspected, rsnn_p2g_bptt_linear.zip SHA256 96c773dd8d29466ca7806c8a13e600cea3e8a6689326df7d937e968a0af2d7d5; ZIP integrity OK.
- CPU JSON SHA256 e322cf46bbb86a5204eb04e6bedf4cb6c7b34d2cd68eb9c6ff6414929cad6065
- CUDA JSON SHA256 90ad9a50c66dca0a320256c8fef64f8650b8e72447d2662fd0212475e4ea252c

Both COMPLETE, errors empty, two epochs and seven optimization batches/epoch, all three final master matrices finite. Strict training checks passed for reported run; not proof of all D27 checks. Native FP32, highest FP32 matmul precision, TF32 false. Python3.11.15, Torch2.13.0+cu130, NumPy2.4.6, WSL6.18.40.1, two CPU threads, RTX A500 Laptop GPU driver596.86. Same config and initial master/Q hashes across devices. No fixed-weight training evaluation (interval0); validation each epoch. Test sentinel, no held-out feature evaluation. Legacy shifted FA/SA and linear decay deliberately retained.

## Dataset identity
Both reports match SHA256 cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02, seed42 G–L. Ordered source IDs unique and train/validation disjoint. Both report identical membership, input and label hashes. Train [840,3700,24] 856719 occupied bins, validation [240,3700,24] 241783, matching P2e. Each class 140/40. Ordered membership SHA256 train cbd30562ad7b465519c940297b8983b3e881b692fcdc7860ef75e20cbce77b8b, validation 778d5195d405503aafea20cdaee1f31a4a0b42dac9ab188e36094f7ba9f93073. FP32 input SHA256 train 8e189d8a2fc667962b2e00c4775d4e76ef681722ab25ffa99c6fdaa8fea9dfd0, validation 94f1c84ff661b8242b84e5529d31e22fe6413e1cfbe53287e8012d9bf80aefe8. Load/verification time CPU1.688/CUDA1.705s separate from training. No historical run membership equivalence inferred.

## Timing (seconds)
| Quantity | CPU epoch1 | CPU epoch2 | CUDA epoch1 | CUDA epoch2 |
|---|---:|---:|---:|---:|
| Native epoch |121.6913|124.2976|115.2478|120.6027|
| Optimization |118.4077|120.9322|99.8188|106.5300|
| Batch mean |16.9078|17.2687|14.2557|15.2102|
| Batch median |17.2589|18.8451|14.5355|15.7634|
| Validation |3.2778|3.3604|15.3842|14.0606|

Total train() wall CPU246.1226/CUDA236.0947 (1.04247x CPU/CUDA ratio, CUDA4.07% shorter). Sum optimization239.3399/206.3489 (1.15988x); validation6.6382/29.4448 (CUDA4.43565x slower). Native epochs exclude callback write overhead, total includes it. CPU/GPU train different trajectories after first epoch, not fixed-state paired kernel benchmark. Single two-epoch trajectory/device, cold start and changing weights, no repetitions/dispersion estimate or performance guarantee. Validation imbalance motivates phase/kernel profiling, not evidence of exclusive cause. No direct comparison with historical workstation or FP64 timing.

CUDA peak allocated 375.132/375.787 MiB epoch1/2, peak reserved484 MiB each, callback live84.479/84.604 MiB. Peak reset at callbacks; use epoch values not post-train reset peak. GPU before snapshot0MiB used,59C,11.29W; after583MiB,58C,7.72W, snapshots not continuous contention/power measurement. Parent process RSS epoch CPU2295.160/2330.465 MiB, CUDA2633.082/2639.199; HWM CPU2386.215 MiB overall, CUDA2681.098 MiB overall. Not whole system or worker aggregate. Full workload fits laptop GPU.

## Learning and selection
| Metric | CPU epoch1 | CPU epoch2 | CUDA epoch1 | CUDA epoch2 |
|---|---:|---:|---:|---:|
| Online expected accuracy |.15952381|.24067460|.15952381|.22361111|
| Validation expected accuracy |.26041667|.26041667|.26041667|.25972222|
| Legacy total loss batch mean |29.50199727|30.46500043|29.50199808|31.79296139|
| Classification loss batch mean |14.60243634|9.61091008|14.60243716|10.81736864|
| Sample-weighted online classification NLL |14.63408602|10.03822033|14.63408603|11.21328875|
| L2 contribution batch mean |14.87421553|20.82683427|14.87421588|20.94824627|

Initial master and effective hashes match across devices. Epoch1 all three master hashes differ but all three effective Q hashes match, equal online/validation accuracies and nearly equal losses. Epoch2 both master and Q hashes differ. CPU RNG differs after epoch1 (known copy RNG coupling A06/A23, see P2d), batch order not recorded here; cannot attribute subsequent divergence exclusively to arithmetic/linear leak or prove identical inputs by batch. CPU selects epoch2 on tie (>= legacy), CUDA selects epoch1, verified selected hashes. No claim of converged accuracy or HPO comparison. A14 real runtime metric discrepancy confirmed: logged batch-mean classification loss differs from online sample-weighted NLL for unequal final batch. E.g. CPU epoch2 9.61091008 vs10.03822033, CUDA10.81736864 vs11.21328875. These are aggregate metrics with same online forward scores, not separate losses for optimization. Debug axis/projection targeted baseline still needed. Do not change objective or reinterpret batch-dependent regularizers as dataset-wide objective. Intentional undefined fixed-weight train metrics are tagged NaN because interval0.

Next: same unchanged harness, same data/config/seed, BPTT exponential and both native graph-enabled e-prop modes CPU/CUDA sequentially, two epochs each. Record failures without fallback. P2g.2 phase/kernel profiling and targeted A14/A26 runtime evidence, P2g.3 A16/A24 policies still pending. D01–D31 approved; P3 not authorized, no production changes or R1.
