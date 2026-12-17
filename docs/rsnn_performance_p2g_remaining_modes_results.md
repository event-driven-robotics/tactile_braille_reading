# P2g.1 remaining realistic FP32 modes

2026-12-15. Archive directly inspected: rsnn_p2g_remaining_modes.zip SHA256 70ca4ff75dcfbabf29f4ea1411bd0d1ea083a08641475ec1df085651806b23d4, ZIP integrity OK.
Measured HEAD b972db89a48cb636e35db16eaf98f3e27f1f9a4e; harness SHA256 83e60f779b6da4930820e6b10a714e125e9c1f79182d2f8c26d9ff60aec6f785, same as linear baseline.
Members (SHA256):
- bptt_exponential_cpu: edc29f41246d41072ae23d3ea9cffb483f46333412cd9bfa807b59a895001ace
- bptt_exponential_cuda: 6085ad781d072a3e603244d59d465102dad083c88b9d44fa4b59f243fc204e81
- bellec_cpu: 7015244bba60dd3b7e69348184599fcb45a3d6a327bbb59fc28bf7446c301485
- bellec_cuda: 7ed52b7589791a18d5e21b01c90cff082f2a0545ea0edb34563fbff989c8d8d4
- frenkel_cpu: 841ea7459612bb265ed4aa212e3cba87493835fbc938d0faee40dce294872478
- frenkel_cuda: 5a74e7e59d64289c82787db130d5b7bc8e0ae808477250e6eebe18b399b119e2

Six COMPLETE, errors empty, two epochs x seven updates per arm (84 updates total), all final masters finite. Dataset SHA256, full ordered split records (including input/label hashes and occupied counts), initial master/Q hashes identical across six. Membership/input hashes agree with linear baseline report. FP32, TF32 false, highest matmul precision, tau60ms exponential, graph-enabled native e-prop, same configured batch128, T3700, H12, G–L, 8bit, seed42, strict expected evaluation, no fixed-weight train pass. L0 shifted preprocessing preserved; no real held-out evaluation. All selected epoch2. No accepted R1 or speedup.

## Timings (seconds)
| Mode/device | Wall 2 epochs | Epoch1 | Epoch2 | Opt1 | Opt2 | Val1 | Val2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| exp BPTT CPU |251.1767|128.8378|122.2281|125.5485|118.3571|3.2828|3.8636|
| exp BPTT CUDA |216.8390|108.8019|107.8103|95.9103|94.4784|12.8451|13.3197|
| Bellec CPU |51.3228|25.9658|25.3499|23.4930|23.1101|2.4701|2.2368|
| Bellec CUDA |124.7639|64.5645|60.1867|57.6211|53.2841|6.9017|6.8954|
| Frenkel CPU |42.2454|20.7002|21.5374|18.6844|19.2586|2.0121|2.2746|
| Frenkel CUDA |123.2801|60.0097|63.2535|53.2263|55.4145|6.7405|7.8318|

CUDA/CPU wall ratios .863293,2.430964,2.918187 respectively. Linear baseline 246.1226/236.0947 CPU/CUDA. All GPU validation slower than CPU, and e-prop optimization slower on GPU. Single trajectory per arm, no statistical speedup, no exclusive causal attribution. Native timings omit callback overhead; wall includes callbacks. Learning rules/objectives differ, no algorithm equivalence/ranking claim based on two epochs.

## Memory (MiB)
| Mode | CUDA peak allocated e1/e2 | CUDA peak reserved e1/e2 | CUDA live at callback e1/e2 | CPU parent HWM e1/e2 |
|---|---|---|---|---|
| exp BPTT |375.13/375.79|484/484|84.48/84.60|2351.41/2359.62|
| Bellec |1902.34/1902.03|2096/2096|1057.21/1057.57|4251.52/4301.08|
| Frenkel |1143.55/1143.24|1302/1306|630.85/631.20|3192.04/3242.12|

All fit laptop 4095.56 MiB device. Bellec peak 5.06x BPTT, Frenkel3.04x, Frenkel39.9% lower than Bellec. No growing peak over two epochs, substantial live e-prop allocations; consistent with earlier graph-retention/trace evidence, contributions not isolated. CPU parent HWM excludes workers. Not continuous GPU contention measurement.

## Learning
| Mode/device | Online acc1/2 | Val acc1/2 | Total loss batch mean1/2 |
|---|---|---|---|
| exp BPTT CPU |.165675/.167659|.166667/.180556|14.867093/1.816653|
| exp BPTT CUDA |.165675/.166667|.166667/.180556|14.867094/1.816311|
| Bellec CPU |.223810/.270238|.237500/.320833|249.450664/155.527130|
| Bellec CUDA |.223810/.265476|.237500/.304167|249.450657/158.610753|
| Frenkel CPU |.215476/.285714|.237500/.283333|256.027103/155.535782|
| Frenkel CUDA |.215476/.285714|.237500/.266667|256.027087/162.266458|

Within each mode first epoch same online/val accuracies and all three Q hashes CPU/CUDA, master hashes differ. Epoch2 Q differs all matrices except exp BPTT recurrent Q still equal. CPU RNG differs after both epochs in all modes; batch order not measured. Cannot ascribe later trajectory differences solely to precision or linear leak; A06/A23 remains relevant. No accuracy convergence/relative learning-rule efficacy established. E-prop monitoring NLL not manual-gradient objective. A14 discrepancy persists (epoch2 classification batch mean vs sample-weighted online NLL: exp CPU1.790275/1.790869, CUDA1.791759/1.791759; Bellec CPU155.527130/161.995511, CUDA158.610753/164.909117; Frenkel CPU155.535782/162.498193, CUDA162.266458/166.581334).

P2g.1 complete as descriptive realistic baseline, eight arms total including [linear BPTT](rsnn_performance_p2g_bptt_linear_results.md). P2g.2 matched phase/kernel profiling and targeted A14/A26 baselines, P2g.3 A16/A24 policies remain. All D01–D31 approved; no production edits or P3 authorization.
