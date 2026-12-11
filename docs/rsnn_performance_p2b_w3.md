# P2b W3 — BPTT temporal scaling (2026-12-11)

L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; measured HEAD b2c4048151bd8f9301093cc7dd58c2a0465c96b9; harness SHA256 44851dabc2a74f62c2dd79f2042907301f99b0b2139177db0b36939db723bd6c. Original archive rsnn_p2b_next_report.zip SHA256 9b0aa11b0a8bec1f7b87e033aa3eebfd3f3143a98c782c1a40dcc6e220faeaf8 contains only:
- rsnn_p2b_w3_cpu.json SHA256 eec4a009dd179cede5712479956aa40f8676845728e194291c5eeacf0a70a6ca
- rsnn_p2b_w3_cuda.json SHA256 daa76efc8d0febc6835928be2f51187aad1746641c9189c211745afc9cbffce3

Both COMPLETE, zero exceptions. Same WSL environment and protocol, FP64 B=16,T=1024,H=12,I=24,C=6, 8-bit, seed42, two CPU threads, 3 warmups/arm, 10 paired trials/device. Matching input SHA256 75169e0afaff0ecdc2ffa2bb09133da1d7668cf19faffabea586c1b4e4b6a040, label and all three initial weight hashes across devices. W2 and W3 regenerate input and weights so temporal scaling is descriptive, not isolated with identical weights. No profiler results in archive; profile flag false in both reports.

## Numerical observations
All 24 forward oracle cases/device match nominal-reset oracle; 20/24 voltages match sampled reset. Repeated same scalar fixtures, not independent samples. All 20 paired losses exactly 28.16766451234424, every measured gradient finite, first snapshot exact within each device, CPU RNG differs after every paired update. Larger loss than W2 not a performance or accuracy comparison because sequence length and fixture differ.

## Timing
Milliseconds, median of ten updates/arm. Paired difference zero minus None, positive favours None. Phase medians not additive to median total.

| Device | Arm | Forward | Loss/backward | Adamax | Total | Total range |
|---|---|---:|---:|---:|---:|---|
| CPU | zero | 196.948 | 243.427 | .473 | 442.240 | 417.390–537.545 |
| CPU | None | 175.121 | 243.906 | .428 | 424.266 | 389.001–484.716 |
| CUDA | zero | 1689.698 | 1109.288 | .797 | 2792.195 | 2287.466–3226.140 |
| CUDA | None | 1529.717 | 1115.393 | .875 | 2644.685 | 2110.612–2988.405 |

| Device | Paired forward median (range; positive pairs) | Paired total median (range; positive pairs) | Paired backward median |
|---|---|---|---:|
| CPU | +21.420 (-25.138..56.080; 9/10) | +11.662 (-28.223..126.481; 5/10) | -1.386 |
| CUDA | +170.495 (-40.167..536.307; 9/10) | +126.344 (-130.260..617.499; 8/10) | -15.010 |

Forward reduction from arm medians 11.08% CPU, 9.47% CUDA; total reduction 4.06%, 5.28%. Backward medians nearly equal (~0.2%,0.6% slower with None), consistent with overhead localized to forward, but noisy and not an approved production speedup. W3/W2 total ratios 4.39/4.46 CPU zero/CUDA zero, 4.75/4.58 CPU None/CUDA None, 4x T and fixed B. GPU/CPU ratio 6.31 zero,6.23 None. Do not extrapolate to workstation, larger networks or full epoch. All 20 measured CUDA arms have constant pre-update allocation 19.25684 MiB, peak allocated 37.45264 MiB. No growing live allocation in BPTT; e-prop remains deferred.

## A27
CPU/CUDA loss, output spike and hidden spike hashes match, membrane hashes differ. First snapshot gradients relative L2 vs CPU: .08667760%, .11890975%, 5.59525e-9% input/recurrent/output; max abs .0220698652,.0126268660,1.38611e-9. Counts >1e-10: 288,127,5; all signs same. Master max abs 4.13e-12,1.814e-10,1.11e-16; effective <=1.11e-16. W1/W2/W3 discrepancies vary nonmonotonically, not explained by fixture size. Do not weaken tolerances. P2c first-divergence investigation pending.

## Evidence retention and next action
User requested ZIP exports also under /tmp on laptop. Preserve original evidence separately before /tmp cleanup; no raw reports or archives committed. Newly supplied rsnn_p2a_report.zip SHA256 71c9361dd2f94b586c6a15f7a50416f689e6e47cb00bfed8a07799df1806a7a4 contains all four original P2a files with matching previously recorded checksums plus poetry.lock SHA256 0c43b860559367062b1bf283cdc3d70541df21291ed042046283220af41da28c. This fills the earlier missing lock-file provenance, not a change to the environment.
W2 profiler reports still missing; run/upload separately (same existing P2b protocol; no W3 rerun needed):
```bash
for dev in cpu cuda:0; do
    tag=${dev%%:*}
    poetry run python scripts/research/rsnn_noise_probe.py --device "$dev" --mode bptt --batch 16 --steps 256 --warmup 1 --repeats 1 --profile --output "/tmp/rsnn_p2b_profile_w2_${tag}.json" || break
done
zip -j /tmp/rsnn_p2b_profiles.zip /tmp/rsnn_p2b_profile_w2_cpu.json /tmp/rsnn_p2b_profile_w2_cuda.json
```
If reports already exist, upload them without rerunning; if errors occurred, preserve and upload partial reports, use fresh filenames for retries. Keep Chrome traces local. P2b remains open for profile, selected-model/reload, two-layer noisy sampling/replay and policy approval; no corrections or R1 approval.
