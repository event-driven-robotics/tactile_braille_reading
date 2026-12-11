# P2d paper probe — measured eligibility shapes and recurrent clamp (2026-12-11)

## Provenance
L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; measured HEAD 364be9f7082f2c05bc2c2dfb944cb0b3164cd506; harness SHA256 c4ee3787b29f08d1eeaa0498fb026ddbfaa7dc30c0304807348db84fb1fb03c4; imported harness SHA256 44851dabc2a74f62c2dd79f2042907301f99b0b2139177db0b36939db723bd6c. Archive rsnn_p2d_paper.zip SHA256 b130d47e7af6c9dbf5b28747a90e2f2a6f8af1dd850dfdbac47b34f80e84a280; verified member hashes:
- rsnn_p2d_paper_cpu.json 178c5dbfeae0c724de2dd9f8d0d535eaa2b636cfbbaf4f2329ce1fa2c04d3b70
- rsnn_p2d_paper_cuda.json 500d2d125b59e13f1d4198e8571dd444b5a4cea19068d83783c1c8d2866f9c92

Both COMPLETE, 16 cases/device, zero errors; torch 2.13.0+cu130, NumPy 2.4.6, FP64, seed42, two CPU threads. B1/I2/H3/C2/T4, exponential hidden retention .5, readout retention 0/.5, soft/hard reset, lower None/-.5, no noise or refractory, gamma .3 for Frenkel and Bellec amplitude .3 at theta=1. Unquantized. Direct finite sums of fixed measured trajectories, not a second recurrence. No production changes.

## Numerical verification
All 32 cases match independent scalar forward v,z,y exactly; probabilities max abs 5.55e-17 CPU, zero CUDA. All 96 gradient matrices exactly match same-device direct finite-sum L0 oracle (exact floating-point numerical equality, not necessarily bitwise signed zero). Cross-device 4/16 full gradient triples exactly equal; max absolute differences input 1.041e-17, recurrent 0, output 5.551e-17. All eight zero-kappa mode pairs exactly match all matrices, including hard/clamped L0 variants. All eight nonzero-kappa pairs differ in hidden input/recurrent gradients, exact output gradients. Max between-mode difference .0878982425 input/.04394912125 recurrent. All recurrent diagonals zero. Confirms central paper algebra within repository conventions, not full original forward equations or chip update.

## Actual torch.zeros calls
All allocation shapes identical across device, clamp setting and kappa at fixed mode/reset. B=1,I=2,H=3. Listed calls include z_prev (not eligibility). No memory/time profiling; this is sum of initial explicit zero allocations, not peak or total storage.
| Mode/reset | Allocation shapes in call order | Bytes |
|---|---|---:|
| Bellec soft | BI,BH,BH,BHI,BHH,BH | 208 |
| Frenkel soft | BI,BH,BH,BH | 88 |
| Bellec hard | BHI,BHH,BH,BHI,BHH,BH | 288 |
| Frenkel hard | BH,BH,BHI,BHH | 168 |
Excluding z_prev: 184/64 bytes soft, 264/144 hard. Verifies that soft-reset Frenkel currently maintains no synapse-specific trace state; hard reset allocates both BHI and BHH. Clamp on/off does not affect L0 allocation because clamp derivative omitted. The corrected general clamp-aware soft-reset local eligibility requires post-specific history; not necessarily a particular dense representation, but shared presynaptic trace alone cannot express it.

## A03 recurrent clamp counterexample
For soft reset, kappa=.5, lower=-.5, neuron 0 emits at t0. At t1 pre-clamp u for postsynaptic neuron 1=-1.25, v=-.5; for neuron 2 u=v=.75. Same presynaptic spike, different clamp gate. Neuron 1 v=1 at t2 (strict threshold, no spike, maximal pseudo-derivative). For synapses from neuron 0, local epsilon traces:
| t | Legacy both postsynaptic neurons | Clamp-aware to neuron 1 | Clamp-aware to neuron 2 |
|---|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 1 | 1 | 0 | 1 |
| 2 | .5 | 0 | .5 |
| 3 | .25 | 0 | .25 |
The lower-bound equality at neuron 1/t0 has derivative 1 under D11; gate at t1 is zero. At t2 the L0 trace still contributes despite sensitivity having been erased. Bellec observed gradient W_rec[1,0]=.1480155879532284, candidate exactly 0; unaffected W_rec[2,0]=.05864476521356771. Frenkel observed W_rec[1,0]=.10406646670701802, candidate exactly 0. Both reset variants show same affected recurrent gradient in this fixture. Max absolute input/recurrent difference for clamp-aware candidate at kappa=.5: Bellec .07400779398/.14801558795; Frenkel .05203323335/.10406646671. At kappa=0 both .05859375/.1171875. Output unaffected throughout. All 16 clamped cases disagree with corrected input and recurrent gradients; all 16 unclamped cases agree. A03 now empirically established for both synapse families/modes. Pre-clamp state from independent forward oracle verified against recorded post-clamp/spike/readout; candidate uses same fixed trajectory, not full corrected code.

## Interpretation and next gate
Publication algebra and allocation checks completed. Preserve clear distinction between neuron-factorized Frenkel (soft stopped reset, no active neuron-specific clamp gate) and extended Frenkel (post-specific local eligibility). D04/D11 approved; not a request to change reset ordering or ignore clamps. Full paper-forward reproduction/HDL not established. The paper crosswalk has outstanding supplement/HDL scope limitations; user should explicitly review whether paper-aligned software baselines or chip-exact reproduction are required. No implementation or speedup approval.

Next P2d: actual train() path on CPU/CUDA, compare grad-enabled vs no_grad for both modes with no frozen and each single frozen matrix, 2 epochs, 7 synthetic samples, batch4 (partial final batch), T64/H12/I24/C6, FP64 quant8, same initial fixture, no real data/test access. Record per-update trace/input hashes, manual gradients and flags, masters, optimizer state, epoch histories and selected weights, frozen grad accumulation and CUDA live/peak allocation. Run no_grad diagnostic around actual train only, no production changes; timing descriptive with instrumentation and validation/DataLoader overhead, not accepted speedup. Clear grads explicitly outside observed training between arms, record post-cleanup memory. No W2/W3 e-prop scaling before review. Expected 16 train cases/device, 64 updates/device; use fresh output path and archive. Review nonpositive sampled threshold policy and gradient sum convention before closure; no P2e/P3 authorization.
