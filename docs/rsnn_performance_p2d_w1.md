# P2d W1 — eligibility and graph evidence (2026-12-11)

L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; run HEAD 92a2f94c482e4652b3833f2f9891f5664663633d; harness SHA256 d240c02edf39be847723c7fa7f4e2cafd0b7ea1c2ae8d111cbe067610eb0ef3f. Archive rsnn_p2d_w1.zip SHA256 22096ed1f59c337a4874cefc86d3d1bd3bcfa1dd627b025a429e6df120845b4a. Verified member SHA256:
- rsnn_p2d_oracle_cpu.json 7c89c36a24a8ba3b937acc4d91ecf1385447d7ce0c495cbf8bf2826d7bcb3b18
- rsnn_p2d_oracle_cuda.json 1c269a92b2e616da98f2e08f8d28ba34163da07d7c303f23da6480bcbeddd1cf
- rsnn_p2d_memory_cpu.json d2d519a34a7308b0fb18811fb0fc2739892a3d8ae7bef8d75784296fb1edfd5e
- rsnn_p2d_memory_cuda.json 3a2f291b27055d415a08e97aacb486baff0a156f413a3f767efa78f091388df6

All COMPLETE, no top-level errors. 48 tiny cases, 28 independent child processes (7 arms x 2 modes x 2 devices), 224 updates. FP64 synthetic, W1 memory B4/T64/H12/I24/C6, 8-bit, seed42; tiny B2/T5/H2/I2/C3, unquantized, beta=kappa=.5. No production changes or real data.

## Eligibility results
48/48 independent forward and L0 gradient comparisons pass allclose; all accumulation checks pass. Per device and mode, 6/12 cases differ under clamp-only, 6/12 threshold-only, 8/12 combined. Values below maximum absolute differences over tiny cases across devices, not relative improvements:

| Mode | Candidate | Input | Recurrent | Output |
|---|---|---:|---:|---:|
| Bellec | L0 oracle | 1.11e-16 | 1.11e-16 | 4.44e-16 |
| Bellec | clamp only | .159542314 | roundoff | roundoff |
| Bellec | realized threshold only | .111812502 | .073363028 | roundoff |
| Bellec | combined | .159542314 | .073363028 | roundoff |
| Frenkel | L0 oracle | 7.11e-15 | 7.11e-15 | 4.44e-16 |
| Frenkel | clamp only | 4.340875753 | roundoff | roundoff |
| Frenkel | realized threshold only | 3.406872941 | .893746007 | roundoff |
| Frenkel | combined | 4.340875753 | .893746007 | roundoff |

A03 empirically confirmed for input gradients; original fixtures do NOT distinguish recurrent clamp-aware gradients (despite mathematical need). Add targeted recurrent clamp case before closure. A12 confirmed both input and recurrent; positive thresholds only, fixed legacy trajectories, no sampled-reset correction in these comparisons. Magnitudes between modes not comparable as surrogate amplitudes differ. Output unchanged as expected. Frozen recurrence assigned nonzero gradient in all 8 frozen tiny cases (off-diagonal -1.002839236 Bellec, -33.25730835 Frenkel). A08 accumulation verified, no normalization decision yet.

## Memory and equivalence
All 128 matched update comparisons (4 paired comparisons x 8 updates x 2 modes x 2 devices) exact for recorded loss, output/trace, master weight, gradient, optimizer hashes and RNG. Every graph-enabled arm has all three grad.requires_grad=True and hidden/readout membrane histories requiring grad; no_grad arms all false. This establishes equivalence on measured W1 trajectories, not all features. Frozen recurrent master weights unchanged in all frozen arms; .grad still accumulates across updates because optimizer excludes frozen matrix. Graph removal and avoiding frozen gradients are separate changes.

CUDA live allocated MiB after cleanup (first -> eighth update), peak allocated MiB at eighth, total median ms excluding first update (single child process per arm):

| Mode | Arm | Live first -> eighth | Peak eighth | CUDA median | CPU median |
|---|---|---:|---:|---:|---:|
| Bellec | fresh graph | 10.159 -> 24.398 | 24.472 | 137.460 | 28.128 |
| Bellec | fresh clear | 8.125 -> 8.125 | 10.233 | 119.736 | 16.936 |
| Bellec | fresh no_grad | 8.125 -> 8.125 | 8.359 | 109.729 | 14.386 |
| Bellec | reuse graph | 10.170 -> 10.170 | 10.243 | 105.388 | 18.015 |
| Bellec | reuse no_grad | 8.196 -> 8.196 | 8.372 | 109.389 | 17.016 |
| Bellec | frozen graph | 10.135 -> 15.655 | 15.727 | 129.219 | 25.778 |
| Bellec | frozen no_grad | 8.193 -> 8.193 | 8.371 | 105.914 | 14.574 |
| Frenkel | fresh graph | 9.347 -> 17.898 | 17.967 | 133.442 | 29.370 |
| Frenkel | fresh clear | 8.125 -> 8.125 | 9.415 | 125.906 | 24.559 |
| Frenkel | fresh no_grad | 8.125 -> 8.125 | 8.359 | 95.985 | 16.923 |
| Frenkel | reuse graph | 9.358 -> 9.358 | 9.417 | 121.751 | 25.350 |
| Frenkel | reuse no_grad | 8.196 -> 8.196 | 8.372 | 91.967 | 22.440 |
| Frenkel | frozen graph | 9.322 -> 13.092 | 13.151 | 116.508 | 24.742 |
| Frenkel | frozen no_grad | 8.193 -> 8.193 | 8.371 | 105.665 | 15.679 |

Fresh graph retained ~2.034 MiB/update Bellec and ~1.222 Frenkel; explicit grad=None prevents growth, as does no_grad. Reused all-trainable optimizer clears grads and no monotonic growth in eight updates. Reused frozen recurrence grows ~.789/.539 MiB/update, removed by no_grad; final explicit grad=None returns to 8.125 MiB baseline for both reuse/frozen. Strong causal evidence of grad-linked graph retention, not universal leak in all training. The fresh-model case does not clear final inaccessible grads; process exit releases allocations. Frozen rec gradient norm first->last 314.607->402.871 Bellec, 806.017->1072.080 Frenkel, same with/without autograd. No-grad alone does not remove meaningless accumulated frozen gradients. Timing exploratory: separate process/order, seven timed samples, no accepted speedup; Bellec reused CUDA slightly slower without graph in this run.

## Next
User explicitly requested paper fidelity as P2d exit criterion. See separate publication crosswalk. Keep P2d open; no production edit, larger e-prop graph-enabled frozen arms not yet warranted. Need targeted recurrent clamp case, independent paper-equation tests and actual train path integration; evaluate remaining surrogate and reset choices before approval. No real data/test evaluation.
