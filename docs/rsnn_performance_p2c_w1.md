# P2c W1 — independent dynamics and first divergence (2026-12-11)

## Provenance
L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; measured HEAD 79126368c119d081f4746b77982a46a98d228f49; harness SHA256 e27b365848cafc71a8f140096a48fd7a7f9e033edaeecf0e22678a05d64cbab2; imported timing harness SHA256 44851dabc2a74f62c2dd79f2042907301f99b0b2139177db0b36939db723bd6c.
Archive rsnn_p2c_w1.zip SHA256 87d2356d569cebf6f2c5b75a47598ad2d588a029c97617d8e6a5a0d2487aaf47, member rsnn_p2c_w1.json SHA256 2101bcfff7f722df50c7c9dc07d5730aed7d2cb650dd2a7759d988a03dc08421. COMPLETE, four cases, no errors. Same Python 3.11.15, torch 2.13.0+cu130, NumPy 2.4.6, WSL RTX A500; two threads, seed42, FP64. W1 B4/T64/H12/I24/C6, 8-bit, threshold 1, noise 0, clamp -1, refractory 3, hard reset. Same input SHA256 2144b034f410b3884029b150f2bb687f11372b84b0e5b9ecab60824125430cc0 as P2b W1, same seed/fixture generator; both decay arms share all initial hashes. Linear delta=1/60, exponential beta=exp(-1/60). No real data or production changes.

## Tiny independent oracles
64/64 cases (32/device) agree with independent legacy scalar recurrence and forward sensitivities within prespecified tolerance. All forward voltage/spike/synaptic/mask arrays exact; maximum absolute drive gradient discrepancy 4.44e-16, recurrent gradient discrepancy 0. All 64 repeated forward traces exact; 40/40 final refractory counter checks exact (including unused preallocated batch slot). 32 BPTT and 32 direct hard-threshold e-prop neuron cases; no e-prop eligibility verification or full support claim for linear/synaptic e-prop training.
Saturating-decay candidate oracle differs from legacy in 12 cases/device (three linear fixtures x two layer types x two spike paths). Max voltage difference .125; spikes, synaptic drive and masks unchanged in these fixtures. Largest absolute drive gradient difference 2.0584380692 and recurrent gradient difference 1.3918962758 (mixed linear/synaptic/soft recurrent case). Example first sample/neuron FF dead-zone fixture, initial .125, delta .25: legacy v=[.125,-.125,.125,-.125], candidate v=[.125,0,0,0]. Legacy drive gradients approximately [.62756678,.56477206,.43930943,.25092527], candidate [.06279472,.12552029,.18828044,.25104058] for prescribed weighted v/z objective. Thus A04 is a forward AND gradient semantics correction, not performance-only. Candidate uses derivative 0 for |m|<=delta and 1 outside; equality convention remains for approval. No candidate production implementation. Existing documented refractory/reset/clamp ordering matches these fixtures, including equality clamp derivative in L0; not yet final hardware-policy approval. Repeated traces checked, not repeated mask equality explicitly; final counters checked on first pass.

## A27 W1: measured amplification mechanism
Linear and exponential arms have the same CPU-generated master weights and inputs; quantization arithmetic produces initial effective weight differences <=1.11e-16 (input) and 5.55e-17 (readout), recurrent exact. Hidden projection max abs difference 2.22e-16; first unequal value sample1,t0,neuron1. This is not a matched bitwise effective weight/projection test; source of initial roundoff could involve quantization and accumulation. No attribution to a specific kernel.

In linear arm, exactly one post-reset sign disagreement (sample0,t11,hidden neuron8; zero-based). Both unmasked, no spikes; synaptic drive zero. CPU post=-8.673617379884035e-17, CUDA post=+1.3530843112619095e-16. At t12 current CPU=-.5511811023622047, CUDA=-.5511811023622046. Legacy D(m)=m-delta sign(m) turns opposite signs into opposite decrements, producing v CPU=-.5345144356955381 and CUDA=-.5678477690288711; abs difference .03333333333333299 ~2delta. This accounts for first meaningful difference and all seven hidden v entries >1e-12: sample0/neuron8/t12..18. At t17 CPU=.9370078740157479 CUDA=.9036745406824149; t18 CPU=1.2825459317585302 CUDA=1.249212598425197, both emit spike and hard reset to 0; t19 both 0. Max voltage difference .033333333333333215. No other post-sign disagreements, no clamp/threshold gate disagreements, all hidden/readout spike and refractory masks exact. Readout voltage max 2.22e-16. This demonstrates A04-related discontinuity amplifies roundoff and explains the observed W1 forward discrepancy; voltage-dependent BPTT surrogate gradients provide a mechanism for associated gradient discrepancy, not an isolated counterfactual gradient proof. Saturating decay is continuous and 1-Lipschitz (for delta>=0), maps both near-zero values to zero. Needs matched before/after P3 validation; not shown to fix all A27 cases.

| CPU/CUDA comparison | Linear | Exponential |
|---|---:|---:|
| Hidden voltage max abs | .033333333333333215 | 4.4408920985e-16 |
| Hidden voltage entries >1e-12 | 7 | 0 |
| Readout voltage max abs | 2.2204460493e-16 | 3.3306690739e-16 |
| Input gradient max abs | .008267864657 | 8.1878948066e-16 |
| Recurrent gradient max abs | .004082513404 | 5.4817261841e-16 |
| Readout gradient max abs | 3.3306690739e-16 | 9.5756735874e-16 |
| Input gradient relative L2 | .02034234380 | 1.6832749135e-15 |
| Recurrent gradient relative L2 | .01489555084 | 2.6020653161e-15 |
| Readout gradient relative L2 | 6.5166239018e-16 | 6.2125234689e-16 |

Linear gradient values reproduce P2b W1; all gradients finite. Loss exact across devices within each arm (linear 1.6524931455023553, exponential 1.4752757603346938); different dynamics/loss across arms, not evidence of better learning. Linear first master update max abs input/recurrent/output differences 5.86e-7/1.15e-9/5.55e-17, exponential <=1.11e-16. Effective updates <=1.11e-16 in both arms. Exponential no sign/clamp/threshold gate disagreements, all voltage comparisons and gradients within diagnostic tolerances; not bitwise equivalence. W2/W3 still necessary; A27 not globally closed.

## Descriptive uninstrumented timing
Second update after one warmup, ms (different optimizer state than recorded first-update traces).
| Arm | CPU forward / gradient / optimizer / total | CUDA forward / gradient / optimizer / total |
|---|---|---|
| Linear | 14.199 / 11.971 / .246 / 26.416 | 78.788 / 89.304 / .490 / 168.582 |
| Exponential | 11.412 / 8.804 / .274 / 20.489 | 80.640 / 41.424 / .467 / 122.531 |
Single samples, different dynamics, no accepted performance comparison or speedup.

## Next action
Run W2 and W3 with existing P2c harness, both devices, unchanged FP64 environment. Check whether their first divergences are likewise sign-induced, examine any clamp/threshold changes and exponential controls. If needed, add controlled exact-cancellation and +/-delta boundary cases; propose dead-zone derivative convention and refractory policy for user approval after review. No production edits or P2d/P3 authorization. Use cp --update=none on user's GNU Ubuntu (cp -n warning observed); retain originals. Commands:
```bash
git pull --ff-only
poetry run python scripts/research/rsnn_dynamics_probe.py --workloads w2 w3 --output /tmp/rsnn_p2c_w23.json
zip -j /tmp/rsnn_p2c_w23.zip /tmp/rsnn_p2c_w23.json
mkdir -p results/rsnn_performance/p2c
cp --update=none /tmp/rsnn_p2c_w23.json /tmp/rsnn_p2c_w23.zip results/rsnn_performance/p2c/
```
Upload report even on diagnostic errors; unique filename for retries. Preserve current W1 report and archive. No raw evidence committed.
