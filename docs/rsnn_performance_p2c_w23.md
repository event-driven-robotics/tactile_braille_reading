# P2c W2/W3 — numerical divergence and independent saturating replay

## Provenance
2026-12-11. L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; measured HEAD 7c9e9ef59a4d89c2193f515b6e7031a2328eb490; harness SHA256 e27b365848cafc71a8f140096a48fd7a7f9e033edaeecf0e22678a05d64cbab2; imported timing harness SHA256 44851dabc2a74f62c2dd79f2042907301f99b0b2139177db0b36939db723bd6c.
Archive rsnn_p2c_w23.zip SHA256 fef2902cffd1e4a8c888e034b64131bba7d622346dcac77bdb1f783b126cdbc7; member rsnn_p2c_w23.json SHA256 244e3886fe815f05332736fdd8385f7b616e82bc5dedc5bb6dc8a1cc581ae8d4 (139296631 bytes). COMPLETE, six cases, no errors. Same WSL/Python 3.11.15/torch 2.13.0+cu130/NumPy 2.4.6/RTX A500 environment. FP64, seed42, two threads, 8-bit, B16/H12/I24/C6, T256 and 1024, noise 0, clamp -1, refractory 3, hard reset. Input hashes W2 2a6d5a26e03b5fe34bbe0d7742ca6eb8a25076dcd70592d01279e3551898089c, W3 75169e0afaff0ecdc2ffa2bb09133da1d7668cf19faffabea586c1b4e4b6a040 match earlier reports. Same fixture across decay arms. Repeated tiny cases: 64/64 legacy oracle matches, 64/64 repeated traces exact, 40/40 final counters exact. Repeated fixtures are not new independent samples.

## A27 all significant divergence onsets
All hidden/readout spike and refractory mask arrays match exactly across CPU/CUDA within all four network arms. No threshold or clamp gate differences. Initial effective weights and projections differ by roundoff. In linear arms maximum hidden/readout voltage difference ~.03333333333. Exponential arms maximum hidden/readout difference 6.661e-16/4.441e-16. W3 exponential has TWO hidden post-reset sign disagreements (sample1,t919,neuron8 and sample15,t115,neuron7); no amplified difference. This is a useful negative control: different signs alone are not a problem for continuous exponential decay.

Define significant interval for one sample/neuron as contiguous timesteps with |v_CPU-v_CUDA|>1e-12. For every interval onset, preceding post-reset potentials differ in sign, with both magnitudes <3e-16; synaptic drive differs at most by rounding. Index order below is sample,timestep,neuron (zero-based). Some recurrent intervals are re-amplifications of earlier discrepancies after temporary return to roundoff, not independent causes.

| Workload/layer | Significant entries | Interval starts (sample,t,neuron) |
|---|---:|---|
| W2 hidden | 14 | (2,144,7); (2,248,7); (12,76,2) |
| W2 readout | 28 | (2,105,0); (2,107,0); (4,90,3); (4,92,3); (5,246,0) |
| W3 hidden | 173 | (3,716,2); (4,787,9); (8,16,8); (8,751,2); (8,869,7); (9,74,9); (11,21,2); (13,368,10); (13,966,7); (15,116,7); (15,679,7) |
| W3 readout | 2 | (12,734,2); (12,736,2) |

All 21 interval starts explained by near-zero sign disagreements; 18 opposite nonzero signs give 2delta amplification and 3 zero-versus-nonzero signs give delta. W2 first hidden onset (12,76,2): preceding -1.38778e-17/+1.38778e-17, same drive -.23622047244094485; v -.2195538057742782/-.2528871391076115. W2 readout (4,90,3): preceding +4.85723e-17/-6.93889e-18, zero drive; v -.016666666666666618/+.01666666666666666. W3 first hidden (8,16,8): preceding -4.85723e-17/+6.93889e-18, drive -.16535433070866143/-.1653543307086614; v -.14868766404199482/-.18202099737532806. W3 readout (12,734,2): preceding +2.08167e-17/-3.46945e-17, zero drive; v -.016666666666666646/+.016666666666666632.

| Workload/decay | Gradient max abs input/recurrent/output | Relative L2 input/recurrent/output |
|---|---|---|
| W2 linear | 4.75217e-4 / 2.44967e-4 / 1.43951e-5 | 3.82251e-5 / 2.90617e-5 / 9.49631e-7 |
| W2 exponential | 6.21725e-15 / 5.77316e-15 / 5.32907e-15 | 1.32350e-15 / 1.44410e-15 / 5.49806e-16 |
| W3 linear | .0220698652 / .0126268660 / 1.38611e-9 | 8.66776e-4 / 1.18910e-3 / 5.59525e-11 |
| W3 exponential | 8.88178e-15 / 3.55271e-15 / 1.77636e-15 | 5.16519e-16 / 4.09916e-16 / 6.77146e-17 |

Relative L2 fractions, not percent. Linear losses exact across devices 5.231084895293078 and 28.16766451234424, reproduce P2b W2/W3 gradients. Exponential losses exact across devices 6.853768904670021 and 31.567559457876147; different dynamics and losses, no learning superiority claim. First master update max abs W2 linear <=5.408e-10, W3 <=1.814e-10, exponential <=1.111e-16. All effective update differences <=1.111e-16. A27 forward mechanism established for W1-W3; gradient discrepancies consistent with voltage-dependent surrogate and disappear to roundoff with exponential control. Not a proof that every future cross-device discrepancy has this cause.

## Supplemental offline forward replay
Independent NumPy replay from recorded hidden input projection and initial effective weights of each device. Both replays executed on the analysis CPU; these are not measurements of corrected CUDA code. Recurrent diagonal zeroed; previous emitted spikes drive recurrence, hard reset, clamp -1, refractory 3, threshold 1. Recompute readout projection from replay hidden spikes and recorded output weights. First replay legacy leak: hidden voltage exactly matches all four recorded input sets, readout max difference <=4.441e-16, all spike/mask arrays exact. Then replace only leak equation with saturating signed decay; no production implementation.

| Workload | Saturating replay max voltage difference CPU-origin vs CUDA-origin data (hidden/readout) | Spike mismatches across replays | Spike entries changed vs L0 (hidden/readout, each device) | Mask entries changed vs L0 |
|---|---|---:|---|---|
| W2 | 6.661e-16 / 9.992e-16 | 0 | 48 / 26 | 88 / 62 |
| W3 | 6.661e-16 / 5.551e-16 | 0 | 167 / 182 | 341 / 479 |

W2 candidate hidden/readout spike totals 925/122 vs legacy 921/122; W3 3155/903 vs legacy 3156/897. Max candidate-vs-legacy hidden/readout voltage difference W2 1.108399/1.468373, W3 1.005118/1.467848, including differing spike/reset sequences. No accuracy or gradient claim from replay. This is a scientific change even when counts barely differ. Raw report suffices to reproduce; algorithm below (NumPy FP64):

```python
def replay(projection, W=None, saturating=True, delta=1/60):
    import numpy as np
    B,T,H = projection.shape
    m = np.zeros((B,H)); z = np.zeros_like(m)
    r = np.zeros((B,H), dtype=int)
    V = np.empty_like(projection); Z = np.empty_like(projection)
    M = np.empty_like(projection, dtype=bool)
    if W is not None:
        W = W.copy()
        np.fill_diagonal(W, 0)
    for t in range(T):
        a = projection[:,t] + (z @ W.T if W is not None else 0)
        leak = np.sign(m)*np.maximum(abs(m)-delta,0) if saturating else m-delta*np.sign(m)
        v = np.maximum(leak+a,-1.)
        mask = r>0
        z = ((v>1)&~mask).astype(float)
        r = np.where(z>0,3,np.maximum(r-1,0))
        m = v*(1-z)
        V[:,t], Z[:,t], M[:,t] = v,z,mask
    return V,Z,M
# For each device record a:
# V,Z,M = replay(np.array(a["capture"]["hidden"]["projection"]),
#                np.array(a["initial_effective"][1]))
# O,S,R = replay(Z @ np.array(a["initial_effective"][2]).T)
```

## Timing (descriptive single uninstrumented second update after warmup)
| Workload | Linear CPU/CUDA total ms | Exponential CPU/CUDA total ms |
|---|---|---|
| W2 | 102.987 / 558.385 | 82.325 / 500.938 |
| W3 | 515.855 / 2427.867 | 437.218 / 2122.686 |

No speed comparison accepted: different dynamics, one sample, no corrected implementation timing.

## P2c review gate
Measurement objectives for initial dynamics and A27 complete. Recommend approve D09 saturating signed leak for delta>=0 with zero derivative for |m|<=delta (including both kinks), 1 outside; distinguish independent mathematical convention from default framework autodiff at equality. D10 preserve current refractory semantics for now: counter R blocks next R steps, continued synaptic/membrane integration, reset only on emitted spikes, state reset between separate forward samples, strict threshold; future hardware-specific alternative explicit. D11 preserve operation order (current+previous off-diagonal recurrent spike, optional synaptic filter, decay+integration, lower clamp, threshold/refractory gate, detached emitted-spike reset); clamp derivative zero below, one at/above for BPTT and compatible local e-prop rule (P2d verification pending). D04 sampled soft reset already approved. No final policy for e-prop nonpositive thresholds, reset eligibility details or validation stochastic sampling. Ask user for approval of D09–D11, P2c closure and P2d authorization. No production changes or approved R1. A04/A27 affected comparisons must rerun after separate P3 correction; exact discrete and prespecified numeric criteria; independent full gradient oracle and realistic training impact still required. P2d prioritized e-prop clamping, relative noisy threshold, autograd and allocation retention. No e-prop scaling until controlled cleanup/no_grad tests.
