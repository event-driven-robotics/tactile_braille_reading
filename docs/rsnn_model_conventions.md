# RSNN model conventions: optional autapses and LIF operation ordering

Decisions D32 and D33 approved by the user on 2026-12-16. D32 validated at e49821c and accepted with caveats; D33 retains existing equations and is formally recorded. P3 closed 2026-12-16; R1 promotion remains separate.

The mathematical notation here is unchanged. For the statically verified N1 implementation identifiers and argument axes see the [code naming reference](rsnn_code_naming_reference.md). R1 and accepted P5 remain frozen; N1 exact numerical validation and regression passed and were accepted on 2026-12-17 ([closure](rsnn_n1_closure.md)).

## D32 — Delayed recurrent self-connections (autapses)

The default remains disabled, preserving all prior model and learning behavior. Both the CLI and NNI training entrypoints accept:

- **--allow-autapses**: permit recurrent diagonal connections.
- **--no-allow-autapses**: explicitly disable them (the default).

A self-connection uses the previous emitted spike, never the current spike, so no algebraic feedback loop is introduced. If H is the number of hidden neurons, the dense recurrent matrix always has H² masters. The active mask M is all ones when enabled; otherwise it is one off-diagonal and zero on the diagonal. The forward weights are A = M ⊙ Q(W), with Q the existing quantizer (identity when disabled). In particular, binary Q remains ±1; zero structural connections are represented by M, not by changing the codebook.

Autapses are biologically documented, both excitatory and inhibitory. They can support bursting, coincidence detection, timing precision and firing regulation, but unconstrained diagonal weights in this RSNN do not establish cell-type-specific biological fidelity. Enabling autapses adds H eligible synapses, or 1/(H−1) relative to H(H−1) for H>1. Dense storage and matrix-multiplication dimensions do not grow. On event-driven hardware, changes in emitted activity can dominate direct cost. No learning, efficiency or memory benefit is assumed.

References: [Bacci et al., J Neurosci (2003)](https://doi.org/10.1523/JNEUROSCI.23-03-00859.2003); [Bacci and Huguenard, Neuron (2006)](https://doi.org/10.1016/j.neuron.2005.12.014); [Yin et al., Nature Communications (2018), excitatory autapses](https://www.nature.com/articles/s41467-018-07317-4); [NEST connection management](https://nest-simulator.readthedocs.io/en/stable/synapses/connection_management.html). Reference [Frenkel e-prop implementation](https://github.com/ChFrenkel/eprop-PyTorch/blob/main/models.py) explicitly excludes recurrent diagonal connectivity; enabling it here is an extension, not a claim that the original factorized method already includes it.

### BPTT and local e-prop semantics

BPTT differentiates through the active recurrent projection and the existing surrogate spike operation. The reset spike is detached, as before. Disabled autapses retain zero diagonal gradients. Enabled autapses allow diagonal gradients and updates when recurrent weights are trainable.

E-prop retains its existing supported exponential, no-synapse model; the linear and synaptically filtered BPTT modes do not become supported e-prop combinations. Write v[t] for the clamped pre-reset membrane, z[t] for the emitted spike, u[t] for the post-reset state, beta for membrane retention, psi[t] for the existing algorithm-specific surrogate evaluated using the realized threshold and refractory mask, and g[t] for the same-forward clamp derivative (one in the absence of a clamp). Soft reset: u[t] = v[t] − stopgrad(z[t]) theta[t]. Hard reset: u[t] = v[t](1 − stopgrad(z[t])).

For a local eligibility of a hidden neuron j, hold other neurons' emitted spikes fixed (their recurrent paths are not differentiated through the local trace). The direct presynaptic term q_i[t] is x_i[t] for input weights and z_i[t−1] for recurrent weights. With autapses enabled, the transition coefficient is

    J_j[t] = beta r_j[t−1] + Q(W_jj) psi_j[t−1]

where r=1 for soft reset, and r=1−z for hard reset. Then

    epsilon_ji[t] = g_j[t] (J_j[t] epsilon_ji[t−1] + q_i[t])
    e_ji[t] = psi_j[t] epsilon_ji[t]

Initial epsilon, previous spike and previous surrogate are zero. The same-forward realized refractory mask zeroes psi where emission is suppressed. The clamp gates the entire recurrence, including the direct term. The effective quantized diagonal is used in the Jacobian; the master update uses the existing STE convention. Bellec retains its existing filtered eligibility and Frenkel its unfiltered local eligibility; output eligibility, task learning signals, supervision window and gradient scaling are unchanged. Frozen recurrent weights still contribute to the forward and local input-weight eligibility even though they have no master gradient.

This is a receiver-specific extended local e-prop variant, not full BPTT or a new claim of exact global gradients. The original shared-presynaptic factorization is generally invalid with self-feedback, and is retained only when autapses are disabled and its prior reset/clamp conditions hold. Enabled mode uses receiver-specific traces even for soft reset without a clamp. Memory/compute overhead can therefore be much larger for e-prop than the extra H synapses suggest. Explicit provenance labels are bellec_extended_autaptic_local_jacobian and frenkel_extended_autaptic_local_jacobian.

### Persistence and deployment

The selected-model checkpoint v2 records allow_autapses explicitly; the original certified v1 format remains readable only as topology disabled. Restore/warm start rejects a topology mismatch, even with identical master dimensions. Old v1 metadata and bytes are not silently rewritten. The separate trusted historical pickle migration retains its prior narrow scope.

Connectivity schema v2 includes allow_autapses, with corresponding structural masks and active matrices. Old connectivity v1 has an unambiguous disabled topology. The trace metadata, metrics and telemetry also carry the setting; consumers reject inconsistent topology. Active recurrent telemetry includes H² or H(H−1) eligible entries respectively (legacy unmasked metrics retained). No circuit address protocol change and no hardware equivalence claim.

## D33 — Retain leak → integrate → threshold → reset

LIF describes a leaky integrator with threshold/reset, not a rule that passive decay and current integration happen in separate biological phases. The passive RC equation, voltage relative to rest, is tau_m dV/dt = −V + R_m I(t). In continuous time these terms operate simultaneously. The discrete order depends on event timing and the meaning of the input.

For the existing discrete contribution J[t] (normalized voltage increment), with beta = exp(−dt/tau_m), the implementation is

    exponential: pre-clamp drive[t] = beta u[t−1] + J[t]
    linear:      pre-clamp drive[t] = D_delta(u[t−1]) + J[t]
    D_delta(u) = sign(u) max(|u|−delta, 0)

The linear decrement is the already approved signed saturating D09 leak. The derivative is zero at and inside its dead zone by that decision. This is not the physical exponential RC equation. Both feedforward and recurrent spiking layers first form the incoming contribution: current input plus previous emitted recurrent spikes where applicable. If synaptic filtering is enabled, J[t] = alpha J[t−1] + current-step weighted input. Then leak the previous post-reset membrane and add J[t]; clamp to the optional lower bound; compare strictly greater than the realized threshold; suppress emission during refractoriness; apply hard reset or subtract that same threshold on emitted spikes for soft reset. Histories record v[t] (clamped pre-reset membrane), while the next step receives u[t] (post-reset state). During refractory suppression, integration and leakage continue. The e-prop readout is a separate nonspiking exponential integrator, with its configured bias and probability conversion.

For delta-like arrivals at the end of the discrete interval, beta V + J is the exact passive exponential decay followed by the new voltage jump. If one instead integrates first and then leaks before thresholding, beta(V+J) attenuates the new contribution by beta and can miss a spike that should have occurred at the start of the interval. The pre-clamp difference is (1−beta)J. At dt=1 ms and tau_m=10 ms, the new contribution is reduced by 9.516%; V=0.7, J=0.4, threshold=1 yields approximately 1.0334 versus 0.9953 (different firing decisions). For constant physical current throughout the interval, exact subthreshold integration is beta V + (1−beta)R_m I; that is a different input interpretation, not a reason to silently rescale our trained spike contributions.

For signed linear leakage the alternative D_delta(V+J) introduces a dead zone for newly arriving signals. Example V=0, J=0.2, delta=0.3: current convention gives 0.2, alternative gives zero. Away from further clamp/threshold operations, the current immediate derivative with respect to J is 1; the alternative derivative is zero inside/at the dead zone and one outside. This matters for sparse tactile events, low-bit weights and training. It is not a harmless rearrangement.

The existing convention matches the subthreshold recurrence used by many discrete SNN models, though indexing, reset, refractory and hardware arithmetic differ. See [Gerstner et al., Neuronal Dynamics, §1.3](https://neuronaldynamics.epfl.ch/online/Ch1.S3.html), [snnTorch Leaky](https://snntorch.readthedocs.io/en/latest/snn.neurons_leaky.html), [Bellec et al., Nature Communications (2020)](https://www.nature.com/articles/s41467-020-17236-y), [Frenkel e-prop](https://github.com/ChFrenkel/eprop-PyTorch/blob/main/models.py), [NEST delta-current LIF](https://nest-simulator.readthedocs.io/en/stable/models/iaf_psc_delta.html), and the [original tactile Braille benchmark (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9695069/) (Loihi current and voltage recurrences decay old state and then add the new contribution). This is structural agreement, not hardware-bitwise equivalence or a universal discretization for arbitrary currents.

D33 therefore retains the current ordering, no extra leak-order argument, no changed reset/clamp, spike timing, quantization or synaptic dynamics.

## Validation and follow-up

D32 requires independent one-neuron feedback and BPTT gradient tests, scalar forward and explicit finite-sum local e-prop oracles, both reset modes, clamp/no clamp, realized noisy and refractory histories, quantized/unquantized weights, late supervision, frozen feedback, topology mismatch rejection, v1 compatibility, copy/restore and active artifact checks. Full existing suite must pass. Matched synthetic training compares default-off with fe6265f training and telemetry modules (shared forward path); enabled short runs exercise every learning mode. Both entrypoints run enabled on synthetic data with CPU/CUDA and validate checkpoint/trace/connectivity artifacts. No real test-set access, no claimed convergence or speed benefit.

Run after pulling the research branch:

    bash scripts/research/run_rsnn_p3_autapse_validation.sh

All evidence is written to unique local results/rsnn_performance/p3/autapses/run_* directories; ZIP and SHA256 beside each, failures preserved. The real learning/efficiency ablation (same initial masters, splits, seeds, training parameters; validation accuracy, convergence, firing, recurrent operations, memory/runtime, quantization and regularization interactions) is a later separately reviewed study. D32 validation and explicit user acceptance completed. P4 reference approval remains required. HPO, early stopping and external hardware changes are out of scope.

## Acceptance evidence — 2026-12-16

User explicitly accepted D32 with documented caveats and confirmed D33 unchanged ordering. Clean measured revision e49821cb75b5a862a5d229a7efc80fb40e5a36eb; archive results/rsnn_performance/p3/autapses/run_20261216_110522_sVo94s.zip, SHA256 f5ac83638ba8c809ece4c5555dcc3c66e3e0112b5bac73b73996258041dc3afa (previously verified). Dedicated 275/275 in 13.77 s: 2 parser, 48 BPTT, 192 independent local e-prop oracle, 8 diagonal/frozen feedback, 24 copy/checkpoint/connectivity, 1 legacy checkpoint. Full suite 1636/1636 in 69.73 s. CPU/CUDA COMPLETE, exit 0. Eight matched default-off comparisons exact in all recorded scientific fields; 16 enabled production configurations passed. Enabled vs disabled: matched initial weights/RNG, different forward histories and selected masters in all eight comparisons, different gradients/optimizer records in all 16 updates, identical reported loss, accuracy and training RNG in these small fixtures. All 24 connectivity exports and 32 per-repetition metrics archives independently inspected in prior review; topology/masks and eligibility labels consistent. All four CUDA e-prop best-model configurations selected rep2. No measured real-data accuracy or speed benefit. Enabled e-prop is local, not global BPTT; receiver-specific cost may be large. Matched predecessor uses shared current forward path, not two independent checkouts. Production BPTT probes use unfiltered inputs; filtered exponential dynamics covered by dedicated forward/checkpoint tests. No actual hardware certification. D33 documentary decision, no equation change. See [P3 closure](rsnn_performance_p3_closure.md).


## N1 code crosswalk (documentation only)

In both spiking-layer `compute_activity` methods, the carried state u is `post_reset_membrane`, its next value is `next_post_reset_membrane`, the raw pre-clamp drive is `unclamped_membrane_drive`, and `membrane_drive` spans the optional clamp. The threshold-relative value is `threshold_relative_membrane`; `spikes` is the candidate and then refractory-masked emission, while `detached_reset_spikes` feeds the stopped reset. `pre_reset_membrane_history` records v and `spike_history` records z. In the recurrent method the structural mask is `recurrent_connectivity_mask` and the combined input projection is `total_input_projection`. The code names corresponding to epsilon, q and the local Jacobian recurrence are `state_derivative_traces`, `presynaptic_activity`, `jacobian` and `local_jacobian_factor`; `psi` and `psi_prev` remain conventional names. The existing public attributes, topology fields, recurrence and scientific definitions above are unchanged.
