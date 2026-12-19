# Checked compact spike recording — accepted research disposition

**Decision accepted 2026-12-19:** conclude the current independent memory optimization investigation. Retain C (checked compact staging) as the leading checked compact research implementation and E2 (nested selection) as a scientifically verified independent encoder alternative. Adopt neither in production; no runtime acceptance exception. This document integrates findings only, not experimental Python files, runners, tests or research dispatch. The authoritative detailed records remain the [C closure](https://github.com/event-driven-robotics/tactile_braille_reading/blob/29cb4df2dc379bdcc07d1bf3c8ecadc57c15026e/docs/rsnn_compact_spike_executable_protocol.md) and [E2 closure](https://github.com/event-driven-robotics/tactile_braille_reading/blob/97c26ff3f312a7c47a946839cf5d4942077f1a8e/docs/rsnn_compact_spike_e2_executable_protocol.md).

## Immutable identities and evidence

Production baseline at preparation: cd8f2cdd8f7d04699faa92842ec7f024f7b68abd, tree a9c999bb532bde31a094e06b26199be689ee4445. Preserve the complete branch `research/rsnn-hidden-memory-lifetime-design` and all historical commits; do not merge that branch into main.

| Identity | Commit | Tree |
|---|---|---|
| C execution | 94e877b084d718d20e260ba64fafbb6ea40ff60e | ce5311a2148839971838f997eb3c0dc50a4996ad |
| C accepted closure | 29cb4df2dc379bdcc07d1bf3c8ecadc57c15026e | 5c9123dd714919bf8e29cefc45fd7cc11ccd5764 |
| E2 execution | 36792c98dc979e16a9c9da4bd7ac59d73eeb0838 | 557fba3cafb2d13c6a0ae5e590330aecb06c2bde |
| E2 accepted closure | 97c26ff3f312a7c47a946839cf5d4942077f1a8e | d3ba9bc907f7f1f890e4f97e49018f030e5e735e |

Original source blobs retained: `utils/neuron_models.py` be5c748572667f05556f48416232e8c7a7354b9c; `utils/snn.py` e1440d40243cff8b8679a67ff3ee573203cebd68; `utils/train_snn.py` 77291cea62f5529f720bc767f6ec2428217d67c7; `utils/rsnn_integrity.py` 600aed2f03fa5a0aad5cd772268a26ac7b6d837d. C core e721292cf1bda662a2f3778ca6526e66ad5a569e; E2 core dade3384eafebddc36d1b1da0c22fe35cf80b3c7. All research harness blobs, generated source identities, individual case/profile hashes and raw evidence manifests are recorded at the immutable closure links above; original M2a execution and historical assertions remain unchanged.

External archives remain at the original worktrees, with their original .zip.sha256 sidecars. Do not copy binary evidence into Git.

| Archive | SHA256 |
|---|---|
| C: results/rsnn_compact_spike/feasibility_y3n8uxrd.zip | c9123f53d14b331e8a3fae635a539936187d765b55fc10686bafd89dd2f754c0 |
| E2: results/rsnn_compact_spike_e2/feasibility_xfs6enng.zip | 9d8163367ea4b87c6cc3e5ee2d1e9589c576edc22627e0be9c262ee3e53bc7f1 |

Accepted reviews verified CRC, outer checksum and complete internal manifests (C 91/91; E2 146/146); 210 and 216 case evidence hashes respectively. E2 derived R/C correctness projection is byte-identical by SHA256 to the C correctness.jsonl (48699e51fa356f436ae1439f34e3da14655e47f7d490184a8dd72159167a7eea). Qualified environment fingerprints unchanged (Python 3.11.15, PyTorch 2.13.0+cu130, CUDA 13.0, RTX 3070); environment.txt SHA256 ae7770b8a3d8e5bdd8787b54f443676c05400a61ee79535f6d15c33ba47eb067; runtime.txt SHA256 178864ef92f5432c176f97033c0d2fb178c4116cbc23e39bce01a1b46f291a42. This integration relies on accepted saved evidence and source identities, not new numerical execution or a fresh workstation archive check.

## Scientific contract and scope

R is immutable original M2a direct floating-point recording. C changes only private spike recording representation plus intrinsic successful last-consumer releases needed for late FP materialization. Exact FP32/64 positive zero and positive one bit patterns encode as bytes 0 and 1; all other bit patterns (including negative zero, nonbinary finite values and nonfinite values) encode as invalid sentinel 2. No unchecked coercion or modified producer. Original membrane recording, actual FP carried recurrence tensors, all four finite predicates, full coverage, chronological evaluation, original batched projections, scoring, gradients, master weights, optimizer state and RNG preserved. The additional bounded domain check (262144 elements per chunk, one final host decision) follows original raw-state and synaptic rejection and precedes original refractory/clamp/threshold publication. Materialize original FP history only after successful publication and local last-use releases, inside the original hidden call; post-publication materialization failure may leave new recordings attached without returning a successful forward. No rollback or replay. The explicitly approved research contract changes the identity of the spike recording destination versus its returned FP materialization; public returned bytes, metadata, independent storage and downstream ownership remain exact. Original general FP writer and historical M2a assertions must not be weakened. Qualified research route is ordinary native CUDA manual exponential/no-synapse e-prop with paired private handoffs, FP32/64; excluded routes retain original behavior. A deployable production guard is unresolved.

C completed 210 exact correctness cases and 16 native measurements (4 allocation, 8 lightweight timing, 4 diagnostic). E2 completed 68 primitive cases including 34 isolated CUDA outer-allocation checks and six bounded outer profiles; 216 scientific cases including original 210 inventory and six controlled partial-write faults, 176 applicable C/E2 saved comparisons exact; 24 native measurements (6 allocation, 12 lightweight, 6 diagnostic). E2 changes only encoder selection and forward-local byte scalar constants. Two exact integer bit comparisons and nested uint8 selection write the outer result directly into the original strided private recording slice. Tested source immutability, destination identity/metadata, guard slices and malformed-observation rejection passed. No additional tracked outer-result allocation or profiled copy observed; not proof about untracked driver workspace or every backend. Controlled partial-write failures are not actual asynchronous kernel/OOM injection. Research exactness does not replace full production cumulative regression (main floor 3005).

## Practical native performance

Established workload B128/T3700/I24/H12/C6 FP32/Q8 hard reset, clamp/refractory, two full batches, one epoch, no evaluation, both Bellec and Frenkel. All historical controls reproduced exactly in E2 campaign; allocated and reserved peaks identical across modes.

| Metric | R | C | E2 |
|---|---:|---:|---:|
| Peak allocated bytes | 156176896 | 146659840 | 146659840 |
| Peak reserved bytes | 169869312 | 182452224 | 182452224 |
| Train-exit allocated bytes | 19928576 | 19928576 | 19928576 |
| Allocated saving vs R | — | 6.0938% | 6.0938% |
| Reserved change vs R | — | +7.4074% | +7.4074% |

Both candidates save 9517056 bytes (9.076171875 MiB) allocated and increase reserved by 12582912 bytes (12 MiB). E2 has zero incremental whole-training memory improvement over C. Both pass the existing allocated screen (>=5% saving in one mode, neither above 5% regression); no GPU capacity/OOM improvement claim. Peak relocates from R second-batch refractory publication to C/E2 second-batch input finite check. Materialization live 140976640 bytes; after compact release 135293440 bytes, identical C/E2 sampled boundaries. Input check transient in C second batch 80572416 bytes above live entry 66087424; do not infer exact R local peak or kernel causality. No combined or additive saving estimate.

| Primary median paired runtime change | Bellec | Frenkel |
|---|---:|---:|
| Original C campaign: C/R | +4.5598% | +7.0970% |
| E2 campaign: C/R | +1.9722% | +2.5484% |
| E2 campaign: E2/R | +5.4917% | +1.9249% |
| E2 campaign: E2/C | +3.4482% | -0.7202% |

Positive means slower. Original C slower all four pairs, Frenkel triggers >5% review; E2 slower than C three of four pairs, Bellec E2/R triggers review. New C timing results do not replace earlier evidence. Two pairs per mode and C middle-position limitation make results descriptive, not statistical non-regression. No runtime exception. Raw timings, paired changes and ratio-of-medians in the closures.

Bounded operator profiles (32 consecutive second-batch steps t1024..1055, both modes): R/C/E2 CUDA launch calls 1376/1536/1472; CPU events 6690/7170/7042; isfinite 128/128/128. E2 removes two launches per sampled step versus C (7400 extrapolated per T3700 batch, not measured full-batch count); +64 where, -32 full, -64 masked_fill_, -32 copy_ calls per window versus C. Actual redundant-operation elimination does not establish consistent wall-time acceleration.

## Disposition and next gate

- C retained as leading checked compact research implementation; E2 retained independently, neither adopted. E1 executable preparation deferred.
- [M3c input peak design](https://github.com/event-driven-robotics/tactile_braille_reading/blob/72ae243d1de5206441662f3645afbe5de9e41aa6/docs/rsnn_memory_m3c_input_peak_design.md) remains independent and deferred. Strong local rationale, no established standalone whole-peak case on main; main's original hidden peak remains even if input-check scratch removed.
- Retain [M2c.1](rsnn_memory_m2c_feasibility.md), [M5b.1](rsnn_memory_m5b_partial_evidence.md), [M5c.1](rsnn_memory_m5c_feasibility.md), [scoped S3b](rsnn_streaming_s3ab_feasibility.md) independently, preserve [M5c.2 non-adoption](rsnn_memory_m5c2_disposition.md), all previously rejected/deferred variants and separate HPO/early-stopping work. No combinations, threshold change, dependency change, larger-H campaign or further memory experiments.
- After documentation integration CI, separate merge approval and successful post-merge verification, proceed to read-only P6 compilation and launch-reduction design against the integrated production baseline, as outlined in [post-P5 work packages](rsnn_post_p5_work_packages.md). Distinguish graph capture, compilation, dispatch reduction and specialized kernels; preserve exact scientific contracts and actual native performance acceptance, not operation counts alone. No P6 implementation, experiments or environment modification.

**Stop at documentation integration review.** This is a separate documentation-only integration branch from main, not a merge of research. Require successful CI and explicit merge approval; no production, regression assertion, workflow or executable changes.
