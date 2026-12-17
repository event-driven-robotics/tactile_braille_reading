# N1 closure — semantic naming and readability

**Accepted by the user on 2026-12-17.** N1 closes the approved E/F/D/C naming work; it does not change the scientific reference or claim an additional optimization. See the [living inventory](rsnn_n1a_semantic_naming_audit.md), [current code naming reference](rsnn_code_naming_reference.md) and [executed validation protocol](rsnn_n1_validation_protocol.md).

## Immutable source and evidence registry

| Item | Identity |
|---|---|
| Frozen R1 | e49821cb75b5a862a5d229a7efc80fb40e5a36eb |
| Accepted P5 production | bf71ca9397a97c00e30552bf85658324b04344da |
| N1 production candidate | 802c237bcb6ebb146d28eb0417038035d4bf228b |
| Tested checkout / runner | 13452c778aa00cd35f93835ac54238bbb5dddf74 |
| Documentation alignment | 2480490eb4064df26541f07d0cdcf306ff906f9b |
| Local archive | results/rsnn_performance/n1/run_zu9i83kb.zip |
| Archive SHA256 (independently computed) | 3fadcb788a6a5a1abf72e09d2a7c40bd055afa46d888a8ee22a99ff62dd4c823 |
| JUnit SHA256 | f49ef4479423725105f79a7ee431f32bfb68555731993da8078fded7cde91a0d |
| Poetry lock SHA256 | 0c43b860559367062b1bf283cdc3d70541df21291ed042046283220af41da28c |

The uploaded archive was independently reopened; ZIP CRC passed, 85 unique entries, original checksum sidecar not supplied. Raw capture/scientific pairs, inputs, labels, configs, update counts and JUnit records checked independently. The earlier archive audit also reproduced 7,056 stored tensor value hashes and matched 648 hash-only records. Hash-only tensors cannot be reconstructed. Source identities match the GitHub pins; start/end source and stable environment checks passed. Raw evidence stays local, not committed. Environment: Python 3.11.15, PyTorch 2.13.0+cu130, NumPy 2.4.6, WSL2, NVIDIA RTX A500 Laptop GPU, native FP32/64; exact comparisons within each device, not across devices.

## Acceptance evidence

| Gate | Result |
|---|---:|
| CPU exact scientific/capture pairs | 18/18 |
| CUDA exact scientific/capture pairs | 18/18 |
| Native training executions | 72/72 |
| Optimizer updates | 216/216 |
| Full regression | 1935 distinct passed in 52.63 s |
| Failures/errors/skips | 0/0/0 |
| Runner exit | 0 |

All four learning modes passed, including selected quantized/unquantized, input-copy, partial-batch, reset, clamp, noisy threshold, refractory, autapse, frozen-family and supervision configurations. Full capture/scientific records match at tested boundaries; independent mathematical tests remain unchanged. No new timing, memory, convergence or held-out claims. N1 is not an exhaustive proof of all configurations. The accepted [P5 performance caveats](rsnn_performance_p5_closure.md) are retained.

Static local verification from E31 through C20 covered 48 rename commits, 367 substitutions and three documentation-only source commits (51 total), in addition to earlier E-group checks. The user explicitly approved the E27/E28 breaking `grads_batch` keyword migration (nine arguments, no aliases); mathematical operations and positional argument order retained. Persisted keys and other public interfaces retained within approved scope. Historical probes and revision-specific evidence remain unchanged.

## Integration gate

The documentation alignment and this closure are Markdown-only descendants of the tested checkout; verify the complete non-Markdown Git tree before advancing the research branch. The historical N1 runner is deliberately pinned to the original tested checkout; do not rerun it from the documentation-integrated head. No additional training or timing campaign needed for this documentation-only integration. Prepare a PR from research/rsnn-performance to main, retain individual commits and scientific pins, require GitHub CI and explicit user approval before merging. Existing PRs #11 and #13 should subsequently be reconciled against integrated main; no changes to those branches here. P6, streaming e-prop and later optimization remain separately gated. HPO and early stopping remain deferred.
