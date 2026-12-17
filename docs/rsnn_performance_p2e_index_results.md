# P2e indexing roundtrip and historical file evidence

2026-12-15. User approved A17 strict input validation, A29 encoding compatibility and dataset splitting/reproducibility recommendations. User confirmed local raw recordings are data/100Hz/data_braille_letters_0.0.pkl and data_braille_letters_0.000125.pkl, as used by encoding scripts. Other files include historical nested sigma-delta th1/2/5/10, mechanoreceptor full/subset, adaptive_thresh and AdEx subset. Filenames alone are not schema/producer provenance.

## Evidence
L0 608fb6de34eff2f132d0db0d27b1baa0d6dfa2c7; measured HEAD 7d45db3bdfdfdc33a9e459518b578163c4bfcaaa; harness SHA256 3d17e3e31a5562c9417484d7653d130009f0e4f0a16a2225161d4f577e2685ff. Archive rsnn_p2e_index.zip SHA256 44522c9fab6614c0218fab94ef6a74be960553418d4340e65f70a4e194330054; members:
- rsnn_p2e_index.json d49a5a31fb94f37ff53da0841e49288638eb9d51930de59c354fe54a8ea58132
- rsnn_p2e_index_provenance.json 180d2589da416a60ada918a993fd32a474dd2ee6ca62320070e42d0649a3734b

Both COMPLETE, zero harness errors, Python3.11.15/torch2.13.0+cu130/NumPy2.4.6/pandas3.0.5. Both repeat the same 36 synthetic marker configurations (not 72 independent fixtures) and 2 address cases. All 36 input-copy and actual projection checks match their actual loader input. Physical oracle projection and mapping match all 12 one-based mechanoreceptor and all 12 nested zero-based sigma-delta cases, fail all 12 zero-based mechanoreceptor cases across selection None/[2,0]/[0]/[2] and copies 1/2/3. Downstream projection does not repair input defect.

Circuit export: [3,2] and [6,12] both contiguous unique reversed zero-origin maps, all 4 layer one-hot roundtrips decode exact local IDs and t=0-based times using known writer row order. For [6,12], hidden local neuron 10 maps to global address 7, same as clock. Fixture did not produce identical clock/spike rows (nonzero clock delta at t10); address alone ambiguous; roundtrip uses alternating row order. Do not infer arbitrary event stream decode or hardware compatibility. Track protocol distinction in P2f, preserve D18 mapping, no hardware change authorized.

## Actual encoded dataset
mechanoreceptor_encoded.pkl, 280212237 bytes, SHA256 cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02. Keys letter/taxel_data/timestamps/fa_spikes/sa_spikes. Declared G–L stratified split seed42: 1200 filtered, 840 train, 240 validation; held-out event contents not inspected. Width12 throughout inspected samples, both streams IDs 0..11, no malformed/empty streams or fractional/nonfinite IDs, zero invalid under zero-based interpretation. Both contain ID0, so one-based interpretation invalid. Counts before time binning or selection:
| Stream | Total rows | ID0 rows | ID0 fraction |
|---|---:|---:|---:|
| FA | 592862 | 8400 | 1.416856% |
| SA | 526856 | 2789 | 0.529367% |
| Total | 1119718 | 11189 | 0.99927% |

Legacy subtracts one: all ID0 rows excluded when selecting 0..11, all other IDs assigned to preceding physical feature, feature slots for taxel11 (FA11, SA23) empty. This is actual file evidence of A28, not a measured post-binning spike loss or learning effect. Historical experiments using this exact file and L0 loader affected; match file identity/metadata and revision before asserting which runs. All-channel trained models may have learned from shifted but consistently mapped data; cannot infer accuracy impact or invalidate all relative HPO comparisons automatically. Preserve all artifacts, flag affected semantics, re-evaluate corrected pipeline separately. No production edit.

## Approved policy additions
D19 (A17): strict validation of known encoding/schema, integer in-range event IDs before casting, unique nonempty valid selected taxels/letters (None means all available taxels), consistent per-trial lengths and shapes, no silent fallback, wrapping, truncation or duplicate features. Time-window treatment separate pending D22. 
D20 (A29): explicit versioned compatibility for current FA/SA and ON/OFF rows and historical nested sigma-delta, canonical zero-based IDs, normalize empty streams to (0,2), no implicit schema conversion; preserve documented FA/SA grouped and sigma interleaved layout pending any explicit migration. Single-stream neuron-model training support not implied by this approval.
D21 (A18): retain fixed-seed stratified split semantics for initial baseline, record distinct dataset content identity, preprocessing configuration/feature-map identity and ordered split/member identity, preserve source/trial identifiers and avoid test tuning. Group-aware split unit needs evidence and separate policy; current overlap not proven real leakage. 
Approvals cover user-agreed findings/policy direction, not production implementation. D18 already approved. Temporal bin/window/partial interval, delayed-output behavior and group-aware policy remain open.

## Next
Measure actual L0 binning vs an index-only diagnostic and half-open-floor candidate on the declared G–L train/validation records only; record aggregate feature counts, losses/collisions, differing coordinates, per-stream IDs, no raw events or held-out inspection. Read raw files only for schema/label/source metadata and content hashes; do not infer source/session membership from file order because producers sort by label and omit original IDs. Use raw file identities for later provenance-aware re-encoding, not rewrite now. Validate raw metadata and historical matching before changing splits. No model training or production edits. 
