# E07 — early-stopping research handover (proposal, pending consumer review)

Prepared 2026-12-15 from the completed historical-input campaign. This
document is the handover reference; no change to feature/rsnn-early-stopping
or live trainer is authorized.

- E01: pinned ES consumer c4b82cd accepted four controlled scopes, 372
  repetitions/11,160 epochs and 7,068 policy outcomes with zero reported
  mismatches. Duplicate initial archive idempotent; mixed scopes rejected.
- E02: four genuine pilot snapshots reconciled 2,963 epoch occurrences
  to 810 unique epochs and 27 eligible repetitions. Zero reported
  mismatches/conflicts/issues. Historical epoch provenance fields unavailable;
  do not infer missing repository/dataset/split identity. Historical/grouped
  NNI remains separate.
- A06: 19 individual stopping policies; none meets combined screening targets.
  Margin10/10 saves 2.44% measured epoch-core worker time yet 10/39 stops have
  >5 pp class harm (max 75.83 pp). Cell055 seed44 zero overall regret but
  class J loses 35 pp and retained spikes increase 137.475. Keep repetition
  stopping disabled.
- Moderate Pareto-protected synchronous pruning: 16.48% measured worker-time
  savings, preserves all selected mean/worst-seed accuracy–spike frontier
  points (5/5,7/7) and top-ten accuracy, but final frontiers only 5/7,8/9.
  Aggressive comparator saves 41.44% with poorer frontier recovery.
  No measured parallel makespan claim. Candidate only for independent
  full-budget shadow replay after input correction; no policy activation.
- E03: class identity confirmed by operator; defect is in input channels,
  at least one channel discarded. Classes J and I systematically difficult
  on the old representation. Final mean credit <=50% for 30/120 samples;
  every sample attains >=2/3 mean credit in at least one cell. Do not infer
  corrected-input transfer or intrinsic difficulty.

References: [E01](rsnn_consumer_audit.md), [E02](rsnn_snapshot_overlap_audit.md),
[A06](rsnn_weekend_stopping_followup.md), [E03](rsnn_sample_difficulty.md),
[companion schema](validation_sample_schema.md).

## Proposed consumer contract and open acceptance

Keep aggregate schema v1 and its current required fields unchanged. Optional
sample companion v1 stays independent, complete controlled BPTT only,
validation only; join by exact aggregate ZIP hash and canonical epoch ID,
require split-scoped membership and class order. Existing ES aggregate
reader need not load samples; do not make companion absence a reason to
reject aggregate replay. Do not introduce partial companion reconciliation
or a sample-dependent stopping rule without separate validation and agreement.
E04/E05 local audit will document boundary checks and preserved replay.
Request explicit ES-workstream review of this proposal and the evidence
before closing E04/E07. No cross-branch merge or runtime policy.


## E04/E05 local evidence update

The [companion and preserved-path audit](rsnn_companion_reproducibility.md) passed for all four linked pairs and 1,339,200 observations, with all 13 numerical artifacts byte-identical and the supplementary report regenerated. Four companion-as-aggregate and one wrong-pair rejection passed. This supports the proposed independent companion boundary; it is not ES sample-aware support or explicit consumer acceptance. Review still requested.


## E06 cost evidence

[Measured campaign cost](rsnn_campaign_cost.md) verified: primary 232.753 summed epoch-core hours, gradient timer 5.859 h (2.517%, included in optimization), all phase timing available. Sparse measurements appear affordable in this campaign; no causal speedup or policy/default change. Explicit handover review still requested.


## Historical HPO scope correction

[E02/R03 audit](rsnn_hpo_scope_audit.md) verified grouped/direct alias separation and the targeted nested-trial log lookup correction: 87/90 direct log intervals restored, zero metric-source differences, 270 shared exact fields agree, mixed scopes rejected. Historical metadata limitations and eight ineligible grouped repetitions remain; reader eligibility is not proof of policy-semantic compatibility. No ES branch changes; E04/E07 explicit review requested.


## Permanent local handover evidence

See [local evidence registry](rsnn_early_stopping_evidence_registry.md). Operator verified the initial 10-file preservation manifest (nine pilot ZIPs and one consistent SQLite backup of tvm4lyk7; ~20 MiB). Remaining three NNI DBs, benchmark/smoke/plan artifacts and local-versus-remote ES worktree relationship are pending preservation/inspection. Original weekend campaign remains in its verified persistent directory. Historical snapshot files not found by the initial glob are not claimed preserved. No raw payloads in Git; no cleanup or merge in this task.


## Final evidence preservation verification

Operator verified the expanded 132-entry checksum manifest (~38 MiB) at `results/research/early_stopping_handover_20261215/`, all four SQLite backups, seven temporary research directories and historical helper/metadata copies; initial manifest retained, no symbolic links, clean primary worktree. The [evidence registry](rsnn_early_stopping_evidence_registry.md) contains the verified four NNI ID/group mappings and replay access instructions. Local ES checkout is clean, two commits behind remote with zero local-only commits. Preservation complete within identified scope; no raw payload committed, no cleanup or merge performed. E04/E07 consumer review remains pending. Earlier missing historical ZIP bytes not recovered; original result/log directories and backed-up databases available. Independent external backup not verified.
