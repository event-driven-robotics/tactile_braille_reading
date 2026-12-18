"""E03: operator-local sample difficulty and learning persistence analysis.

Read only the already validated derived campaign tables. No original sample
IDs, scores, sensor inputs or test data leave the workstation.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_rsnn_campaign_stopping as es

KEY = ["cell_id", "seed"]
FACTORS = ["learning_rate", "reg_spikes", "reg_neurons"]
LABEL = "label_recorded"
SID = "sample_id"
CORRECT = "expected_correctness"
IDENTITY = KEY + ["stage", "experiment_id", *FACTORS]
PHASES = ("selected", "final")
LABELS = list("GHIJKL")
CANDIDATES = ("cell_030", "cell_034", "cell_035", "cell_055", "cell_069")
FILES = ("summary.json", "curves.csv", "repetitions.csv", "per_class.csv",
         "sample_selected_final.csv", "sample_persistence.csv")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expected_credit(scores, targets):
    scores = np.asarray(scores, dtype=float)
    targets = np.asarray(targets)
    require(scores.ndim == 2 and len(targets) == len(scores) and
            np.isfinite(scores).all() and (scores >= 0).all(), "Invalid scores")
    require(np.issubdtype(targets.dtype, np.integer) and
            ((targets >= 0) & (targets < scores.shape[1])).all(), "Invalid targets")
    winners = scores == scores.max(axis=1, keepdims=True)
    probability = winners / winners.sum(axis=1, keepdims=True)
    return probability[np.arange(len(scores)), targets], probability


def rank_agreement(x, y):
    """Spearman with average ties; constant vectors yield missing, not zero."""
    x, y = pd.Series(x), pd.Series(y)
    if x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    return x.rank().corr(y.rank())


def read_samples(source, reps, histories):
    fields = IDENTITY + ["role", SID, "target_index_recorded", LABEL]
    s = pd.read_csv(source/"sample_selected_final.csv",
                    usecols=fields+["phase","epoch","scores",CORRECT,"margin","nll",
                                    "hidden_spikes","output_spikes","total_spikes"],
                    float_precision="round_trip")
    p = pd.read_csv(source/"sample_persistence.csv",
                    usecols=fields+["epochs","correctness_sum","zero_epochs","unique_correct_epochs"],
                    float_precision="round_trip")
    require(s.role.value_counts().to_dict()=={"primary":86400,"bridge":2880} and
            p.role.value_counts().to_dict()=={"primary":43200,"bridge":1440},"Sample role coverage")
    s, p = s[s.role=="primary"].copy(), p[p.role=="primary"].copy()
    require(not s.duplicated(KEY+["phase",SID]).any() and not p.duplicated(KEY+[SID]).any(),
            "Duplicate sample observations")
    require(set(s.phase)==set(PHASES) and
            s.groupby(KEY+["phase"]).size().eq(120).all() and
            len(s.groupby(KEY+["phase"]))==720 and
            p.groupby(KEY).size().eq(120).all() and len(p.groupby(KEY))==360,"Sample coverage")
    for d in (s,p):
        ids = d[IDENTITY].drop_duplicates()
        require(len(ids)==360 and len(ids.merge(reps[IDENTITY],on=IDENTITY))==360,
                "Repetition identity mismatch")
    membership = s[[SID,"target_index_recorded",LABEL]].drop_duplicates()
    require(len(membership)==membership[SID].nunique()==120 and
            membership[LABEL].value_counts().to_dict()==dict.fromkeys(LABELS,20),
            "Sample membership or label count mismatch")
    require(membership.target_index_recorded.map(dict(enumerate(LABELS))).eq(membership[LABEL]).all(),
            "Target/label disagreement")
    require(len(p[[SID,"target_index_recorded",LABEL]].drop_duplicates().merge(membership))==120,
            "Persistence membership disagreement")
    require(np.isfinite(s[[CORRECT,"margin","nll","hidden_spikes","output_spikes","total_spikes"]]).all().all() and
            s[CORRECT].between(0,1).all() and s[["nll","hidden_spikes","output_spikes","total_spikes"]].ge(0).all().all(),
            "Nonfinite or invalid sample metric")
    scores = np.asarray([json.loads(x) for x in s.scores],dtype=float)
    require(scores.shape==(len(s),6),"Score shape")
    credit, probability = expected_credit(scores,s.target_index_recorded.to_numpy())
    target = s.target_index_recorded.to_numpy()
    true_score = scores[np.arange(len(s)),target]
    rival = scores.copy()
    rival[np.arange(len(s)),target] = -np.inf
    require(np.allclose(credit,s[CORRECT],rtol=0,atol=1e-12) and
            np.allclose(true_score-rival.max(axis=1),s.margin,rtol=0,atol=1e-9) and
            np.allclose(scores.sum(axis=1),s.output_spikes,rtol=0,atol=1e-9) and
            np.allclose(s.hidden_spikes+s.output_spikes,s.total_spikes,rtol=0,atol=1e-9),
            "Sample credit/margin/spike reconstruction mismatch")
    for i,label in enumerate(LABELS):
        s["pred_"+label]=probability[:,i]
    pc = pd.read_csv(source/"per_class.csv",float_precision="round_trip")
    pc=pc[pc.role=="primary"]
    actual=s.groupby(KEY+["phase",LABEL])[CORRECT].agg(["mean","size"]).reset_index()
    expected=pc.rename(columns={"label":LABEL})
    joined=actual.merge(expected,on=KEY+["phase",LABEL],validate="one_to_one")
    require(len(joined)==4320 and np.allclose(joined["mean"],joined.validation_accuracy_expected_per_class,rtol=0,atol=1e-10) and
            joined["size"].eq(joined.validation_class_sample_count).all(),"Class reconstruction mismatch")
    for (cell,seed,phase),d in s.groupby(KEY+["phase"]):
        h=histories[cell,seed]
        ix=es.best_indices(h[es.ACC].to_numpy())[1] if phase=="selected" else 29
        require(d.epoch.eq(ix+1).all() and
                np.isclose(d[CORRECT].mean(),h.iloc[ix][es.ACC],rtol=0,atol=1e-10) and
                np.isclose(d.total_spikes.mean(),h.iloc[ix][es.SPIKES],rtol=0,atol=1e-8),
                "Sample phase mean mismatch")
    require(p.epochs.eq(30).all() and
            np.isfinite(p[["correctness_sum","zero_epochs","unique_correct_epochs"]]).all().all() and
            p.correctness_sum.between(0,30).all() and
            p.zero_epochs.between(0,30).all() and p.unique_correct_epochs.between(0,30).all() and
            (p.zero_epochs+p.unique_correct_epochs<=30).all() and
            (p.correctness_sum>=p.unique_correct_epochs-1e-9).all() and
            (p.correctness_sum<=30-p.zero_epochs+1e-9).all(),"Persistence bounds")
    # Selected/final may be the same epoch. Count each observed epoch once.
    observed=s.drop_duplicates(KEY+[SID,"epoch"]).groupby(KEY+[SID])[CORRECT].agg(
        observed_sum="sum",observed_n="size").reset_index()
    p=p.merge(observed,on=KEY+[SID],validate="one_to_one")
    require(len(p)==43200 and
            (p.correctness_sum>=p.observed_sum-1e-9).all() and
            (p.correctness_sum<=p.observed_sum+30-p.observed_n+1e-9).all(),
            "Persistence incompatible with selected/final credit")
    return s,p


def summarize(s,p):
    """Derive only aggregated tables; source sample IDs are internal."""
    s=s.copy()
    p=p.copy()
    s["zero_credit"]=s[CORRECT].eq(0)
    s["unique_correct"]=s[CORRECT].eq(1)
    s["fractional_credit"]=s[CORRECT].between(0,1,inclusive="neither")
    p["epoch_credit"]=p.correctness_sum/30
    p["zero_fraction"]=p.zero_epochs/30
    p["unique_fraction"]=p.unique_correct_epochs/30
    p["never_credit"]=p.zero_epochs.eq(30)
    p["always_unique"]=p.unique_correct_epochs.eq(30)
    ids=[LABEL,SID]
    by_phase=s.groupby(ids+["phase"]).agg(
        mean_credit=(CORRECT,"mean"),zero_rate=("zero_credit","mean"),
        unique_rate=("unique_correct","mean"),fractional_rate=("fractional_credit","mean"),
        mean_margin=("margin","mean"),mean_nll=("nll","mean"),
        mean_spikes=("total_spikes","mean")).reset_index()
    seed=s.groupby(ids+["phase","seed"])[CORRECT].mean()
    cell=s.groupby(ids+["phase","cell_id"])[CORRECT].mean()
    phase=by_phase.set_index(ids+["phase"])
    phase["worst_seed_mean"]=seed.groupby(level=[0,1,2]).min()
    phase["best_seed_mean"]=seed.groupby(level=[0,1,2]).max()
    phase["worst_cell_mean"]=cell.groupby(level=[0,1,2]).min()
    phase["best_cell_mean"]=cell.groupby(level=[0,1,2]).max()
    phase["cells_le50"]=cell.le(.5).groupby(level=[0,1,2]).sum()
    phase["cells_le25"]=cell.le(.25).groupby(level=[0,1,2]).sum()
    profile=phase.unstack("phase")
    profile.columns=[f"{stat}_{ph}" for stat,ph in profile.columns]
    persistence=p.groupby(ids).agg(mean_epoch_credit=("epoch_credit","mean"),
        zero_epoch_fraction=("zero_fraction","mean"),unique_epoch_fraction=("unique_fraction","mean"),
        never_credit_repetition_fraction=("never_credit","mean"),
        always_unique_repetition_fraction=("always_unique","mean"))
    profile=profile.join(persistence).reset_index().sort_values(
        [LABEL,"mean_credit_final","mean_credit_selected",SID])
    profile["within_class_difficulty_rank"]=profile.groupby(LABEL).cumcount()+1
    profile["final_minus_selected"]=profile.mean_credit_final-profile.mean_credit_selected
    # Rank is descriptive, not a released dataset/sample identifier.
    profile=profile.drop(columns=SID)
    classes=[]
    for label,d in profile.groupby(LABEL):
        classes.append(dict(label=label,n_samples=len(d),
            selected_credit=d.mean_credit_selected.mean(),final_credit=d.mean_credit_final.mean(),
            median_final_sample_credit=d.mean_credit_final.median(),
            min_final_sample_credit=d.mean_credit_final.min(),
            max_final_sample_credit=d.mean_credit_final.max(),
            final_samples_le50=int(d.mean_credit_final.le(.5).sum()),
            final_samples_le25=int(d.mean_credit_final.le(.25).sum()),
            selected_samples_le50=int(d.mean_credit_selected.le(.5).sum()),
            mean_epoch_credit=d.mean_epoch_credit.mean(),
            zero_epoch_fraction=d.zero_epoch_fraction.mean(),
            never_credit_repetition_fraction=d.never_credit_repetition_fraction.mean(),
            final_mean_spikes=d.mean_spikes_final.mean(),
            selected_final_rank_spearman=rank_agreement(d.mean_credit_selected,d.mean_credit_final)))
    confusion=s.groupby(["phase",LABEL])[["pred_"+l for l in LABELS]].mean().reset_index().melt(
        id_vars=["phase",LABEL],var_name="predicted_label",value_name="expected_fraction")
    confusion.predicted_label=confusion.predicted_label.str.removeprefix("pred_")
    correlations=[]
    for ph in PHASES:
        d=seed.xs(ph,level="phase").unstack("seed")
        for label in ["all"]+LABELS:
            z=d if label=="all" else d.xs(label,level=LABEL)
            for x,y in combinations(es.SEEDS,2):
                correlations.append(dict(phase=ph,label=label,seed_a=x,seed_b=y,
                                         n_samples=len(z),spearman=rank_agreement(z[x],z[y])))
    within=[]
    for (cid,ph),g in s.groupby(["cell_id","phase"]):
        z=g.pivot(index=ids,columns="seed",values=CORRECT)
        for x,y in combinations(es.SEEDS,2):
            within.append(dict(cell_id=cid,phase=ph,seed_a=x,seed_b=y,
                               spearman=rank_agreement(z[x],z[y])))
    factors=[]
    sensitivity=[]
    for f in FACTORS:
        level=s.groupby(ids+["phase",f])[CORRECT].mean().reset_index()
        for (ph,label,v),d in level.groupby(["phase",LABEL,f]):
            factors.append(dict(factor=f,level=v,phase=ph,label=label,n_samples=len(d),
                                mean_credit=d[CORRECT].mean(),min_sample_credit=d[CORRECT].min(),
                                samples_le50=int(d[CORRECT].le(.5).sum())))
        spread=level.groupby(ids+["phase"])[CORRECT].agg(["min","max"]).reset_index()
        spread["range_pp"]=100*(spread["max"]-spread["min"])
        for (ph,label),d in spread.groupby(["phase",LABEL]):
            sensitivity.append(dict(factor=f,phase=ph,label=label,
                                    mean_sample_range_pp=d.range_pp.mean(),
                                    median_sample_range_pp=d.range_pp.median(),
                                    max_sample_range_pp=d.range_pp.max()))
    cand=s[s.cell_id.isin(CANDIDATES)].groupby(["phase","cell_id"]+ids)[CORRECT].mean().reset_index()
    reference=cand[cand.cell_id=="cell_030"].drop(columns="cell_id").rename(columns={CORRECT:"reference_credit"})
    cand=cand.merge(reference,on=["phase"]+ids,validate="many_to_one")
    cand["delta_pp"]=100*(cand[CORRECT]-cand.reference_credit)
    candidate=cand.groupby(["phase","cell_id",LABEL]).agg(
        mean_credit=(CORRECT,"mean"),mean_delta_pp=("delta_pp","mean"),
        samples_improved=("delta_pp",lambda x:int((x>1e-9).sum())),
        samples_worsened=("delta_pp",lambda x:int((x< -1e-9).sum())),
        worst_delta_pp=("delta_pp","min"),best_delta_pp=("delta_pp","max")).reset_index()
    return {"sample_difficulty_profiles":profile,"class_summary":pd.DataFrame(classes),
            "expected_confusion":confusion,"seed_rank_agreement":pd.DataFrame(correlations),
            "within_cell_seed_agreement":pd.DataFrame(within),"factor_class_difficulty":pd.DataFrame(factors),
            "factor_sample_sensitivity":pd.DataFrame(sensitivity),"candidate_class_comparison":candidate}


def run(source,output):
    source,output=(Path(x).resolve() for x in (source,output))
    require(source!=output and source not in output.parents and not output.exists(),
            "New output directory outside analysis required")
    reps,histories,summary=es.read_campaign(source)
    require(summary["sample_analysis"] is True and summary["sample_observations"]==1339200,
            "Need complete sample-enabled original campaign")
    s,p=read_samples(source,reps,histories)
    tables=summarize(s,p)
    output.mkdir(parents=True)
    (output/"tables").mkdir()
    for name,d in tables.items():
        require(SID not in d.columns and "scores" not in d.columns,"Source sample fields must stay local")
        d.to_csv(output/"tables"/(name+".csv"),index=False)
    classes=tables["class_summary"]
    profile=tables["sample_difficulty_profiles"]
    correlations=tables["seed_rank_agreement"].query('label=="all"')
    lines=["# E03 — systematic sample difficulty and learning persistence","",
           "Historical input-channel-defective representation; class identity operator-confirmed.",
           "360 primary repetitions, 120 fixed validation samples (20/class), 86,400 selected/final sample observations, "
           "43,200 persistence rows covering 1,296,000 primary sample-epochs. Bridges excluded.","",
           "Expected correctness credits the target 1/k when tied among k winners. Difficulty is observed mean credit across the specified balanced grid, not intrinsic sample difficulty or independent validation. "
           "Thresholds <=50% and <=25% are descriptive choices, not deployment criteria.","",
           "## Class-specific difficulty","",es.markdown_table(classes),"",
           f"Final mean credit <=50%: {int(profile.mean_credit_final.le(.5).sum())}/120 samples; "
           f"<=25%: {int(profile.mean_credit_final.le(.25).sum())}/120.","",
           "## Cross-seed stability","",es.markdown_table(correlations),"",
           "Seed ranking uses per-sample mean credit across 120 cells. Within-cell rank correlations are separately tabulated; undefined constant vectors are missing. Seed/device confounded, one validation split.","",
           "## Systematic difficulty and configuration sensitivity","",
           "The profile table ranks samples within each class by increasing final mean credit, then selected credit. It includes persistence across epochs, seed/cell extrema, and the number of cells with mean credit <=50% or <=25%. "
           "No raw sample identifiers, score vectors, or individual repetition sample predictions are exported. "
           "Factor sensitivity ranges compare balanced marginal levels, not causal effects. Candidate comparison pairs the same samples across configurations against cell030.","",
           "## Evidence tables",""]
    lines += [f"- [{n}](tables/{n}.csv)" for n in tables]
    lines += ["","No corrected-input conclusions, test-set use, training or checkpoint policy changes. "
              "Epoch persistence is summarized, not a reconstruction of first-learning/recovery timing. "
              "Rank-only profiles are derived evidence, not a formal anonymity guarantee. Original sample/archive validation is upstream."]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    provenance=dict(training_revision=summary["training_revision"],
                    recorded_dataset_sha256=summary["recorded_dataset_sha256"],
                    source_sha256={n:es.digest(source/n) for n in FILES},
                    script_sha256=es.digest(Path(__file__)),pandas=pd.__version__,numpy=np.__version__,
                    primary_repetitions=360,primary_sample_epochs=1296000,
                    phase_sample_observations=86400,persistence_rows=43200,
                    difficulty_thresholds=[.5,.25],candidate_reference="cell_030")
    (output/"provenance.json").write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n")
    (output/"SHA256SUMS").write_text("".join(f"{es.digest(p)}  {p.relative_to(output)}\n"
                                           for p in sorted(output.rglob("*")) if p.is_file()))
    print(output/"report.md")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    run(args.analysis,args.output)
