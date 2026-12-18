"""Recompute the weekend scientific assessment from a validated campaign analysis.

Read only the derived analysis directory. No GPU, training, raw tactile data,
or held-out test data. Save a new self-contained Markdown/figure/table bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_rsnn_campaign as c
from scripts import analyze_controlled_rsnn as a

ACC = "acc_validation"
TOTAL = "validation_emitted_spikes_total_mean"
HIDDEN = "validation_hidden_spikes_total_mean"
OUTPUT = "validation_output_spikes_total_mean"
FACTORS = dict(zip(c.FACTORS, ("Learning rate", "L1", "L2")))
LEVELS = dict(zip(c.FACTORS, (c.LR, c.L1, c.L2)))
MATRICES = ("input", "recurrent", "output")
KEY = ["cell_id", "seed", "role"]
PHASE_METRICS = [p+"_"+m for p in c.PHASES for m in (ACC,TOTAL,HIDDEN,OUTPUT)]
REFERENCE = (.07944159,.0015,.01)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(source, name):
    return pd.read_csv(source/(name+".csv"), float_precision="round_trip")


def unique(frame, keys, count, label):
    check(len(frame)==count and not frame.duplicated(keys).any(),
          f"{label}: expected {count} unique rows by {keys}")


def markdown(frame, decimals=2):
    def fmt(x):
        if pd.isna(x):
            return "—"
        if isinstance(x,(float,np.floating)):
            return f"{x:.{decimals}f}"
        return str(x).replace("|",r"\|").replace("\n"," ")
    return "\n".join(["| "+" | ".join(map(str,frame.columns))+" |",
        "| "+" | ".join("---" for _ in frame.columns)+" |",
        *("| "+" | ".join(fmt(x) for x in row)+" |" for row in frame.itertuples(index=False,name=None))])


def accuracy_table(frame):
    out=frame.copy()
    for col in out.columns:
        if col.endswith("_acc_validation"):
            out[col]=100*out[col]
            out=out.rename(columns={col:col.replace("_acc_validation"," accuracy %")})
    return out


def load(source, aggregate_only=False):
    meta=json.loads((source/"summary.json").read_text())
    check(meta["complete_primary_grid"] and meta["training_revision"]==c.PIN
          and meta["recorded_dataset_sha256"]==c.DATA_SHA,"Unexpected campaign provenance")
    r=read(source,"repetitions")
    unique(r,KEY,372,"Repetitions")
    check(r.repetition_id.is_unique,"Duplicate repetition identity")
    for row in r.to_dict("records"):
        cell=c.cell(row)
        check(row["cell_id"]==c.cell_id(cell) and row["role"]==c.role(row["stage"],row["seed"])
              and row["experiment_id"]==c.STAGES[row["stage"]][0]
              and str(row["gpu"])==c.STAGES[row["stage"]][1]
              and row["seed"] in c.STAGES[row["stage"]][2] and cell in c.STAGES[row["stage"]][3],
              "Repetition factor/role mismatch")
    primary=r[r.role=="primary"].copy()
    bridge=r[r.role=="bridge"].copy()
    index={(c.cell(x),x["seed"]):x for x in primary.to_dict("records")}
    check(set(index)==c.PRIMARY_KEYS and {(c.cell(x),x["seed"]) for x in bridge.to_dict("records")}==c.BRIDGE_KEYS,
          "Primary/bridge coverage mismatch")
    check(np.isfinite(r[PHASE_METRICS]).all().all(),"Missing phase metrics")
    for p in c.PHASES:
        check(r[p+"_"+ACC].between(0,1).all() and (r[[p+"_"+k for k in (TOTAL,HIDDEN,OUTPUT)]]>=0).all().all(),
              "Invalid accuracy/spike metrics")
        check(np.allclose(r[p+"_"+TOTAL],r[p+"_"+HIDDEN]+r[p+"_"+OUTPUT],rtol=1e-12,atol=1e-12),
              "Phase spike sum mismatch")
    summaries=c.summarize(index)
    cells=pd.DataFrame(summaries)
    published=read(source,"conditions").set_index("cell_id")
    unique(published.reset_index(),["cell_id"],120,"Conditions")
    for m in PHASE_METRICS:
        field=m+"_mean"
        check(np.allclose(cells.set_index("cell_id")[field].sort_index(),
                          published[field].sort_index(),rtol=1e-12,atol=1e-12),
              f"Published mean mismatch: {m}")
    pareto={p:a.pareto_summary(summaries,p,True) for p in c.PHASES}
    for p in c.PHASES:
        check(pareto[p]["frontier"]==meta["spike_efficiency"][p]["frontier"],
              f"Published frontier mismatch: {p}")
    curves=read(source,"curves")
    unique(curves,KEY+["epoch"],11160,"Curves")
    check(set(map(tuple,curves[KEY].drop_duplicates().to_numpy()))==set(map(tuple,r[KEY].to_numpy()))
          and curves.epoch.between(1,30).all() and (curves.groupby(KEY).size()==30).all(),
          "Curve coverage mismatch")
    ends=curves.merge(r[KEY+["selected_epoch"]+PHASE_METRICS],on=KEY,validate="many_to_one")
    for p in c.PHASES:
        chosen=ends[ends.epoch==ends.selected_epoch] if p=="selected" else ends[ends.epoch==30]
        for m in (ACC,TOTAL,HIDDEN,OUTPUT):
            check(np.allclose(chosen[m],chosen[p+"_"+m],rtol=1e-12,atol=1e-12),
                  f"Curve phase mismatch: {p}/{m}")
    best=curves.sort_values([ACC,"epoch"]).groupby(KEY,as_index=False).tail(1)
    best=best.merge(r[KEY+["selected_epoch"]],on=KEY,validate="one_to_one")
    check((best.epoch==best.selected_epoch).all(),
          "Selected epoch is not last accuracy maximum")
    grad=read(source,"gradient_samples")
    unique(grad,KEY+["epoch"],2604,"Gradient samples")
    weight=read(source,"weight_telemetry")
    unique(weight,KEY+["epoch"],11160,"Weight telemetry")
    for frame, expected in ((grad,7),(weight,30)):
        check(set(map(tuple,frame[KEY].drop_duplicates().to_numpy()))==set(map(tuple,r[KEY].to_numpy()))
              and (frame.groupby(KEY).size()==expected).all(),"Telemetry identity coverage mismatch")
    check(set(grad.epoch)=={1,5,10,15,20,25,30},"Gradient cadence mismatch")
    classes=read(source,"per_class")
    unique(classes,KEY+["phase","label"],372*2*6,"Class metrics")
    check(set(classes.label)==set(c.FIXED["letters"]) and (classes.validation_class_sample_count==20).all(),
          "Recorded class coverage mismatch")
    samples=persistence=conf=None
    if not aggregate_only:
        check(meta["sample_analysis"] and meta["sample_observations"]==1339200,
              "Full sample analysis required; use --aggregate-only only for explicit omission")
        samples=read(source,"sample_selected_final")
        unique(samples,KEY+["phase","sample_id"],372*2*120,"Phase samples")
        grouped=samples.groupby(KEY+["phase"])
        check((grouped.size()==120).all() and len(grouped)==744,"Phase sample coverage mismatch")
        check(samples.expected_correctness.between(0,1).all()
              and np.allclose(samples.total_spikes,samples.hidden_spikes+samples.output_spikes,atol=1e-12,rtol=1e-12),
              "Invalid sample correctness/spikes")
        for p in c.PHASES:
            means=(samples[samples.phase==p].groupby(KEY)[["expected_correctness","total_spikes",
                     "hidden_spikes","output_spikes"]].mean().reset_index().merge(r,on=KEY,validate="one_to_one"))
            check(len(means)==372,"Phase sample repetition mismatch")
            for sc,m in zip(("expected_correctness","total_spikes","hidden_spikes","output_spikes"),(ACC,TOTAL,HIDDEN,OUTPUT)):
                check(np.allclose(means[sc],means[p+"_"+m],rtol=1e-12,atol=1e-12),
                      f"Sample phase metric mismatch: {p}/{m}")
        persistence=read(source,"sample_persistence")
        unique(persistence,KEY+["sample_id"],372*120,"Sample persistence")
        check((persistence.epochs==30).all(),"Persistence budget mismatch")
        conf=read(source,"expected_confusion")
        unique(conf,KEY+["phase","true_label_recorded","predicted_label_recorded"],372*2*36,"Expected confusion")
        check(np.allclose(conf.groupby(KEY+["phase","true_label_recorded"]).expected_count.sum(),20),
              "Confusion row mass mismatch")
    return meta,r,primary,bridge,index,summaries,cells,pareto,curves,grad,weight,classes,samples,persistence,conf


def marginal(primary):
    rows=[]
    for factor,levels in LEVELS.items():
        for level in levels:
            group=primary[primary[factor]==level]
            row={"factor":factor,"level":level,"n":len(group)}
            for m in PHASE_METRICS:
                row[m]=group[m].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def matched(primary):
    """Paired differences over remaining factors and seeds, not independent samples."""
    rows=[]
    for factor,levels in LEVELS.items():
        keys=[k for k in c.FACTORS if k!=factor]+["seed"]
        for low,high in ((x,y) for i,x in enumerate(levels) for y in levels[i+1:]):
            lhs=primary[primary[factor]==low]
            rhs=primary[primary[factor]==high]
            pairs=lhs.merge(rhs,on=keys,suffixes=("_low","_high"),validate="one_to_one")
            check(len(pairs)==len(lhs)==len(rhs),"Unmatched factorial contrast")
            for p in c.PHASES:
                da=100*(pairs[p+"_"+ACC+"_high"]-pairs[p+"_"+ACC+"_low"])
                ds=pairs[p+"_"+TOTAL+"_high"]-pairs[p+"_"+TOTAL+"_low"]
                base=pairs[p+"_"+TOTAL+"_low"].mean()
                rows.append(dict(factor=factor,lower=low,higher=high,phase=p,n=len(pairs),
                    accuracy_delta_pp=da.mean(),accuracy_delta_sd_pp=da.std(ddof=1),
                    spike_delta=ds.mean(),spike_delta_sd=ds.std(ddof=1),
                    spike_change_percent=100*ds.mean()/base if base>0 else None,
                    accuracy_improved=int((da>0).sum()),accuracy_equal=int((da==0).sum()),
                    spikes_reduced=int((ds<0).sum()),spikes_equal=int((ds==0).sum())))
    return pd.DataFrame(rows)


def bridge_comparison(primary,bridge,curves,grad):
    p=primary.merge(bridge,on=["cell_id","seed"],suffixes=("_1","_0"),validate="one_to_one")
    metric_rows=[]
    for m in c.METRICS:
        for _,r in p.iterrows():
            x,y=r[m+"_0"],r[m+"_1"]
            if pd.notna(x) and pd.notna(y):
                metric_rows.append(dict(cell_id=r.cell_id,metric=m,gpu0=x,gpu1=y,delta=y-x))
    out=pd.DataFrame(metric_rows)
    rows=[]
    for table,frame,fields in (
        ("learning",curves,[k for k in (*a.SCALARS,*a.SPIKE_FIELDS) if k in curves]),
        ("gradient",grad,[k for k in a.GRADIENT_FIELDS if k in grad and k not in
                          ("gradient_sampled","gradient_measurement_seconds","gradient_batch_index","gradient_batch_size")])):
        pairs=frame[frame.role=="bridge"].merge(frame[frame.role=="primary"],on=["cell_id","seed","epoch"],
                                                 suffixes=("_0","_1"),validate="one_to_one")
        check(len(pairs)==12*(30 if table=="learning" else 7),"Bridge epoch coverage mismatch")
        for field in fields:
            x,y=pairs[field+"_0"],pairs[field+"_1"]
            valid=x.notna()&y.notna()
            d=(y[valid]-x[valid]).abs()
            rows.append(dict(table=table,metric=field,paired_epochs=len(pairs),numeric_pairs=int(valid.sum()),
                missingness_mismatch=int((x.isna()!=y.isna()).sum()),exact_equal=int((d==0).sum()),
                max_abs_difference=d.max() if len(d) else None))
    return out,pd.DataFrame(rows)


def gradient_stats(grad, candidate):
    g=grad[grad.role=="primary"]
    rows=[]
    groups=[("candidate",g[g.cell_id==candidate])]
    groups += [(f"L1={l1:g}, L2={l2:g}",g[(g.reg_spikes==l1)&(g.reg_neurons==l2)])
               for l1 in c.L1 for l2 in c.L2]
    for group,frame in groups:
        for matrix in MATRICES:
            cls=frame[f"gradient_{matrix}_classification_l2_norm"]
            for term in ("l1","l2"):
                reg=frame[f"gradient_{matrix}_{term}_l2_norm"]
                ratios=(reg/cls.where(cls>0)).dropna()
                align=frame[f"gradient_{matrix}_classification_{term}_cosine"].dropna()
                rows.append(dict(group=group,matrix=matrix,term=term,sampled_batches=len(frame),
                    ratio_n=len(ratios),ratio_median=ratios.median(),ratio_p90=ratios.quantile(.9),
                    cosine_n=len(align),cosine_median=align.median(),
                    negative_cosines=int((align<0).sum()),ratio_above_one=int((ratios>1).sum())))
    return pd.DataFrame(rows)


def sample_stats(samples,persistence,candidate):
    if samples is None:
        return None,None
    s=samples[(samples.role=="primary")&(samples.cell_id==candidate)]
    rows=[]
    for phase in c.PHASES:
        f=s[s.phase==phase]
        check(len(f)==360,"Candidate sample coverage mismatch")
        partitions=[("all",f)]+[(label,f[f.label_recorded==label]) for label in c.FIXED["letters"]]
        partitions += [("unique correct",f[f.expected_correctness==1]),
                       ("zero correctness",f[f.expected_correctness==0]),
                       ("fractional correctness",f[(f.expected_correctness>0)&(f.expected_correctness<1)])]
        for label,part in partitions:
            if len(part):
                rows.append(dict(phase=phase,group=label,n=len(part),accuracy_percent=100*part.expected_correctness.mean(),
                    hidden_mean=part.hidden_spikes.mean(),output_mean=part.output_spikes.mean(),
                    total_mean=part.total_spikes.mean(),total_p50=part.total_spikes.quantile(.5),
                    total_p90=part.total_spikes.quantile(.9),total_p95=part.total_spikes.quantile(.95),
                    mean_margin=part.margin.mean(),mean_nll=part.nll.mean()))
    pp=persistence[(persistence.role=="primary")&(persistence.cell_id==candidate)].copy()
    pp["mean_expected_correctness"]=pp.correctness_sum/pp.epochs
    difficult=pp.groupby(["sample_id","label_recorded"],as_index=False).agg(
        mean_correctness=("mean_expected_correctness","mean"),
        seeds_never_unique=("unique_correct_epochs",lambda x:int((x==0).sum())),
        seeds_always_zero=("zero_epochs",lambda x:int((x==30).sum())))
    return pd.DataFrame(rows),difficult.sort_values(["mean_correctness","sample_id"])


def extra_plots(out,marg,curves,grad,weight,conf,candidate,reference,final_best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def save(fig,name):
        fig.savefig(out/"figures"/(name+".png"),dpi=180,bbox_inches="tight")
        fig.savefig(out/"figures"/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for i,(factor,label) in enumerate(FACTORS.items()):
        g=marg[marg.factor==factor]
        x=np.arange(len(g))
        for p in c.PHASES:
            axes[0,i].plot(x,100*g[p+"_"+ACC],marker="o",label=p)
            axes[1,i].plot(x,g[p+"_"+TOTAL],marker="o",label=p)
        for ax in axes[:,i]:
            ax.set_xticks(x,[f"{v:g}" for v in g.level],rotation=30)
            ax.set_xlabel(label)
        axes[0,i].set_ylabel("Expected accuracy (%)")
        axes[1,i].set_ylabel("Emitted spikes/sample")
        axes[1,i].set_yscale("symlog")
    axes[0,0].legend()
    fig.suptitle("Balanced factorial marginal means (primary seeds)")
    save(fig,"marginal_effects")
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    for cid in dict.fromkeys((candidate,reference,final_best)):
        f=curves[(curves.role=="primary")&(curves.cell_id==cid)].groupby("epoch")
        for ax,m,scale in zip(axes.flat,(ACC,TOTAL,HIDDEN,OUTPUT),(100,1,1,1)):
            avg=f[m].mean()*scale
            sd=f[m].std()*scale
            ax.plot(avg.index,avg,label=cid)
            ax.fill_between(avg.index.to_numpy(),np.maximum(0,(avg-sd).to_numpy(dtype=float)),
                            (avg+sd).to_numpy(dtype=float),alpha=.12)
            ax.set(xlabel="Epoch",ylabel="Accuracy (%)" if m==ACC else m.replace("validation_","").replace("_mean","").replace("_"," "))
    axes[0,0].legend()
    fig.suptitle("Learning trajectories: seed mean ± sample SD")
    save(fig,"candidate_learning")
    g=grad[(grad.role=="primary")&(grad.cell_id==candidate)]
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for i,matrix in enumerate(("input","recurrent")):
        for seed,frame in g.groupby("seed"):
            for term,style in (("l1","--"),("l2","-")):
                ratio=frame[f"gradient_{matrix}_{term}_to_classification"]
                axes[0,i].plot(frame.epoch,ratio.where(ratio>0),style,marker="o",label=f"{seed} {term}")
                axes[1,i].plot(frame.epoch,frame[f"gradient_{matrix}_classification_{term}_cosine"],
                               style,marker="o",label=f"{seed} {term}")
        axes[0,i].set(title=matrix,ylabel="Regularizer / classification norm")
        if any(np.isfinite(line.get_ydata()).any() for line in axes[0,i].lines):
            axes[0,i].set_yscale("log")
        else:
            axes[0,i].text(.5,.5,"No positive ratios",ha="center",transform=axes[0,i].transAxes)
        axes[1,i].axhline(0,color="gray",lw=.8)
        axes[1,i].set(ylim=(-1.05,1.05),xlabel="Sampled epoch",ylabel="Cosine with classification")
    axes[0,0].legend(fontsize=7,ncol=2)
    fig.suptitle(f"{candidate}: first shuffled batch per sampled epoch")
    save(fig,"candidate_gradients")
    w=weight[(weight.role=="primary")&(weight.cell_id==candidate)]
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for matrix in MATRICES:
        field=f"weight_{matrix}_effective_changed_fraction"
        if field in w and w[field].notna().any():
            avg=w.groupby("epoch")[field].mean()
            ax.plot(avg.index,100*avg,label=matrix)
    if ax.lines:
        ax.legend()
    ax.set(xlabel="Epoch",ylabel="Effective weights changed (%)",title=f"{candidate}: quantized weight movement")
    save(fig,"candidate_weight_movement")
    if conf is not None:
        fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
        labels=c.FIXED["letters"]
        for ax,phase in zip(axes,c.PHASES):
            f=conf[(conf.role=="primary")&(conf.cell_id==candidate)&(conf.phase==phase)]
            mat=f.pivot_table(index="true_label_recorded",columns="predicted_label_recorded",
                              values="expected_count",aggfunc="sum").reindex(index=labels,columns=labels).to_numpy()/60*100
            im=ax.imshow(mat,vmin=0,vmax=100,cmap="Blues")
            for i in range(6):
                for j in range(6):
                    ax.text(j,i,f"{mat[i,j]:.1f}",ha="center",va="center",fontsize=8,
                            color="white" if mat[i,j]>55 else "black")
            ax.set(xticks=range(6),xticklabels=labels,yticks=range(6),yticklabels=labels,
                   xlabel="Recorded predicted label",ylabel="Recorded true label",title=phase)
        fig.colorbar(im,ax=axes,label="Expected row mass (%)")
        save(fig,"candidate_confusion")


def generate(source,out,aggregate_only=False,plots=True):
    source,out=Path(source).resolve(),Path(out).resolve()
    check(out!=source and source not in out.parents,"Report output must be outside source analysis")
    (meta,r,primary,bridge,index,summaries,cells,pareto,curves,grad,weight,classes,
     samples,persistence,conf)=load(source,aggregate_only)
    marginal_table=marginal(primary)
    paired=matched(primary)
    best={p:cells.sort_values([p+"_"+ACC+"_mean",p+"_"+TOTAL+"_mean","cell_id"],
                             ascending=[False,True,True]).iloc[0] for p in c.PHASES}
    candidate=best["selected"].cell_id
    final_best=best["final"].cell_id
    reference=c.cell_id(REFERENCE)
    ids=list(dict.fromkeys((candidate,final_best,reference)))
    comparison=cells.set_index("cell_id").loc[ids].reset_index()
    focal=best["selected"]
    subset=primary[(primary.learning_rate==focal.learning_rate)&(primary.reg_neurons==focal.reg_neurons)]
    baseline=subset[subset.reg_spikes==0].set_index("seed")
    conditional=[]
    for _,row in subset.iterrows():
        ref=baseline.loc[row.seed]
        for phase in c.PHASES:
            conditional.append(dict(learning_rate=row.learning_rate,reg_neurons=row.reg_neurons,
                reg_spikes=row.reg_spikes,seed=row.seed,phase=phase,
                accuracy_delta_pp=100*(row[phase+"_"+ACC]-ref[phase+"_"+ACC]),
                spike_delta=row[phase+"_"+TOTAL]-ref[phase+"_"+TOTAL]))
    conditional=pd.DataFrame(conditional)
    timing=pd.DataFrame([dict(stage=name,epochs=s["epochs"],repetitions=s["repetitions"],
        wall_hours=s["scheduler_timing"].get("wall_seconds",float("nan"))/3600,
        epochs_per_min=s["epochs"]*60/s["scheduler_timing"]["wall_seconds"]
            if s["scheduler_timing"].get("wall_seconds",0)>0 else None)
        for name,s in meta["stages"].items()])
    phase_diagnostics=[]
    for phase in c.PHASES:
        frame=primary[primary.cell_id==candidate]
        for field in ("loss_validation_classification","validation_margin_mean","validation_margin_p10",
                      "validation_margin_p25","validation_tie_fraction","validation_output_silent_fraction",
                      "loss_train_classification","loss_train_reg_spikes","loss_train_reg_neurons"):
            values=frame[phase+"_"+field]
            phase_diagnostics.append(dict(phase=phase,metric=field,n=int(values.count()),mean=values.mean(),
                                          sd=values.std(ddof=1)))
    phase_diagnostics=pd.DataFrame(phase_diagnostics)
    bridge_phase,bridge_epochs=bridge_comparison(primary,bridge,curves,grad)
    gs=gradient_stats(grad,candidate)
    sample_summary,difficult=sample_stats(samples,persistence,candidate)
    candidate_classes=(classes[(classes.role=="primary")&(classes.cell_id==candidate)]
        .groupby(["phase","label"],as_index=False).agg(
            accuracy_percent=("validation_accuracy_expected_per_class",lambda x:100*x.mean()),
            margin=("validation_margin_mean_per_class","mean"),
            nll=("validation_loss_classification_per_class","mean")))
    w=weight[(weight.role=="primary")&(weight.cell_id==candidate)]
    wrows=[]
    for ep in (1,30):
        for matrix in MATRICES:
            f=f"weight_{matrix}_effective_changed_fraction"
            values=w.loc[w.epoch==ep,f] if f in w else pd.Series(dtype=float)
            wrows.append(dict(epoch=ep,matrix=matrix,n=int(values.count()),changed_percent=100*values.mean()))
    wt=pd.DataFrame(wrows)
    out.mkdir(parents=True,exist_ok=False)
    tables=out/"tables"
    tables.mkdir()
    outputs={"factor_marginals":marginal_table,"matched_factor_effects":paired,
             "candidate_comparison":comparison,"candidate_seeds":primary[primary.cell_id.isin(ids)],
             "conditions_recomputed":cells,"gradient_summary":gs,"candidate_classes":candidate_classes,
             "candidate_weight_movement":wt,"bridge_phase_differences":bridge_phase,"bridge_epoch_differences":bridge_epochs}
    outputs["paired_interactions_and_contrasts"]=pd.DataFrame(list(c.contrasts(index)))
    outputs["conditional_l1_effects"]=conditional
    outputs["stage_timing"]=timing
    outputs["candidate_phase_diagnostics"]=phase_diagnostics
    if conf is not None:
        outputs["candidate_expected_confusion"]=conf[(conf.role=="primary")&(conf.cell_id==candidate)]
    for p in c.PHASES:
        outputs[p+"_pareto"]=cells[cells.cell_id.isin(pareto[p]["frontier"])]
    if sample_summary is not None:
        outputs["candidate_sample_summary"]=sample_summary
        outputs["candidate_difficult_samples"]=difficult
    for name,frame in outputs.items():
        frame.to_csv(tables/(name+".csv"),index=False)
    if plots:
        from scripts.plot_rsnn_campaign import plot
        plot(summaries,{"spike_efficiency":pareto},out)
        extra_plots(out,marginal_table,curves,grad,weight,conf,candidate,reference,final_best)
    try:
        revision=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        revision="unavailable"
    source_hashes={p.name:sha(p) for p in sorted(source.glob("*.csv"))}
    source_hashes["summary.json"]=sha(source/"summary.json")
    report_meta=dict(report_revision=revision,source_analysis=str(source),source_sha256=source_hashes,
                     training_revision=meta["training_revision"],dataset_sha256=meta["recorded_dataset_sha256"],
                     stages=meta["stages"],split_and_dataset_identity=meta["split_and_dataset_identity"],
                     sample_analysis=not aggregate_only,candidate=candidate,final_best=final_best,
                     reference=reference,spike_efficiency=pareto,limitations=meta["limitations"])
    (out/"report_provenance.json").write_text(json.dumps(report_meta,indent=2,allow_nan=False)+"\n")
    lines=["# RSNN weekend campaign — scientific report",
           "","> Final report for the recorded campaign; scientific interpretation remains exploratory until the zero-/one-based indexing audit is resolved.",
           "",f"Report code revision: \`{revision}\`. Training revision: \`{meta['training_revision']}\`.",
           f"Recorded dataset SHA-256: \`{meta['recorded_dataset_sha256']}\`.",
           "", "## 1. Scope, validation and coverage",
           "",f"120 unique cells; {len(primary)} primary and {len(bridge)} bridge repetitions; "
           f"{len(curves):,} epoch rows; {len(grad):,} sampled gradient rows.",
           f"Underlying validated sample observations reported by the campaign: {meta.get('sample_observations')}. "
           + (f"Phase observations rechecked here: {len(samples):,}." if samples is not None else "Sample analysis explicitly omitted."),
           "", "Source is the previously validated derived campaign, not the original archive payloads. "
           "This report rechecks identities, phase/curve agreement, condition means, frontiers and sample aggregates when enabled. "
           "The source SHA-256 values and original stage metadata are in [report_provenance.json](report_provenance.json).",
           "", "All comparisons use the three primary seeds; GPU0 seed44 on the 12 anchors is a separate bridge. "
           "Selected means last maximum expected validation accuracy per seed; final is epoch 30. "
           "Accuracy uses fractional tie credit. Activity is full-window hidden plus output spikes per sample, excluding external inputs.",
           "", "Scheduler timing (overlapping lane times, not additive campaign elapsed time):","",markdown(timing),
           "", "## 2. Balanced factorial effects","",
           "Each level is equally weighted over the other tested levels and seeds. This is descriptive over the discrete grid, not a population estimate."]
    def figure(name,caption):
        if plots:
            lines.extend(["",f"![{caption}](figures/{name}.png)","",caption])
    for factor,label in FACTORS.items():
        g=marginal_table[marginal_table.factor==factor]
        t=g[["level","n","selected_"+ACC,"selected_"+TOTAL,"final_"+ACC,"final_"+TOTAL]].copy()
        t["level"]=t.level.map(lambda x:f"{x:g}")
        lines.extend(["",f"### {label}","",markdown(accuracy_table(t).rename(columns={
            "level":label,"selected_"+TOTAL:"Selected spikes","final_"+TOTAL:"Final spikes"}))])
    figure("marginal_effects","Selected/final balanced marginal means; no continuous interpolation.")
    lines.extend(["","### Matched changes in one factor","",
        "Other factors and seed are held fixed. Positive accuracy deltas and negative spike deltas are favorable. "
        "Counts are matched training comparisons, not independent data replicates.",""])
    l1_mask=(paired.factor=="reg_spikes")&(paired.lower==0)
    l2_mask=(paired.factor=="reg_neurons")&(paired.lower.isin([0,.01]))&(paired.higher==max(c.L2))
    p=paired[(paired.phase=="final")&(l1_mask|l2_mask)].copy()
    p["factor"]=p.factor.map(FACTORS)
    for k in ("lower","higher"):
        p[k]=p[k].map(lambda x:f"{x:g}")
    lines.append(markdown(p[["factor","lower","higher","n","accuracy_delta_pp","spike_delta",
                             "spike_change_percent","accuracy_improved","spikes_reduced"]]))
    l1=paired[(paired.factor=="reg_spikes")&(paired.lower==0)&(paired.higher==.0015)&(paired.phase=="final")].iloc[0]
    l2=paired[(paired.factor=="reg_neurons")&(paired.lower==0)&(paired.higher==max(c.L2))&(paired.phase=="final")].iloc[0]
    lr=marginal_table[marginal_table.factor=="learning_rate"].sort_values("final_"+ACC,ascending=False).iloc[0]
    lines.extend(["",f"**Assessment.** Historical L1 changes final accuracy by {l1.accuracy_delta_pp:+.2f} pp "
        f"and activity by {l1.spike_change_percent:+.2f}% averaged over matched blocks. "
        f"The highest tested L2 versus zero changes accuracy by {l2.accuracy_delta_pp:+.2f} pp and activity by "
        f"{l2.spike_change_percent:+.2f}%, with fewer spikes in {int(l2.spikes_reduced)}/{int(l2.n)} blocks. "
        f"The best final marginal learning rate is {lr.level:g}. "
        "A marginal effect does not establish that a penalty is redundant or beneficial in every cell. "
        "Inspect conditional effects before choosing coefficients."])
    lines.extend(["","## 3. Interaction landscape",""])
    focus=float(best["selected"].learning_rate)
    for p in c.PHASES:
        for m,label,scale in ((ACC,"Accuracy (%)",100),(TOTAL,"Spikes/sample",1)):
            field=p+"_"+m+"_mean"
            grid=cells[cells.learning_rate==focus].pivot(index="reg_spikes",columns="reg_neurons",values=field)*scale
            grid.index=grid.index.map(lambda x:f"{x:g}")
            grid.columns=[f"{x:g}" for x in grid.columns]
            lines.extend(["",f"**{p.capitalize()} {label}, LR={focus:g}**","",
                          markdown(grid.reset_index().rename(columns={"reg_spikes":"L1 / L2"}))])
        figure(p+"_accuracy_interaction",f"{p.capitalize()} accuracy at all learning rates, separated by L1 and L2.")
        figure(p+"_spikes_interaction",f"{p.capitalize()} emitted spikes across the same cells.")
        figure(p+"_acc_validation_mean",f"{p.capitalize()} accuracy landscape.")
        figure(p+"_validation_emitted_spikes_total_mean_mean",f"{p.capitalize()} total activity landscape (log10(1+count)).")
        figure(p+"_validation_output_spikes_total_mean_mean",f"{p.capitalize()} output activity landscape.")
        figure(p+"_acc_validation_sd",f"{p.capitalize()} across-seed accuracy variability (sample SD).")
    lines.extend(["",f"### Conditional L1 effects at LR={focal.learning_rate:g}, L2={focal.reg_neurons:g}","",
        "Final epoch paired differences against L1=0 within each seed (accuracy in pp, spikes/sample):","",
        markdown(conditional[conditional.phase=="final"][["reg_spikes","seed","accuracy_delta_pp","spike_delta"]]
                 .assign(reg_spikes=lambda x:x.reg_spikes.map(lambda v:f"{v:g}")))])
    lines.extend(["","Conditional matched differences and adjacent-level two-factor differences of differences "
                  "at fixed third factor are saved in [tables/paired_interactions_and_contrasts.csv](tables/paired_interactions_and_contrasts.csv)."])
    lines.extend(["","## 4. Pareto frontiers and reference comparison",""])
    for p in c.PHASES:
        f=outputs[p+"_pareto"].sort_values(p+"_"+TOTAL+"_mean")
        t=f[["cell_id",*c.FACTORS,p+"_"+ACC+"_mean",p+"_"+TOTAL+"_mean"]].copy()
        for k in c.FACTORS:
            t[k]=t[k].map(lambda v:f"{v:g}")
        t[p+"_"+ACC+"_mean"]*=100
        lines.extend(["",f"### {p.capitalize()} frontier","",
                      markdown(t.rename(columns={p+"_"+ACC+"_mean":"Accuracy %",p+"_"+TOTAL+"_mean":"Spikes"})),
                      "","Minimum spikes within 0/1/2 pp of best mean accuracy:",""])
        tol=pd.DataFrame(pareto[p]["accuracy_tolerances"])
        tol.accuracy*=100
        lines.append(markdown(tol.rename(columns={"accuracy":"accuracy %","trial_id":"cell_id"})))
        figure(p+"_pareto",f"{p.capitalize()} accuracy–efficiency frontier.")
    cmp=comparison[["cell_id",*c.FACTORS,*[m+"_mean" for m in PHASE_METRICS]]].copy()
    for k in c.FACTORS:
        cmp[k]=cmp[k].map(lambda x:f"{x:g}")
    for p in c.PHASES:
        cmp[p+"_"+ACC+"_mean"]*=100
    cols=["cell_id",*c.FACTORS,"selected_"+ACC+"_mean","selected_"+TOTAL+"_mean",
          "final_"+ACC+"_mean","final_"+TOTAL+"_mean"]
    lines.extend(["","### Candidates and previous reference","",markdown(cmp[cols].rename(columns={
        "selected_"+ACC+"_mean":"Selected accuracy %","selected_"+TOTAL+"_mean":"Selected spikes",
        "final_"+ACC+"_mean":"Final accuracy %","final_"+TOTAL+"_mean":"Final spikes"}))])
    b=best["selected"]
    old=cells[cells.cell_id==reference].iloc[0]
    for p in c.PHASES:
        da=100*(b[p+"_"+ACC+"_mean"]-old[p+"_"+ACC+"_mean"])
        old_s=old[p+"_"+TOTAL+"_mean"]
        ds=100*(b[p+"_"+TOTAL+"_mean"]-old_s)/old_s if old_s>0 else float("nan")
        lines.append(f"\n{candidate} vs {reference} ({p}): {da:+.2f} pp accuracy, {ds:+.2f}% emitted spikes.")
    seedtable=primary[primary.cell_id.isin(ids)][["cell_id","seed","selected_epoch","selected_"+ACC,
        "final_"+ACC,"selected_"+TOTAL,"final_"+TOTAL]].sort_values(["cell_id","seed"])
    lines.extend(["","Per-seed results:","",markdown(accuracy_table(seedtable))])
    for p in c.PHASES:
        total=b[p+"_"+TOTAL+"_mean"]
        hidden=b[p+"_"+HIDDEN+"_mean"]
        output=b[p+"_"+OUTPUT+"_mean"]
        share=f"{100*output/total:.2f}%" if total>0 else "undefined"
        lines.append(f"\n{candidate} {p}: {hidden:.2f} hidden + {output:.2f} output = {total:.2f} spikes/sample; output share {share}.")
    figure("candidate_learning","Candidate, final-accuracy leader and historical reference: mean ± seed SD across epochs.")
    lines.extend(["","## 5. Gradients, weight movement and learning dynamics","",
        "Weighted first-batch norm ratios are not scalar loss shares or Adamax update ratios. "
        "Undefined ratios/cosines remain missing; epochs and batches are not independent training replicates.","",
        markdown(gs[gs.group=="candidate"].drop(columns="group"),decimals=6),"",
        "Median norm ratios across the primary grid at highest L2 (input weights):","",
        markdown(gs[(gs.matrix=="input")&gs.group.isin([f"L1={x:g}, L2={max(c.L2):g}" for x in c.L1])],
                 decimals=6),"",
        "Candidate phase diagnostics (seed means; fractions not percentages unless stated):","",markdown(phase_diagnostics),"",
        "Candidate effective weight change (percent; epoch1 relative to initialization, later epochs to preceding epoch):","",
        markdown(wt),"",
        "Nonzero weight movement is not proof of convergence or grounds for an early-stopping rule. "
        "Different seeds may have different gradient magnitudes and signs; sparse first-batch observations do not establish causality."])
    figure("candidate_gradients","Norm ratios (positive values on log scale) and cosine alignment by seed.")
    figure("candidate_weight_movement","Mean fraction of effective quantized weights changing per epoch.")
    lines.extend(["","## 6. Recorded class and sample behavior","",markdown(candidate_classes)])
    for p in c.PHASES:
        worst=candidate_classes[candidate_classes.phase==p].sort_values("accuracy_percent").iloc[0]
        lines.append(f"\nWeakest recorded class at {p}: {worst.label}, {worst.accuracy_percent:.2f}% expected accuracy.")
    if sample_summary is not None:
        lines.extend(["","Pooled descriptive distributions over sample-seed observations (same split repeated across seeds):","",
                      markdown(sample_summary),"","Ten lowest mean correctness recorded sample IDs across the candidate's three histories:","",
                      markdown(difficult.head(10),decimals=4)])
        figure("candidate_confusion","Fractional expected confusion by recorded label; rows normalized over three seeds.")
    else:
        lines.append("\nSample details omitted by --aggregate-only.")
    lines.extend(["","No semantic remapping is performed. Recorded labels/sample IDs must be checked against the indexing fix.",
        "", "## 7. Hardware reproducibility", "",
        f"{len(bridge_phase)} numeric selected/final comparisons, {int((bridge_phase.delta==0).sum())} exactly equal. "
        f"Maximum absolute phase difference: {bridge_phase.delta.abs().max():.6g}.",""])
    for group,frame in bridge_epochs.groupby("table"):
        lines.append(f"- {group}: {int(frame.paired_epochs.iloc[0])} matched epoch pairs; "
            f"{int(frame.numeric_pairs.sum())} numeric metric pairs, {int(frame.exact_equal.sum())} equal, "
            f"{int(frame.missingness_mismatch.sum())} missingness mismatches; maximum absolute difference "
            f"{frame.max_abs_difference.max():.6g}.")
    grad_bridge=bridge_epochs[bridge_epochs.table=="gradient"]
    for label,pattern in (("component and total norms",r"_(?:classification|l1|l2|total)_l2_norm$"),
                          ("cosines",r"_cosine$"),("component-sum residual",r"_sum_residual_l2_norm$")):
        subset=grad_bridge[grad_bridge.metric.str.contains(pattern,regex=True)]
        lines.append(f"- Gradient {label}: maximum absolute difference {subset.max_abs_difference.max():.6g}.")
    lines.extend(["","[Detailed bridge differences](tables/bridge_epoch_differences.csv) preserve metric-specific units. "
        "Agreement supports local reproducibility only, not bitwise weight equality or hardware invariance. "
        "The seed/device main effects are confounded outside the bridges.",
        "", "## 8. Assessment and next decision", "",
        f"Best selected-accuracy candidate: **{candidate}**; best final-accuracy candidate: **{final_best}**. "
        f"The tested learning-rate marginal leader is {lr.level:g}. "
        f"The highest tested L2 appears on {sum(cells.set_index('cell_id').loc[pareto['selected']['frontier']].reg_neurons==max(c.L2))}"
        f"/{len(pareto['selected']['frontier'])} selected frontier cells. "
        "Use these as exploratory reference configurations, not frozen deployment choices.",
        "", "After the indexing audit, consider a targeted refinement around favorable learning rates and L2, "
        "retaining L1=0 and the historical coefficient as controls. Evaluate sample/class safeguards, "
        "additional seeds and data splits, and a prespecified efficiency-aware checkpoint rule with retained weights. "
        "Output-inclusive or alternative regularizers remain separate proposals; no new run or accuracy sacrifice is approved here.",
        "", "### Limitations", "",
        *("- "+x for x in meta["limitations"]),
        "- Marginal means and paired contrasts are descriptive on this finite grid, not independent-data significance tests.",
        "- Spike counts are an efficiency proxy, not measured inference energy.",
        "- Selected validation maxima are selection-biased; no held-out outcomes used.",
        "", "## 9. Reproducibility and supporting artifacts", "",
        "All numbers in this report are computed from the local derived tables at execution, not copied from chat. "
        "See [provenance](report_provenance.json) and the machine-readable tables below. "
        "The original archives and existing analyses are untouched.", "",
        *("- ["+name+"](tables/"+name+".csv)" for name in sorted(outputs))])
    if plots:
        lines.extend(["","### Interactive and vector figures","",
            *("- ["+p.name+"](figures/"+p.name+")" for p in sorted((out/"figures").glob("*.html"))),
            "PNG previews are embedded above; matching PDF figures are under figures/. "
            "Interactive HTML is optional and requires Plotly."])
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    files=sorted(p for p in out.rglob("*") if p.is_file())
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(out).as_posix()}\n" for p in files))
    return out/"report.md"


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--aggregate-only",action="store_true",help="Explicitly omit sample-level tables")
    p.add_argument("--no-plots",action="store_true",help="Skip figures, e.g. for regression testing")
    args=p.parse_args(argv)
    print(generate(args.analysis,args.output,args.aggregate_only,not args.no_plots))


if __name__=="__main__":
    main()
