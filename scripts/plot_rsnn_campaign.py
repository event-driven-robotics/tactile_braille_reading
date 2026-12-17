"""Static and self-contained interactive visualizations of validated campaign tables."""
from __future__ import annotations

import html
import json
from pathlib import Path

from scripts import analyze_rsnn_campaign as campaign


def plot(rows, report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    lookup = {campaign.cell(r):r for r in rows}
    figures = out/"figures"
    figures.mkdir()
    def save(fig,name):
        fig.savefig(figures/(name+".png"),dpi=180,bbox_inches="tight")
        fig.savefig(figures/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
    for phase in campaign.PHASES:
        accuracy = phase+"_acc_validation_mean"
        spikes = phase+"_validation_emitted_spikes_total_mean_mean"
        for field,label,log in ((accuracy,"Expected accuracy (%)",False),
                                (spikes,"Mean emitted spikes/sample (log10(1+count))",True),
                                (phase+"_validation_output_spikes_total_mean_mean","Output spikes/sample (log10(1+count))",True),
                                (phase+"_acc_validation_sd","Accuracy seed SD (pp)",False)):
            data = [np.asarray([[lookup[lr,l1,l2][field] for lr in campaign.LR]
                                for l2 in campaign.L2]) for l1 in campaign.L1]
            data = [np.log10(1+x) if log else 100*x for x in data]
            fig,axes = plt.subplots(2,2,figsize=(11,8),layout="constrained")
            for ax,l1,values in zip(axes.flat,campaign.L1,data):
                im=ax.imshow(values,aspect="auto",origin="lower",vmin=min(x.min() for x in data),
                             vmax=max(x.max() for x in data),cmap="viridis")
                ax.set(title=f"L1 = {l1:g}",xlabel="Learning rate",ylabel="L2")
                ax.set_xticks(range(len(campaign.LR)),[f"{x:.5g}" for x in campaign.LR],rotation=30)
                ax.set_yticks(range(len(campaign.L2)),[f"{x:g}" for x in campaign.L2])
            fig.colorbar(im,ax=axes,label=label)
            fig.suptitle(f"{phase.capitalize()} — {label}\nRecorded-index exploratory analysis")
            save(fig,field)
        fig,ax=plt.subplots(figsize=(8,5),layout="constrained")
        for l1 in campaign.L1:
            subset=[r for r in rows if r["reg_spikes"]==l1]
            ax.scatter([r[spikes] for r in subset],[100*r[accuracy] for r in subset],label=f"L1={l1:g}",alpha=.7)
        frontier=set(report["spike_efficiency"][phase]["frontier"])
        front=sorted([r for r in rows if r["cell_id"] in frontier],key=lambda r:r[spikes])
        ax.plot([r[spikes] for r in front],[100*r[accuracy] for r in front],"k-o",label="Pareto")
        for r in front:
            ax.annotate(r["cell_id"],(r[spikes],100*r[accuracy]),fontsize=7)
        ax.set(xscale="symlog",xlabel="Mean hidden + output spikes/sample",ylabel="Expected accuracy (%)",
               title=f"{phase.capitalize()} — primary three-seed means")
        ax.legend()
        save(fig,phase+"_pareto")
        for field,label in ((accuracy,"Accuracy (%)"),(spikes,"Total emitted spikes/sample")):
            fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained",sharey=True)
            for ax,lr in zip(axes.flat,campaign.LR):
                for l1 in campaign.L1:
                    vals=[lookup[lr,l1,l2][field] for l2 in campaign.L2]
                    ax.plot(range(len(campaign.L2)),[100*v for v in vals] if field==accuracy else vals,
                            marker="o",label=f"L1={l1:g}")
                ax.set(title=f"LR={lr:g}",xlabel="L2",ylabel=label)
                ax.set_xticks(range(len(campaign.L2)),[f"{v:g}" for v in campaign.L2])
                if field==spikes:
                    ax.set_yscale("symlog")
            axes.flat[0].legend(fontsize=8)
            save(fig,phase+"_"+("accuracy" if field==accuracy else "spikes")+"_interaction")
    # Optional Plotly gives genuine offline 3D interaction without a CDN.
    try:
        import plotly.graph_objects as go
    except ImportError:
        (figures/"interactive_unavailable.txt").write_text(
            "Install plotly in the analysis environment to generate interactive 3D HTML.\n")
        return
    for phase in campaign.PHASES:
        acc=phase+"_acc_validation_mean"
        spikes=phase+"_validation_emitted_spikes_total_mean_mean"
        for field,label in ((acc,"Expected accuracy (%)"),(spikes,"log10(1+total spikes/sample)")):
            colors=[100*r[field] if field==acc else float(np.log10(1+r[field])) for r in rows]
            fig=go.Figure(go.Scatter3d(
                x=[campaign.LR.index(r["learning_rate"]) for r in rows],
                y=[campaign.L1.index(r["reg_spikes"]) for r in rows],
                z=[campaign.L2.index(r["reg_neurons"]) for r in rows],
                mode="markers", marker=dict(size=6,color=colors,colorscale="Viridis",
                                            colorbar=dict(title=label)),
                text=[f"{r['cell_id']}<br>LR={r['learning_rate']}<br>L1={r['reg_spikes']}<br>L2={r['reg_neurons']}<br>Accuracy={100*r[acc]:.3f}%<br>Spikes={r[spikes]:.3f}" for r in rows],
                hovertemplate="%{text}<extra></extra>"))
            fig.update_layout(title=f"{phase.capitalize()} — recorded-index exploratory",
                scene={axis:dict(title=title,tickmode="array",tickvals=list(range(len(values))),
                                 ticktext=[f"{v:g}" for v in values])
                       for axis,title,values in (("xaxis","LR",campaign.LR),("yaxis","L1",campaign.L1),("zaxis","L2",campaign.L2))})
            fig.write_html(figures/(phase+"_"+("accuracy" if field==acc else "spikes")+"_3d.html"),
                           include_plotlyjs=True,full_html=True)
