"""Analyze the completed December 2026 RSNN campaign, without training.

Strictly select the four declared stages; exclude the canceled run and keep
GPU0 seed44 bridges separate. Indexing semantics are not repaired here.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_controlled_rsnn as a

LR = (.01, .03, .05, .07944159, .12, .2)
L1 = (0., .0015, .015, .15)
L2 = (0., .001, .003, .01, .02)
FACTORS = ("learning_rate", "reg_spikes", "reg_neurons")
CELLS = tuple(itertools.product(LR, L1, L2))
ANCHORS = set(itertools.product((.07944159,), L1, (0., .003, .01)))
PIN = "ff4983476b1799848d6b364a040701c598e3a4bb"
DATA_SHA = "2d55f8bf03043c4f07fd9f16e0631e3b1c0394f3aff800335fb5b6c84a5116c7"
FIXED = dict(epochs=30, letters=list("GHIJKL"), nb_hidden=12, batch_size=128,
             quantize_weights=8, evaluation_metric="expected_accuracy",
             train_eval_interval=0, weight_telemetry=True, validation_samples=True,
             gradient_sample_interval=5, random_tie_breaking=True,
             early_stop_epochs=0, validation=True, eprop=False, linear_decay=True,
             lower_bound=-1.)
STAGES = {
    "initial": ("controlled_rsnn_20261211_114536_744235_1580662", "0", (42,43,44), ANCHORS),
    "missing_l2": ("controlled_rsnn_20261211_174805_022453_2614434", "0", (42,43),
                   set(itertools.product((.07944159,), L1, (.001,.02)))),
    "remaining": ("controlled_rsnn_20261211_203104_931318_2962477", "0", (42,43),
                  {c for c in CELLS if c[0] != .07944159}),
    "gpu1": ("controlled_rsnn_20261211_130548_519276_1756058", "1", (44,), set(CELLS)),
}
REPORT_FOLDERS = {"initial":"initial", "missing_l2":"gpu0_missing_l2",
                  "remaining":"gpu0_remaining_grid", "gpu1":"gpu1_full_grid"}
PHASES = ("selected", "final")
METRICS = tuple(p+"_"+k for p in PHASES for k in (*a.SCALARS,*a.SPIKE_FIELDS))
PRIMARY_KEYS = {(c,s) for c in CELLS for s in (42,43,44)}
BRIDGE_KEYS = {(c,44) for c in ANCHORS}


def cell(row):
    return tuple(row[k] for k in FACTORS)


def cell_id(c):
    return f"cell_{CELLS.index(c)+1:03d}"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    a.require(ok, message)


def stage_paths(inventory, campaign_dir=None):
    """Use manifest experiment IDs, not trial IDs or latest-directory guesses."""
    results = {}
    for entry in inventory["exports"]:
        for archive in entry["archives"]:
            manifest = archive.get("manifest", {})
            if archive["name"] != "research.zip":
                continue
            for name,(exp,*_) in STAGES.items():
                if manifest.get("experiment_id") != exp:
                    continue
                require(name not in results, f"Ambiguous export for {name}")
                folder = (Path(entry["path"]) if campaign_dir is None else
                          Path(campaign_dir)/"reports"/REPORT_FOLDERS[name]).resolve()
                require(entry.get("dataset_sha256") == DATA_SHA, f"Inventory dataset hash: {name}")
                require((folder/"dataset.sha256").read_text().split()[0] == DATA_SHA,
                        f"Recorded dataset hash mismatch: {name}")
                research = folder/"research.zip"
                companion = folder/"validation_samples.zip"
                require(research.is_file() and companion.is_file(), f"Missing export: {name}")
                require(research.stat().st_size == archive["size_bytes"], f"Archive size mismatch: {name}")
                with zipfile.ZipFile(research) as z:
                    require(a.strict_json(z.read("manifest.json")) == manifest,
                            f"Inventory manifest mismatch: {name}")
                results[name] = (research, companion)
    require(set(results) == set(STAGES), "Missing campaign stages")
    return results


def validate_stage(name, manifest, plan, conditions, rows):
    exp,gpu,seeds,cells = STAGES[name]
    require(manifest["experiment_id"] == exp, f"Wrong experiment: {name}")
    require(tuple(plan["seeds"]) == seeds and plan["split_seed"] == 42
            and plan["loss_objective_version"] == "bptt_batch_mean_l2_v2",
            f"Plan mismatch: {name}")
    require(all(plan["fixed_parameters"].get(k) == v for k,v in FIXED.items()),
            f"Fixed parameters mismatch: {name}")
    require(plan["scheduler"]["device_slots"] == {gpu: 4 if gpu == "0" else 3}
            and plan["scheduler_timing"]["status"] == "SUCCEEDED", f"Scheduler mismatch: {name}")
    require({cell(c) for c in conditions} == cells and len(conditions) == len(cells)
            and all(c["status"] == "SUCCEEDED" and str(c["gpu"]) == gpu for c in conditions),
            f"Stage membership mismatch: {name}")
    require(len(rows) == len(cells)*len(seeds)*30, f"Epoch count mismatch: {name}")
    for r in rows:
        require(r.get("repository_commit") == PIN and r.get("repository_dirty") is False
                and str(r.get("gpu")) == gpu and r.get("split_seed") == 42
                and r.get("nb_hidden") == 12 and r.get("quantize_weights") == 8
                and r.get("classification_window_steps") == 0
                and r.get("score_type") == "output_spike_count"
                and r.get("validation_class_sample_count") == [20]*6
                and isinstance(r.get("split_fingerprint"), str) and r["split_fingerprint"]
                and isinstance(r.get("dataset_identifier"), str) and r["dataset_identifier"],
                f"Executed provenance mismatch: {r['epoch_id']}")


def role(stage, seed):
    return "bridge" if stage == "initial" and seed == 44 else "primary"


def tagged(row, stage):
    return {**row, "stage":stage, "experiment_id":STAGES[stage][0],
            "cell_id":cell_id(cell(row)), "role":role(stage,row["seed"])}


def summarize(primary):
    require(set(primary) == PRIMARY_KEYS, "Primary coverage mismatch")
    result = []
    for c in CELLS:
        reps = [primary[c,s] for s in (42,43,44)]
        row = dict(zip(FACTORS,c), cell_id=cell_id(c), trial_id=cell_id(c), exact_seeds=[42,43,44])
        for k in (*METRICS,"selected_epoch","first_best_epoch"):
            row.update({k+"_"+stat:v for stat,v in a.describe(r.get(k) for r in reps).items()})
        result.append(row)
    return result


def contrasts(primary):
    """All matched single-factor contrasts; adjacent-level two-factor interactions."""
    for i,j in itertools.combinations(range(3),2):
        other = 3-i-j
        levels = (LR,L1,L2)
        for fixed in levels[other]:
            for low_i,high_i in zip(levels[i],levels[i][1:]):
                for low_j,high_j in zip(levels[j],levels[j][1:]):
                    def at(x,y):
                        c = [None]*3
                        c[i],c[j],c[other] = x,y,fixed
                        return tuple(c)
                    corners = [at(low_i,low_j),at(high_i,low_j),
                               at(low_i,high_j),at(high_i,high_j)]
                    for field in (p+"_"+k for p in PHASES for k in ("acc_validation",*a.SPIKE_FIELDS)):
                        ds = [primary[corners[3],s][field]-primary[corners[2],s][field]
                              -primary[corners[1],s][field]+primary[corners[0],s][field]
                              for s in (42,43,44)]
                        yield {"kind":"interaction","factor":FACTORS[i]+" x "+FACTORS[j],
                               "fixed_factor":FACTORS[other],"fixed_value":fixed,
                               "corners":[cell_id(c) for c in corners],"metric":field,
                               "seeds":[42,43,44],"seed_deltas":ds,**a.describe(ds)}
    for left,right in itertools.combinations(CELLS,2):
        diff = [i for i in range(3) if left[i] != right[i]]
        if len(diff)!=1:
            continue
        i = diff[0]
        for field in (p+"_"+k for p in PHASES for k in ("acc_validation",*a.SPIKE_FIELDS,
                         "validation_margin_mean","loss_validation_classification")):
            ds = [primary[right,s][field]-primary[left,s][field] for s in (42,43,44)
                  if a.number(primary[right,s].get(field)) and a.number(primary[left,s].get(field))]
            yield {"kind":"single_factor","factor":FACTORS[i],"reference":cell_id(left),
                   "comparison":cell_id(right),"metric":field,"seed_deltas":ds,**a.describe(ds)}


def sample_analysis(name, research, companion, rows, reps):
    """Read/validate one stage at a time; retain selected/final and persistence summaries."""
    import numpy as np
    from scripts import analyze_validation_samples as s
    header, records, _ = s.read_samples(research, companion)
    require(header["observed_samples"] == len(rows)*120, f"Sample coverage: {name}")
    by_id = {r["epoch_id"]:r for r in rows}
    by_rep = {r["repetition_id"]:r for r in reps}
    membership = None
    samples, stats, confusion, persistence = [], [], [], {}
    for rec in records:
        raw = by_id[rec["epoch_id"]]
        rep = by_rep[rec["repetition_id"]]
        ids, targets = rec["sample_ids"], rec["targets"]
        m = dict(zip(ids,targets))
        if membership is None:
            membership = m
        require(m == membership, f"Membership changed: {rec['epoch_id']}")
        scores = np.asarray(rec["scores"], dtype=float)
        winners = scores == scores.max(1,keepdims=True)
        probabilities = winners/winners.sum(1,keepdims=True)
        expected = np.asarray(rec["expected_correctness"])
        hidden = np.asarray(rec["hidden_spikes_mean"])*12
        output = scores.sum(1)
        total = hidden+output
        for arr,k in zip((hidden,output,total),a.SPIKE_FIELDS):
            require(np.isclose(arr.mean(),a.spike_totals(raw,FIXED)[k],rtol=1e-12,atol=1e-12),
                    f"Sample spike count mismatch: {rec['epoch_id']}/{k}")
        base = {k:rep[k] for k in (*FACTORS,"cell_id","stage","role","experiment_id","repetition_id","seed","gpu")}
        for i,sid in enumerate(ids):
            key = (rec["repetition_id"],sid)
            item = persistence.setdefault(key,{**base,"sample_id":sid,"target_index_recorded":targets[i],
                "label_recorded":rec["class_labels"][targets[i]],"epochs":0,"correctness_sum":0.,
                "zero_epochs":0,"unique_correct_epochs":0})
            item["epochs"]+=1
            item["correctness_sum"]+=float(expected[i])
            item["zero_epochs"]+=int(expected[i]==0)
            item["unique_correct_epochs"]+=int(expected[i]==1)
        for phase,ep in (("selected",rep["selected_epoch"]),("final",30)):
            if rec["epoch"] != ep:
                continue
            y = np.asarray(targets)
            for i,sid in enumerate(ids):
                samples.append({**base,"phase":phase,"epoch":ep,"sample_id":sid,
                                "target_index_recorded":targets[i],"label_recorded":rec["class_labels"][targets[i]],
                                "scores":rec["scores"][i],"expected_correctness":float(expected[i]),
                                "margin":rec["margin"][i],"nll":rec["nll"][i],
                                "hidden_spikes":float(hidden[i]),"output_spikes":float(output[i]),
                                "total_spikes":float(total[i])})
            partitions = [("all","all",np.ones(len(y),dtype=bool))]
            partitions += [("class",label,y==j) for j,label in enumerate(rec["class_labels"])]
            partitions += [("correctness","unique",expected==1),("correctness","zero",expected==0),
                           ("correctness","fractional",(expected>0)&(expected<1))]
            for group,label,mask in partitions:
                if mask.any():
                    stats.append({**base,"phase":phase,"group":group,"label_recorded":label,
                                  "n":int(mask.sum()),"accuracy":float(expected[mask].mean()),
                                  "hidden_mean":float(hidden[mask].mean()),"output_mean":float(output[mask].mean()),
                                  "total_mean":float(total[mask].mean()),
                                  **{f"total_p{p}":float(np.percentile(total[mask],p)) for p in (50,90,95)}})
            for j,label in enumerate(rec["class_labels"]):
                for k,pred in enumerate(rec["class_labels"]):
                    confusion.append({**base,"phase":phase,"true_label_recorded":label,
                                      "predicted_label_recorded":pred,"expected_count":float(probabilities[y==j,k].sum()),
                                      "class_count":int((y==j).sum())})
    return membership, header, samples, stats, confusion, list(persistence.values())


def validate_output(inventory, output, campaign_dir=None):
    """Keep both original and preserved source data read-only."""
    out = Path(output).resolve()
    sources = [Path(entry["path"]).resolve()
               for entry in inventory.get("experiments", [])+inventory["exports"]]
    if campaign_dir is not None:
        root = Path(campaign_dir).resolve()
        require(out != root, "Output must not be the campaign root")
        sources += [(root/name).resolve() for name in ("reports","raw_runs","logs")]
    for source in sources:
        require(out != source and source not in out.parents,
                "Output must be outside source paths")


def analyze(inventory, output, include_samples=True, campaign_dir=None):
    validate_output(inventory, output, campaign_dir)
    paths = stage_paths(inventory, campaign_dir)
    output.mkdir(parents=True,exist_ok=False)
    primary, bridges, stage_reports = {},{},{}
    all_reps, classes, curves, gradient, weight = [],[],[],[],[]
    sample_rows, sample_stats, confusions, persistence = [],[],[],[]
    provenance, seen, membership = set(),set(),None
    for name in STAGES:
        research, companion = paths[name]
        print(f"Validating {name}: {research}",flush=True)
        report,reps,pc,_,cv = a.analyze(research)
        manifest,plan,conditions,_,rows,issues = a.load_archive(research)
        validate_stage(name,manifest,plan,conditions,rows)
        require(not issues and report["complete_grid"], f"Incomplete stage: {name}")
        for raw in rows:
            require(raw["epoch_id"] not in seen, "Duplicate canonical epoch identity")
            seen.add(raw["epoch_id"])
            provenance.add((raw["split_fingerprint"],raw["dataset_identifier"]))
            base = tagged({k:raw[k] for k in (*FACTORS,"seed","epoch","epoch_id","repetition_id","trial_id","gpu")},name)
            weight.append({**base,**{k:v for k,v in raw.items() if k.startswith("weight_")}})
            if raw.get("gradient_sampled") is True:
                g = {**base,**{k:raw.get(k) for k in a.GRADIENT_FIELDS}}
                for matrix in ("input","recurrent","output"):
                    prefix = f"gradient_{matrix}_"
                    denom = g.get(prefix+"classification_l2_norm")
                    for term in ("l1","l2"):
                        n = g.get(prefix+term+"_l2_norm")
                        g[prefix+term+"_to_classification"] = n/denom if a.number(n) and a.number(denom) and denom>0 else None
                gradient.append(g)
        tagged_reps = [tagged(r,name) for r in reps]
        for r in tagged_reps:
            dest = bridges if r["role"]=="bridge" else primary
            key = (cell(r),r["seed"])
            require(key not in dest, f"Duplicate semantic repetition: {key}")
            dest[key]=r
        all_reps.extend(tagged_reps)
        classes.extend(tagged(r,name) for r in pc)
        curves.extend(tagged(r,name) for r in cv)
        stage_reports[name] = {"experiment_id":manifest["experiment_id"],"aggregate_sha256":digest(research),
                               "epochs":len(rows),"repetitions":len(reps),
                               "gradient_samples":report["gradient_sampled_epochs"],
                               "scheduler_timing":plan["scheduler_timing"]}
        if include_samples:
            m,header,sr,ss,cf,ps = sample_analysis(name,research,companion,rows,tagged_reps)
            require(membership is None or membership==m, "Cross-stage sample membership mismatch")
            membership=m
            sample_rows.extend(sr)
            sample_stats.extend(ss)
            confusions.extend(cf)
            persistence.extend(ps)
            stage_reports[name]["companion_sha256"]=digest(companion)
            stage_reports[name]["sample_observations"]=header["observed_samples"]
    require(len(provenance)==1 and len(seen)==11160 and len(gradient)==2604,
            "Campaign identity or gradient coverage mismatch")
    require(set(bridges)==BRIDGE_KEYS,"Hardware bridge coverage mismatch")
    summaries=summarize(primary)
    bridge_rows=[]
    for key,b in sorted(bridges.items()):
        p=primary[key]
        for field in METRICS:
            x,y=b.get(field),p.get(field)
            if a.number(x) and a.number(y):
                bridge_rows.append({"cell_id":b["cell_id"],"seed":44,"metric":field,
                                    "gpu0":x,"gpu1":y,"gpu1_minus_gpu0":y-x})
    pair_rows=list(contrasts(primary))
    # Class/sample aggregates are conditional on recorded indexing semantics.
    for name,items in (("conditions",summaries),("repetitions",all_reps),("per_class",classes),
                       ("curves",curves),("gradient_samples",gradient),("weight_telemetry",weight),
                       ("paired_contrasts",pair_rows),("hardware_bridges",bridge_rows),
                       ("sample_selected_final",sample_rows),("sample_spike_summary",sample_stats),
                       ("expected_confusion",confusions),("sample_persistence",persistence)):
        if items:
            a.write_csv(output/(name+".csv"),items)
    report={"complete_primary_grid":True,"primary_repetitions":len(primary),"bridge_repetitions":len(bridges),
            "epochs":len(seen),"gradient_samples":len(gradient),"sample_analysis":include_samples,
            "sample_observations":sum(s.get("sample_observations",0) for s in stage_reports.values()) if include_samples else None,
            "stages":stage_reports,"split_and_dataset_identity":list(next(iter(provenance))),
            "recorded_dataset_sha256":DATA_SHA,"training_revision":PIN,
            "spike_efficiency":{p:a.pareto_summary(summaries,p,True) for p in PHASES},
            "limitations":["Exploratory recorded-index analysis: known zero/one-based issue unresolved; no remapping performed.",
                           "Archive consistency cannot establish semantic correctness of targets or sample IDs.",
                           "Dataset hash from recorded files, not a fresh hash of dataset bytes.",
                           "Seeds share one split; GPU and seed are associated. Bridges are not independent seeds.",
                           "No test results, new checkpoint rule, or deployment selection."]}
    (output/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report,summaries


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inventory",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--campaign-dir",type=Path,
                   help="Preserved campaign root with reports/{initial,gpu0_missing_l2,gpu0_remaining_grid,gpu1_full_grid}; retain original inventory manifest checks")
    p.add_argument("--aggregate-only",action="store_true",help="Defer sample companion analysis")
    p.add_argument("--no-plots",action="store_true")
    args=p.parse_args(argv)
    inventory=a.strict_json(args.inventory.read_bytes())
    out=args.output.resolve()
    report, summaries=analyze(inventory,out,not args.aggregate_only,args.campaign_dir)
    if not args.no_plots:
        from scripts.plot_rsnn_campaign import plot
        plot(summaries,report,out)
    print(json.dumps(report,indent=2,allow_nan=False))
    print(f"Analysis: {out}")


if __name__=="__main__":
    main()
