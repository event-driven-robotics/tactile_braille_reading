"""Campaign-level coverage, hardware roles, and paired interaction regression tests."""
import itertools
import hashlib
import json
import zipfile
from collections import Counter

import pytest

from scripts import analyze_rsnn_campaign as c
from scripts import analyze_controlled_rsnn as a


def primary_fixture():
    result={}
    for lr,l1,l2 in c.CELLS:
        for seed in (42,43,44):
            # Synthetic deterministic surface with a known L1/L2 interaction.
            acc=.5+lr+l1*l2+seed/10000
            spikes=100+lr*10-l1*10-l2*100
            row=dict(zip(c.FACTORS,(lr,l1,l2)))
            row.update(seed=seed,selected_epoch=30,first_best_epoch=29)
            for phase in c.PHASES:
                row[phase+"_acc_validation"]=acc
                for field in a.SPIKE_FIELDS:
                    row[phase+"_"+field]=spikes
            result[((lr,l1,l2),seed)]=row
    return result


def test_stage_design_and_roles():
    counts=Counter()
    for name,(_,gpu,seeds,cells) in c.STAGES.items():
        for cell,seed in itertools.product(cells,seeds):
            counts[c.role(name,seed),cell,seed]+=1
            if c.role(name,seed)=="primary":
                assert gpu==("1" if seed==44 else "0")
    assert set(counts)=={("primary",cell,seed) for cell,seed in c.PRIMARY_KEYS}|{
        ("bridge",cell,seed) for cell,seed in c.BRIDGE_KEYS}
    assert set(counts.values())=={1}
    assert len(c.PRIMARY_KEYS)==360 and len(c.BRIDGE_KEYS)==12
    assert len(counts)*30==11160


def test_summary_pareto_and_coverage():
    primary=primary_fixture()
    summaries=c.summarize(primary)
    assert len(summaries)==120
    assert summaries[0]["selected_acc_validation_mean"]==pytest.approx(.5143)
    assert summaries[0]["selected_acc_validation_n"]==3
    assert a.pareto_summary(summaries,"final",True)["available"]
    primary.pop(next(iter(primary)))
    with pytest.raises(ValueError,match="Primary coverage"):
        c.summarize(primary)


def test_paired_contrast_and_interaction():
    rows=list(c.contrasts(primary_fixture()))
    wanted=next(r for r in rows if r["kind"]=="interaction"
                and r["factor"]=="reg_spikes x reg_neurons"
                and r["metric"]=="final_acc_validation")
    assert wanted["seed_deltas"]==pytest.approx([.0015*.001]*3)
    pair=next(r for r in rows if r["kind"]=="single_factor"
              and r["reference"]=="cell_001" and r["comparison"]=="cell_002"
              and r["metric"]=="final_validation_emitted_spikes_total_mean")
    assert pair["seed_deltas"]==pytest.approx([-.1]*3)


def test_recorded_index_and_stage_provenance():
    name="initial"
    exp,gpu,seeds,cells=c.STAGES[name]
    plan={"fixed_parameters":dict(c.FIXED),"seeds":list(seeds),"split_seed":42,
          "loss_objective_version":"bptt_batch_mean_l2_v2",
          "scheduler":{"device_slots":{"0":4}},"scheduler_timing":{"status":"SUCCEEDED"}}
    conditions=[dict(zip(c.FACTORS,cell),status="SUCCEEDED",gpu=gpu) for cell in cells]
    row={"epoch_id":"synthetic","repository_commit":c.PIN,"repository_dirty":False,
         "gpu":gpu,"split_seed":42,"nb_hidden":12,"quantize_weights":8,
         "classification_window_steps":0,"score_type":"output_spike_count",
         "validation_class_sample_count":[20]*6,"split_fingerprint":"split","dataset_identifier":"data"}
    rows=[row.copy() for _ in range(1080)]
    c.validate_stage(name,{"experiment_id":exp},plan,conditions,rows)
    rows[0]["classification_window_steps"]=1
    with pytest.raises(ValueError,match="Executed provenance mismatch"):
        c.validate_stage(name,{"experiment_id":exp},plan,conditions,rows)


def synthetic_stage(folder, name):
    """Use the actual controlled archive schema and the complete campaign design."""
    exp,gpu,seeds,cells=c.STAGES[name]
    folder.mkdir()
    conditions, reps, rows = [], [], []
    for i, factors in enumerate(sorted(cells),1):
        trial=f"fixed_{i:03d}"
        condition=dict(zip(c.FACTORS,factors),trial_id=trial,gpu=gpu,status="SUCCEEDED")
        conditions.append(condition)
        for rep,seed in enumerate(seeds,1):
            rid=a.identity(exp,trial,rep)
            reps.append(dict(repetition_id=rid,trial_id=trial,seed=seed,
                             observed_epochs=30,planned_epochs=30,exact_full_budget=True))
            for ep in range(1,31):
                sampled=ep==1 or ep%5==0
                acc=.5+.1*(factors[2]>0)
                row=dict(condition,experiment_id=exp,repetition=rep,seed=seed,epoch=ep,
                         repetition_id=rid,epoch_id=a.identity(exp,trial,rep,ep),
                         source="npz",repository_commit=c.PIN,repository_dirty=False,
                         split_seed=42,split_fingerprint="split",dataset_identifier="data",
                         nb_hidden=12,quantize_weights=8,classification_window_steps=0,
                         score_type="output_spike_count",class_labels=c.FIXED["letters"],
                         evaluation_metric="expected_accuracy",loss_objective_version="bptt_batch_mean_l2_v2",
                         reg_spikes_coefficient=factors[1],reg_neurons_coefficient=factors[2],
                         acc_validation=acc,validation_accuracy_expected=acc,
                         validation_accuracy_expected_per_class=[acc]*6,validation_class_sample_count=[20]*6,
                         loss_train=2.,loss_train_classification=1.,loss_train_reg_spikes=.25,
                         loss_train_reg_neurons=.75,validation_hidden_spikes_mean=10.,
                         validation_score_correct_mean=5.,validation_score_incorrect_total_mean=3.,
                         gradient_sampled=sampled,gradient_measurement_seconds=.2 if sampled else 0.)
                if sampled:
                    row.update(gradient_batch_index=1,gradient_batch_size=128,
                               gradient_input_classification_l2_norm=1.,gradient_input_l1_l2_norm=0.,
                               gradient_input_l2_l2_norm=0.,gradient_input_total_l2_norm=1.,
                               gradient_input_sum_residual_l2_norm=0.)
                rows.append(row)
    plan=dict(fixed_parameters=c.FIXED,seeds=list(seeds),split_seed=42,
              loss_objective_version="bptt_batch_mean_l2_v2",
              planned_epochs=len(rows),planned_repetitions=len(reps),
              scheduler={"device_slots":{gpu:4 if gpu=="0" else 3}},
              scheduler_timing={"status":"SUCCEEDED"})
    payload={"experiment_plan.json":json.dumps(plan),"conditions.json":json.dumps(conditions),
             "repetitions.json":json.dumps(reps),"epochs.jsonl":"\n".join(map(json.dumps,rows)),
             "issues.json":"[]"}
    manifest=dict(experiment_id=exp,export_schema_version=1,kind="controlled",
                  exported_at="2026-12-15",condition_count=len(conditions),
                  observed_epochs=len(rows),observed_repetitions=len(reps),
                  sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()})
    archive=folder/"research.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json",json.dumps(manifest))
        for k,v in payload.items():
            z.writestr(k,v)
    (folder/"dataset.sha256").write_text(c.DATA_SHA+"  data.pkl\n")
    # Aggregate-only integration test: companion existence is still checked,
    # but its payload is not consumed in this mode.
    (folder/"validation_samples.zip").touch()
    return dict(path=str(folder),dataset_sha256=c.DATA_SHA,
                archives=[dict(name=archive.name,size_bytes=archive.stat().st_size,manifest=manifest)])


def test_full_campaign_real_archive_analyzer_integration(tmp_path):
    """Exercise campaign entry point against real synthetic ZIPs, not mocked return values."""
    inventory={"exports":[synthetic_stage(tmp_path/name,name) for name in c.STAGES]}
    out=tmp_path/"output"
    report,summaries=c.analyze(inventory,out,include_samples=False)
    assert report["complete_primary_grid"]
    assert report["epochs"]==11160
    assert report["gradient_samples"]==2604
    assert report["primary_repetitions"]==360 and report["bridge_repetitions"]==12
    assert report["sample_observations"] is None
    assert len(summaries)==120
    assert report["spike_efficiency"]["final"]["available"]
    assert (out/"curves.csv").is_file() and (out/"hardware_bridges.csv").is_file()
    assert len((out/"curves.csv").read_text().splitlines())==11161


def test_relocated_campaign_uses_preserved_reports(tmp_path):
    root=tmp_path/"preserved"
    (root/"reports").mkdir(parents=True)
    entries=[]
    for name in c.STAGES:
        entry=synthetic_stage(root/"reports"/c.REPORT_FOLDERS[name],name)
        entry["path"]=str(tmp_path/"deleted_tmp"/name)
        entries.append(entry)
    inventory={"exports":entries,"experiments":[{"path":str(tmp_path/"deleted_tmp"/"runs")}]}
    paths=c.stage_paths(inventory,root)
    assert all(research.parent==root/"reports"/c.REPORT_FOLDERS[name]
               for name,(research,_) in paths.items())
    out=root/"analysis_replay"
    report,_=c.analyze(inventory,out,include_samples=False,campaign_dir=root)
    assert report["complete_primary_grid"] and report["epochs"]==11160
    for target in (root,root/"reports"/"new",root/"raw_runs"/"new",root/"logs"/"new"):
        with pytest.raises(ValueError,match="Output must"):
            c.validate_output(inventory,target,root)
    # Relocation never weakens the original manifest checks.
    entries[0]["archives"][0]["manifest"]["observed_epochs"]=0
    with pytest.raises(ValueError,match="Inventory manifest mismatch"):
        c.stage_paths(inventory,root)


def test_scientific_markdown_report_end_to_end(tmp_path):
    """Report uses actual derived CSVs, exercises sample validation and all static figures."""
    import pandas as pd
    from scripts import report_rsnn_campaign as report
    source=tmp_path/"analysis"
    inventory={"exports":[synthetic_stage(tmp_path/name,name) for name in c.STAGES]}
    c.analyze(inventory,source,include_samples=False)
    r=pd.read_csv(source/"repetitions.csv",float_precision="round_trip")
    samples,persistence,confusion=[],[],[]
    labels=c.FIXED["letters"]
    for row in r.to_dict("records"):
        base={k:row[k] for k in ("cell_id","seed","role")}
        correct=round(20*row["selected_acc_validation"])
        for j,label in enumerate(labels):
            for i in range(20):
                sample=dict(base,sample_id=j*20+i,label_recorded=label)
                hit=int(i<correct)
                persistence.append(dict(sample,epochs=30,correctness_sum=30*hit,
                                        unique_correct_epochs=30*hit,zero_epochs=30*(1-hit)))
                for phase in c.PHASES:
                    samples.append(dict(sample,phase=phase,expected_correctness=hit,
                                       hidden_spikes=120.,output_spikes=8.,total_spikes=128.,
                                       margin=8. if hit else -8.,nll=.1 if hit else 8.))
            for phase in c.PHASES:
                for k,pred in enumerate(labels):
                    confusion.append(dict(base,phase=phase,true_label_recorded=label,
                        predicted_label_recorded=pred,expected_count=correct if k==j else
                        20-correct if k==(j+1)%6 else 0))
    for name,rows in (("sample_selected_final",samples),("sample_persistence",persistence),
                      ("expected_confusion",confusion)):
        pd.DataFrame(rows).to_csv(source/(name+".csv"),index=False)
    meta=json.loads((source/"summary.json").read_text())
    meta.update(sample_analysis=True,sample_observations=1339200)
    (source/"summary.json").write_text(json.dumps(meta))
    output=tmp_path/"report"
    path=report.generate(source,output)
    text=path.read_text()
    assert "60.00" in text and "128.00" in text
    assert "cell_002" in text and "zero-/one-based" in text
    assert "360 primary and 12 bridge" in text
    assert (output/"figures"/"candidate_confusion.png").is_file()
    assert (output/"figures"/"marginal_effects.pdf").is_file()
    assert (output/"tables"/"conditional_l1_effects.csv").is_file()
    for line in (output/"SHA256SUMS").read_text().splitlines():
        digest,name=line.split("  ",1)
        assert report.sha(output/name)==digest
    # Recomputed means must agree with the source analysis, not merely render.
    conditions=pd.read_csv(source/"conditions.csv")
    conditions.loc[0,"selected_acc_validation_mean"]=.99
    conditions.to_csv(source/"conditions.csv",index=False)
    with pytest.raises(ValueError,match="Published mean mismatch"):
        report.generate(source,tmp_path/"bad_report",plots=False)
    assert not (tmp_path/"bad_report").exists()
