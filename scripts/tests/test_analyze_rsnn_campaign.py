"""Campaign-level coverage, hardware roles, and paired interaction regression tests."""
import itertools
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
