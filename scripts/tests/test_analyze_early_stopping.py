import json
import zipfile

import pytest

from scripts.analyze_early_stopping import (Trajectory, compare, load_historical,
                                            observations, summarize, verify_group)
from utils.early_stopping import Observation, Policy


def test_replay_regret_and_latest_tie():
    h=(Observation(1,.2,per_class=(.6,0,0)),
       Observation(2,.2,per_class=(0,.6,0)),
       Observation(3,.5,per_class=(.5,.5,.5)),
       Observation(4,.5,per_class=(.4,.6,.5)))
    run=Trajectory("a",42,3,"expected_accuracy","output_spike_count",h,.01)
    row=compare(run,Policy("fixed",warmup=2))
    assert row["retained_selected_epoch"]==2
    assert row["full_selected_epoch"]==4
    assert row["regret"]==pytest.approx(.3)
    assert row["per_class_regret"]==pytest.approx([.4,0,.5])
    s=summarize([row])
    assert s["saved_fraction"]==.5
    assert s["false_stop_rates"][0]["conditional"]==1
    assert s["spearman"] is None
    assert summarize([compare(run,Policy())])["false_stop_rates"][0]["conditional"] is None
    with pytest.raises(ValueError):
        verify_group([run],[42,43],4,.5)


def test_sparse_online_training_and_inapplicable_silence():
    h=observations([.2,.3],[.2,.3],{"validation_output_silent_fraction":[None,None],
        "loss_validation_classification":[1.,.9]},2,score_type="summed_membrane_softmax",
        aggregation="online_sample_mean_expected_accuracy")
    assert h[0].train_accuracy is None and h[0].silence is None
    assert h[1].nll==.9


def test_snapshot_complete_groups_and_test_fields_ignored(tmp_path):
    p=tmp_path/"snapshot.zip"
    payload={
        "experiment":{"params":{"trialCommand":"python x --group g --seeds 42 43 --letters A B C --epochs 2"}},
        "trial_jobs":[{"trialJobId":"a","status":"SUCCEEDED"}],
        "completed_trials":[{"trial_id":"a","learning_rate":.1,"seeds":[42,43],"objective":{"default":.4}}],
        "learning_curves":[{"trial_id":"a","repetition":i,"learning_rate":.1,
            "validation_accuracy":[.3,.4],"training_accuracy":[.3,.4],"training_loss":[2,1],
            "test_accuracy":"must not be read","diagnostics":{"test_loss":["bad"]}} for i in (1,2)],
        "skipped":[]}
    def write():
        with zipfile.ZipFile(p,"w") as z:
            for k,v in payload.items():
                z.writestr(k+".json",json.dumps(v))
    write()
    rows,issues=load_historical(p)
    assert len(rows)==2 and not issues
    payload["learning_curves"].pop()
    write()
    rows,issues=load_historical(p)
    assert not rows and issues
