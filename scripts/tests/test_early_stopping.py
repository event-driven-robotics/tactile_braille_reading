import math

import pytest

from utils.early_stopping import Observation, Policy, decide, replay


def history(values, **kw):
    return tuple(Observation(i,a,**kw) for i,a in enumerate(values,1))


def run(h,p,score="output_spike_count",metric="expected_accuracy"):
    return replay(h,p,6,score_type=score,metric=metric)


def test_full_and_accuracy_plateau():
    h=history([.3]*30)
    assert run(h,Policy("full")) == (30,"full_budget")
    assert run(h,Policy("patience",warmup=10,patience=5)) == (10,"accuracy_plateau")
    assert run(h,Policy("patience",warmup=10,patience=5,accumulate=False))[0] == 15


def test_late_learning_protected_by_nll():
    h=tuple(Observation(i,1/6 if i<25 else .5,nll=4-i*.1)
            for i in range(1,31))
    assert run(h,Policy("patience",warmup=10,patience=5))[0]==10
    assert run(h,Policy("dual",warmup=10,patience=5))[0]==30


def test_missing_diagnostics_and_legacy():
    h=history([1/6]*30,train_accuracy=1/6)
    assert run(h,Policy("dual"))[0]==30
    assert run(h,Policy("legacy",warmup=10))[0]==30
    assert run(h,Policy("legacy",warmup=10),metric="legacy_accuracy")[0]==10


def test_margin_safeguard_and_prefix_invariance():
    h=tuple(Observation(i,.3,nll=1.,margin=i*.1) for i in range(1,31))
    p=Policy("margin",warmup=10,patience=5)
    assert run(h,p)[0]==30
    assert run(h,Policy("dual",warmup=10,patience=5))[0]==10
    p=Policy("patience",warmup=10,patience=5)
    assert run(h,p)[0]==run(h[:20],p)[0]==10


def test_uniform_guard_and_eprop_no_silence():
    h=history([1/6]*30,nll=math.log(6),margin=0,tie=1,entropy=1,hidden=0)
    p=Policy("uniform")
    assert run(h,p)[0]==30  # missing BPTT silence
    assert run(h,p,score="summed_membrane_softmax")[0]==25
    h=history([1/6]*30,nll=math.log(6),margin=0,tie=1,entropy=1,hidden=0,silence=1)
    assert run(h,p)[0]==25
    recovering=h[:24]+tuple(Observation(i,.5,nll=.5,margin=1,tie=0,entropy=.3,hidden=1,silence=0)
                           for i in range(25,31))
    assert run(recovering,p)[0]==30


def test_invalid_observations_and_epochs():
    with pytest.raises(ValueError):
        Observation(1,float("nan"))
    with pytest.raises(ValueError):
        Observation(1,.2,nll=float("inf"))
    with pytest.raises(ValueError):
        decide([Observation(2,.2)],Policy(),6,score_type="unknown",metric="legacy_accuracy")


def test_meaningful_progress_and_ties():
    h=history([.2]*8+[.21]*3+[.24]*19)
    p=Policy("patience",warmup=10,patience=5,accuracy_delta=.03)
    assert run(h,p)[0]==10  # tiny improvement does not reset patience
    p=Policy("patience",warmup=10,patience=5,accuracy_delta=.005)
    assert run(h,p)[0]==17  # last real improvement at epoch 12
