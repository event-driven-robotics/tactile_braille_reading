import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analyze_rsnn_campaign_cost import duration, share, describe


def test_share_uses_paired_coverage():
    frame=pd.DataFrame({"n":[1.,None,2.,4.],"d":[10.,100.,20.,None]})
    assert share(frame,"n","d")==pytest.approx((2,.1))
    count,value=share(pd.DataFrame({"n":[0.],"d":[0.]}),"n","d")
    assert count==1 and np.isnan(value)


def test_duration_requires_exact_source_and_nonnegative():
    assert duration({"source":"npz","t":2},"t")==2
    assert np.isnan(duration({"source":"log_rounded","t":2},"t"))
    with pytest.raises(ValueError,match="Invalid exact duration"):
        duration({"source":"npz","t":-1},"t")


def test_gradient_time_not_added_to_epoch():
    f=pd.DataFrame(dict(epoch_seconds=[10.,20.],optimization_seconds=[8.,16.],
                        validation_seconds=[1.,2.],train_evaluation_seconds=[0.,0.],
                        gradient_seconds=[0.,3.],gradient_sampled=[False,True]))
    d=describe(f)
    assert d["epoch_seconds_sum"]==30
    assert d["gradient_epoch_share"]==pytest.approx(.1)
    assert d["gradient_optimization_share"]==pytest.approx(3/24)
    assert d["sampled_gradient_mean_seconds"]==3
