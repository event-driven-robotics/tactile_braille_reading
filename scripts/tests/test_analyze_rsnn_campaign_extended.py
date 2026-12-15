import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_rsnn_campaign_extended import frontier, projection, run, window


def test_frontier_strict_ties_and_dominance():
    data = pd.DataFrame({'benefit': [2, 2, 1, 3, 1], 'cost': [2, 2, 2, 4, 1]})
    assert list(frontier(data, 'benefit', 'cost').index) == [0, 1, 3, 4]


def test_projection_zero_and_undefined():
    got = projection(pd.Series([2., 2., 0., 2.]), pd.Series([1., 0., 1., 1.]),
                     pd.Series([-.5, np.nan, 1., np.nan]))
    np.testing.assert_allclose(got, [-.25, 0., np.nan, np.nan], equal_nan=True)


def test_windows():
    assert list(window(pd.Series([1, 10, 11, 20, 21, 30]))) == ['early', 'early', 'middle', 'middle', 'late', 'late']


def test_reject_output_inside_source(tmp_path):
    with pytest.raises(ValueError, match='outside source'):
        run(tmp_path, tmp_path / 'output')
