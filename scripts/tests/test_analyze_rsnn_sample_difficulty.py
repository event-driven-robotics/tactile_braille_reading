import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analyze_rsnn_sample_difficulty import expected_credit,rank_agreement


def test_expected_credit_ties_and_silence():
    credit,p=expected_credit([[0,0,0],[2,2,1],[1,3,2],[4,2,0]],[1,0,0,0])
    np.testing.assert_allclose(credit,[1/3,1/2,0,1])
    np.testing.assert_allclose(p.sum(axis=1),1)


def test_invalid_scores_and_targets():
    with pytest.raises(ValueError):
        expected_credit([[1,2]],[2])
    with pytest.raises(ValueError):
        expected_credit([[1,float("nan")]],[0])


def test_rank_agreement_constant_and_reversal():
    assert np.isnan(rank_agreement([1,1,1],[1,2,3]))
    assert rank_agreement([1,2,3],[3,2,1])==pytest.approx(-1)
    assert rank_agreement([1,1,3],[4,4,9])==pytest.approx(1)
