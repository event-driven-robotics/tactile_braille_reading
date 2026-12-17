import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_rsnn_consumer import equal, same_replay


def test_equal_nested_and_boolean():
    assert equal([.1,None,"G"],[.1+1e-12,None,"G"])
    assert not equal([.1,None],[.1,0])
    assert not equal(True,1)
    assert not equal([1],[1,2])


def test_duplicate_comparison_ignores_input_names_not_outcomes():
    a=dict(input=["a"],policies=[{"value":1}],exclusions=[])
    b=dict(input=["a","a"],policies=[{"value":1}],exclusions=[])
    assert same_replay(a,b)
    b["policies"][0]["value"]=2
    assert not same_replay(a,b)
