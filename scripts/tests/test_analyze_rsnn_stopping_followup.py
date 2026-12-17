import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analyze_rsnn_stopping_followup import frontier, protected_keep


def test_frontier_protects_low_activity_and_ties():
    d=pd.DataFrame({"accuracy":[.9,.8,.7,.7,.6],"spikes":[300,400,100,100,200]},
                   index=list("abcde"))
    assert frontier(d,"accuracy","spikes")=={"a","c","d"}
    assert protected_keep(d,2)=={"a","c","d"}
    assert protected_keep(d,4)=={"a","b","c","d"}


def test_fill_retains_accuracy_boundary_ties():
    d=pd.DataFrame({"accuracy":[.9,.8,.8,.7],"spikes":[100,200,300,400]},
                   index=list("abcd"))
    assert protected_keep(d,2)=={"a","b","c"}
