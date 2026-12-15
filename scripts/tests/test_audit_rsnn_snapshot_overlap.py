import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_rsnn_snapshot_overlap import reconciliation


def row(epoch, source, value):
    return dict(epoch_id=str(epoch),repetition_id="r",trial_id="t",experiment_id="e",
                repetition=1,epoch=epoch,acc_validation=value,
                metric_sources={"acc_validation":source})


def snapshot(rows, complete=False):
    return {},{},{},{"r":{"planned_epochs":2,"exact_full_budget":complete}}, {r["epoch_id"]:r for r in rows},[]


def merged(rows, conflict=False):
    return dict(groups={"r":rows},repetitions={"r":{"planned_epochs":2,
                "exact_full_budget":not conflict,"exact_conflicts":["conflict"] if conflict else []}},issues=[])


def test_partial_rounded_to_exact_and_union():
    old=row(1,"log_rounded",.4)
    new=row(1,"npz",.41)
    end=row(2,"npz",.5)
    result=reconciliation([snapshot([old]),snapshot([new,end],True)],
                          merged([new,end]),{"acc_validation"})
    assert not result["mismatches"]
    assert result["counts"]["overlapping_epochs"]==1
    assert result["counts"]["rounded_to_exact_fields"]==1
    assert result["merged_epochs"]==2


def test_exact_conflict_requires_quarantine():
    a=row(1,"journal",.4)
    b=row(1,"npz",.41)
    end=row(2,"npz",.5)
    inputs=[snapshot([a]),snapshot([b,end],True)]
    result=reconciliation(inputs,merged([b,end]),{"acc_validation"})
    assert result["mismatches"]["conflict_quarantined"]==1
    assert not reconciliation(inputs,merged([b,end],True),{"acc_validation"})["mismatches"]
