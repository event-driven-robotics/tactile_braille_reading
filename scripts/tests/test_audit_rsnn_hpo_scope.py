import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_rsnn_hpo_scope import compare_aliases


def row(eid, source, value, epoch=1):
    return dict(epoch_id=eid,trial_id="trial",repetition=1,epoch=epoch,
                acc_validation=value,metric_sources={"acc_validation":source})


def test_scope_aliases_and_missing_log_coverage():
    group={"g1":row("g1","npz",.5),"g2":row("g2","log_rounded",.4,2)}
    direct={"d1":row("d1","npz",.5)}
    a=compare_aliases(group,direct,"trial",{"acc_validation"})
    assert a["shared_physical_epochs"]==1 and a["group_only_epochs"]==1
    assert a["checks"]["distinct_canonical_epoch_ids"]==1
    assert a["checks"]["shared_exact_fields"]==1 and not a["exact_conflicts"]


def test_exact_disagreement_not_hidden_by_priority():
    a=compare_aliases({"g":row("g","journal",.5)},{"d":row("d","npz",.6)},
                      "trial",{"acc_validation"})
    assert a["exact_conflicts"]=={"acc_validation":1}
    assert a["metric_source_differences"]=={"acc_validation":1}
