"""M4b actual last-consumer ownership and exact native replay."""
import ast
import os
from pathlib import Path
import weakref

import pytest
import torch

from scripts.research.rsnn_memory_m4b_static import BASE_BLOB,blob,restore_train
from scripts.research.rsnn_memory_m5c2_static import restore_if_candidate
from scripts.tests.test_corrected_eprop import DEVICES,DTYPES,MODES
from scripts.tests.test_rsnn_memory_m1 import exercise
from utils import train_snn as training


def pinned_train():
    export=os.environ.get("RSNN_M4B_BASELINE_TRAIN_SNN")
    source=(Path(export).read_text() if export else
            restore_train(restore_if_candidate(Path(training.__file__).read_text())))
    assert blob(source)==BASE_BLOB
    node=next(n for n in ast.parse(source).body
              if isinstance(n,ast.FunctionDef) and n.name=="train")
    ns=dict(vars(training))
    exec(compile(ast.Module(body=[node],type_ignores=[]),
                 export or "<verified M3b train>","exec"),ns)
    return ns["train"]


def arm(device,dtype,mode,route,config,baseline,monkeypatch,fault=None):
    """Observe actual consumer calls without retaining tensor/view/storage objects."""
    early=not baseline and route=="ordinary" and mode in MODES
    refs=[]; inputs=[]; expanded=[]; masks=[]; visits=[]
    pending=False
    forward=training.run_snn
    validate=training.check_activity
    classify=training.classification_window
    grads=training.grads_batch
    check=training.check_update_inputs
    monitor=training.ClassificationMetrics.update
    def alive():
        return [r() is not None for r in refs[-1]]
    def all_live():
        return [True]*len(refs[-1])
    def score_expected():
        return [True,True,True,False] if early else all_live()
    def post_expected():
        return [False,False,True,False] if early else all_live()
    def forward_observed(*a,**kw):
        nonlocal pending
        assert not pending
        out,recs=forward(*a,**kw)
        x=kw["inputs"]
        refs.append([weakref.ref(t) for t in (out,*recs)])
        inputs.append(weakref.ref(x))
        if mode in MODES:
            e=kw["_eprop_input_sink"][0]
            assert (e is x)==(config==0)
            assert (e.untyped_storage().data_ptr()==x.untyped_storage().data_ptr())==(config==0)
            expanded.append(weakref.ref(e))
        pending=True
        visits.append("forward")
        return out,recs
    def activity(*a,**kw):
        assert pending and alive()==all_live()
        result=validate(*a,**kw)
        assert alive()==all_live()
        visits.append("activity")
        return result
    def score(*a,**kw):
        if pending:
            assert alive()==score_expected()
            assert inputs[-1]() is not None
            visits.append("score")
        return classify(*a,**kw)
    def grad(**kw):
        assert pending and alive()==score_expected()
        x=inputs[-1](); e=expanded[-1]()
        assert x is not None and e is not None
        assert kw["expanded_input_history"].untyped_storage().data_ptr()==e.untyped_storage().data_ptr()
        del x,e
        mask=kw["refractory_mask"]
        masks.append(None if mask is None else weakref.ref(mask))
        result=grads(**kw)
        assert alive()==score_expected()
        assert inputs[-1]() is not None and expanded[-1]() is not None
        visits.append("eligibility")
        return result
    def after_eligibility():
        assert alive()==post_expected()
        if mode in MODES:
            # One-copy CPU loader ownership may outlive the local name.
            if device.startswith("cuda"):
                assert (inputs[-1]() is None)==early
            if config==1:
                assert expanded[-1]() is None
            if masks[-1] is not None:
                assert masks[-1]() is not None
    def monitoring(self,*a,**kw):
        if pending:
            after_eligibility()
            visits.append("monitor")
        result=monitor(self,*a,**kw)
        if pending and fault=="monitoring" and len(refs)==2:
            raise RuntimeError("injected post-monitoring failure")
        return result
    def preupdate(*a,**kw):
        nonlocal pending
        assert pending
        after_eligibility()
        visits.append("preupdate")
        result=check(*a,**kw)
        pending=False
        return result
    with monkeypatch.context() as m:
        m.setattr(training,"run_snn",forward_observed)
        m.setattr(training,"check_activity",activity)
        m.setattr(training,"classification_window",score)
        m.setattr(training,"grads_batch",grad)
        m.setattr(training,"check_update_inputs",preupdate)
        m.setattr(training.ClassificationMetrics,"update",monitoring)
        if baseline:
            # Compile at invocation, after exercise installs its inner observers.
            # Compiling here would snapshot the outer-only namespace and bypass
            # the replay helper's forward, gradient and fault instrumentation.
            def reference_train(*a,**kw):
                fn=pinned_train()
                namespace=fn.__wrapped__.__globals__
                for name in ("run_snn","grads_batch","check_update_inputs",
                             "compute_classification_accuracy","DataLoader"):
                    assert namespace[name] is getattr(training,name)
                return fn(*a,**kw)
            m.setattr(training,"train",reference_train)
        value=exercise(device,dtype,mode,route,config,False,monkeypatch,
                       fault=fault,early_release=early)
    assert visits.count("forward")==len(refs)==(2 if fault else 4)
    if fault is None:
        assert visits.count("activity")==visits.count("score")==visits.count("preupdate")==4
        assert visits.count("eligibility")== (4 if mode in MODES else 0)
        assert visits.count("monitor")== (4 if config==1 or route!="ordinary" else 0)
        assert all(r() is None for group in refs for r in group)
        assert all(r is None or r() is None for r in masks)
    return value,visits


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("config",[0,1])
def test_m4b_native_exact_and_lifetimes(device,dtype,mode,config,monkeypatch):
    assert arm(device,dtype,mode,"ordinary",config,True,monkeypatch)==arm(
        device,dtype,mode,"ordinary",config,False,monkeypatch)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode,route",[("bellec","debug"),("frenkel","extended"),
                                      ("bptt_linear","ordinary"),("bptt_exponential","ordinary")])
def test_m4b_excluded_routes(device,mode,route,monkeypatch):
    assert arm(device,torch.float32,mode,route,1,True,monkeypatch)==arm(
        device,torch.float32,mode,route,1,False,monkeypatch)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("fault",["activity","handoff","gradient","monitoring","preupdate","postupdate"])
def test_m4b_rejected_second_batch(device,mode,fault,monkeypatch):
    assert arm(device,torch.float32,mode,"ordinary",1,True,monkeypatch,fault)==arm(
        device,torch.float32,mode,"ordinary",1,False,monkeypatch,fault)
