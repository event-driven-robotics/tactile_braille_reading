"""D25/D27: precision defaults and fail-closed actual training/evaluation."""
import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts import braille_reading_rsnn as cli
from utils import nni_braille_reading_rsnn as nni
from utils import train_snn as training, validate_snn as validation
from utils.neuron_models import feedforward_layer, recurrent_layer, quantize_weight
from utils.rsnn_integrity import (require_precision, record_failure, temporal_sum,
                                  probability_softmax, POLICY)
from utils.snn import run_snn, compute_winning_neuron
from utils.classification_metrics import ClassificationMetrics
from scripts.tests.test_rsnn_rng_contract import training_fixture, ForbiddenTest, layers_for

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]
MODES = ["bptt_linear", "bptt_exponential", "bellec", "frenkel"]


@pytest.fixture
def local_loaders(monkeypatch):
    def loader(*a, **kw):
        kw.update(num_workers=0, pin_memory=False)
        return DataLoader(*a, **kw)
    monkeypatch.setattr(training, "DataLoader", loader)
    monkeypatch.setattr(validation, "DataLoader", loader)
    return loader


def test_fp32_default_and_explicit_fp64():
    for parser in (cli.parse_arguments, nni.parse_arguments):
        assert parser([])["dtype"] == "float32"
        assert parser(["--dtype", "float64"])["dtype"] == "float64"
        with pytest.raises(SystemExit):
            parser(["--dtype", "float16"])
    assert require_precision({}, training=True) == torch.float32
    kw = dict(nb_inputs=2, nb_neurons=2, batch_size=1, fwd_weight_scale=.5,
              alpha=0., beta=.5, device=torch.device("cpu"))
    for cls in (feedforward_layer, recurrent_layer):
        extra = {"rec_weight_scale": .1} if cls is recurrent_layer else {}
        assert cls(**kw, **extra).ff_weights.dtype == torch.float32
        assert cls(**kw, **extra, dtype=torch.float64).ff_weights.dtype == torch.float64


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_narrow_training_rejected_before_forward(device, mode, dtype, local_loaders, monkeypatch):
    p,ds,va = training_fixture(mode,device,0.,"expected_accuracy",0)
    p["dtype_torch"] = dtype
    def forbidden(*a,**kw):
        pytest.fail("Unsupported precision reached forward")
    monkeypatch.setattr(training, "run_snn", forbidden)
    with pytest.raises(ValueError,match="Unsupported training dtype"):
        training.build_and_train(p,ds,ForbiddenTest(),ds_validation=va)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
@pytest.mark.parametrize("eprop", [False,True])
def test_real_forward_master_dtype_and_binary_nan_guard(device,dtype,eprop):
    layers = layers_for(device,dtype,0.,eprop)
    p = dict(nb_input_copies=1,data_steps=4,lower_bound=-1.,quantize_weights=1,
             eprop=eprop,beta_mem=.5,dtype_torch=dtype,device=device)
    x = torch.ones((2,4,2),dtype=dtype,device=device)
    with torch.no_grad():
        out,recs = run_snn(x,layers,p)
        assert out.dtype == dtype and all(t.dtype==dtype for t in recs)
        with pytest.raises(ValueError,match="dtype"):
            run_snn(x.to(torch.float64 if dtype==torch.float32 else torch.float32),layers,
                    dict(p,dtype_torch=torch.float64 if dtype==torch.float32 else torch.float32))
        # Binary quantization can turn NaN into a finite code; the master must
        # be rejected before quantization, even if it is frozen/masked.
        assert not layers[0].rec_weights.requires_grad
        layers[0].rec_weights[0,0] = float("nan")
        assert torch.isfinite(quantize_weight(layers[0].rec_weights,1)).all()
        with pytest.raises(FloatingPointError,match="recurrent master"):
            run_snn(x,layers,p)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["ff","rec"])
def test_negative_overflow_cannot_be_hidden_by_clamp(device,kind):
    kw=dict(nb_inputs=2,nb_neurons=2,batch_size=1,fwd_weight_scale=.5,
            alpha=0.,beta=1.,device=torch.device(device),dtype=torch.float32,
            eprop=True,spike_threshold=1.,soft_reset=True)
    layer = recurrent_layer(**kw,rec_weight_scale=.1) if kind=="rec" else feedforward_layer(**kw)
    # First finite negative state, then finite addition overflows. A lower
    # clamp at -max would turn -inf into a finite value.
    if kind=="rec":
        with torch.no_grad(): layer.rec_weights.zero_()
    # With beta>1, the leak overflows *before* clamp at the second step.
    layer.beta=2.
    x=torch.full((1,2,2),-torch.finfo(torch.float32).max,device=device,dtype=torch.float32)
    with pytest.raises(FloatingPointError,match="pre-clamp"):
        layer.compute_activity(x,2,lower_bound=-torch.finfo(torch.float32).max)


@pytest.mark.parametrize("device", DEVICES)
def test_wide_temporal_reductions_and_stable_probabilities(device):
    a = torch.zeros((1,3700,2),dtype=torch.float16,device=device)
    a[0,:2048,0]=1; a[0,:2049,1]=1
    counts, winner = compute_winning_neuron(a,{"random_tie_breaking":False})
    assert counts.dtype==torch.float32
    assert counts.tolist()==[[2048.,2049.]] and winner.tolist()==[1]
    assert temporal_sum(a.to(torch.int16)).dtype==torch.int64
    l1,l2=training.hidden_spike_regularizers(a)
    assert l1.item()==2048.5
    assert l2.item()==(2048**2+2049**2)/2 or l2.item()==float(np.float32((2048**2+2049**2)/2))
    voltage=torch.tensor([[[1000.,999.,-1000.]]],dtype=torch.float16,device=device).expand(1,3700,3)
    probs=probability_softmax(voltage)
    expected=np.array([1.,np.exp(-1.),0.]); expected/=expected.sum()
    assert probs.dtype==torch.float32
    np.testing.assert_allclose(probs[0,0].cpu().numpy(),expected,rtol=2e-6,atol=2e-7)
    np.testing.assert_allclose(temporal_sum(probs)[0].cpu().numpy(),expected*3700,rtol=2e-6,atol=2e-5)
    collector=ClassificationMetrics(eprop=True)
    collector.update(temporal_sum(probs),torch.zeros(1,device=device,dtype=torch.long),a)
    summary=collector.summarize()
    assert np.isnan(summary["output_silent_fraction"])
    assert np.isnan(summary["accuracy_expected_per_class"][1:]).all()
    assert np.isfinite(summary["loss_classification"])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("metric", ["legacy_accuracy","expected_accuracy"])
@pytest.mark.parametrize("diagnostics", [False,True])
@pytest.mark.parametrize("eprop", [False,True])
@pytest.mark.parametrize("fault", ["clean","exception","nonfinite_readout","nonfinite_hidden",
                                  "nonfinite_input","missing_history","short_batch","invalid_target","empty","truncated_loader"])
def test_evaluation_never_returns_partial_accuracy(device,metric,diagnostics,eprop,fault,local_loaders,monkeypatch):
    x=torch.ones((5,4,2),dtype=torch.float32)
    y=torch.zeros(5,dtype=torch.long)
    if fault=="nonfinite_input": x[2,0,0]=float("nan")
    if fault=="invalid_target": y[2]=2
    if fault=="empty": x=x[:0];y=y[:0]
    ds=TensorDataset(x,y)
    calls=0
    def forward(inputs,layers,params):
        nonlocal calls
        calls+=1
        o=torch.zeros_like(inputs); o[:,:,0]=1.
        h=torch.zeros_like(inputs)
        r=[h.clone(),h.clone(),o.clone()]
        if calls==2:
            if fault=="exception": raise RuntimeError("Injected forward exception")
            if fault=="nonfinite_readout": o[0,0,0]=float("nan")
            if fault=="nonfinite_hidden": r[0][0,0,0]=float("inf")
            if fault=="missing_history": r=r[:2]
            if fault=="short_batch": o=o[:1];r=[v[:1] for v in r]
        return o,r
    monkeypatch.setattr(validation,"run_snn",forward)
    if fault=="truncated_loader":
        monkeypatch.setattr(validation,"DataLoader",lambda *a,**kw:list(local_loaders(*a,**kw))[:1])
    p=dict(device=device,batch_size=2,eprop=eprop,random_tie_breaking=False,
           evaluation_metric=metric,strict_training=False,dtype_torch=torch.float32)
    diag={} if diagnostics else None
    if fault=="clean":
        acc,t,pred=validation.compute_classification_accuracy(ds,[],p,diagnostics=diag)
        assert acc==1. and sum(map(len,t))==sum(map(len,pred))==5
    else:
        with pytest.raises((ValueError,RuntimeError,FloatingPointError)):
            validation.compute_classification_accuracy(ds,[],p,diagnostics=diag)
        assert diag is None or not diag


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("fault",["clean","missing_history","nonfinite_syn","truncated_loader"])
def test_trace_recording_fails_closed(device,fault,local_loaders,monkeypatch):
    ds=TensorDataset(torch.ones((5,4,2),dtype=torch.float32),torch.zeros(5,dtype=torch.long))
    def forward(inputs,layers,params):
        o=torch.zeros_like(inputs)
        recs=[o.clone() for _ in range(5)]
        if fault=="missing_history": recs=recs[:3]
        if fault=="nonfinite_syn": recs[4][0,0,0]=float("nan")
        return o,recs
    monkeypatch.setattr(validation,"run_snn",forward)
    if fault=="truncated_loader":
        monkeypatch.setattr(validation,"DataLoader",lambda *a,**kw:list(local_loaders(*a,**kw))[:1])
    p=dict(device=device,batch_size=2,eprop=False,random_tie_breaking=False,dtype_torch=torch.float32)
    if fault=="clean":
        r=validation.get_network_activity(ds,[],p)
        assert len(r)==6 and all(sum(len(v) for v in s)==5 for s in r)
    else:
        with pytest.raises((RuntimeError,ValueError,FloatingPointError)):
            validation.get_network_activity(ds,[],p)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fault", ["clean","input","frozen_master","activity","gradient",
                                  "missing_gradient","post_master","optimizer_state","missing_state","incomplete_epoch","loss","scores"])
def test_actual_training_rejects_numerical_failure(device,mode,fault,local_loaders,monkeypatch):
    p,ds,va=training_fixture(mode,device,0.,"expected_accuracy",0)
    p.update(epochs=1,strict_training=False,quantize_weights=1,lower_bound=-.5)
    # Run actual builder and train. Faults at precisely named boundaries.
    p["train_rec_rec"]=False
    orig_train=training.train; orig_forward=training.run_snn
    orig_check=training.check_update_inputs; orig_step=torch.optim.Adamax.step
    epoch_records=[]; seen=[]
    def train(params,dataset,layers,*a,**kw):
        seen[:]=layers
        if fault=="frozen_master":
            with torch.no_grad(): layers[0].rec_weights[0,0]=float("nan")
        return orig_train(params,dataset,layers,*a,**kw)
    def forward(*a,**kw):
        out,recs=orig_forward(*a,**kw)
        if fault=="activity":
            recs[0]=recs[0].detach().clone()
            recs[0][0,0,0]=float("inf")
        return out,recs
    def check(loss,scores,named,opt):
        if fault=="loss": loss=torch.full_like(loss,float("inf"))
        if fault=="scores": scores=torch.full_like(scores,float("nan"))
        if fault in ("gradient","missing_gradient"):
            w=next(w for _,w in named if w.requires_grad)
            if fault=="gradient": w.grad[0,0]=float("nan")
            else: w.grad=None
        return orig_check(loss,scores,named,opt)
    def step(opt,*a,**kw):
        result=orig_step(opt,*a,**kw)
        if fault=="post_master":
            with torch.no_grad(): seen[0].rec_weights[0,0]=float("inf")
        if fault in ("optimizer_state","missing_state"):
            w=opt.param_groups[0]["params"][0]
            if fault=="optimizer_state": opt.state[w]["exp_inf"][0,0]=float("nan")
            else: del opt.state[w]["exp_avg"]
        return result
    monkeypatch.setattr(training,"train",train)
    monkeypatch.setattr(training,"run_snn",forward)
    monkeypatch.setattr(training,"check_update_inputs",check)
    monkeypatch.setattr(torch.optim.Adamax,"step",step)
    if fault=="input":
        ds.tensors[0][:,0,0]=float("nan")
    if fault=="incomplete_epoch":
        monkeypatch.setattr(training,"DataLoader",lambda *a,**kw:list(local_loaders(*a,**kw))[:1])
    def execute():
        return training.build_and_train(p,ds,ForbiddenTest(),ds_validation=va,
                                         metric_history={},epoch_callback=epoch_records.append)
    if fault=="clean":
        result=execute()
        assert len(result[0])==len(epoch_records)==1 and np.isfinite(result[0]).all()
        assert p["numerical_integrity_policy"]==POLICY
    else:
        with pytest.raises((FloatingPointError,RuntimeError,ValueError)):
            execute()
        assert not epoch_records


def test_failure_manifest_and_autocast_gate(tmp_path):
    with torch.autocast("cpu",dtype=torch.bfloat16):
        with pytest.raises(ValueError,match="Autocast"):
            require_precision({"dtype_torch":torch.float32},training=True)
    record_failure(tmp_path,0,"training",FloatingPointError("bad master"))
    status=json.loads((tmp_path/"failed_rep_0.json").read_text())
    assert status==dict(status="FAILED",repetition=0,stage="training",
                        error_type="FloatingPointError",error="bad master")
    with pytest.raises(FileExistsError):
        record_failure(tmp_path,0,"training",ValueError("overwrite"))


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("metric",["legacy_accuracy","expected_accuracy"])
def test_finite_activity_with_overflowing_scores_is_rejected(device,metric,local_loaders,monkeypatch):
    x=torch.ones((2,4,2),dtype=torch.float32); y=torch.zeros(2,dtype=torch.long)
    def forward(inputs,layers,params):
        o=torch.full_like(inputs,torch.finfo(torch.float32).max)
        h=torch.zeros_like(inputs)
        return o,[h,h,o]
    monkeypatch.setattr(validation,"run_snn",forward)
    with pytest.raises(FloatingPointError,match="scores"):
        validation.compute_classification_accuracy(TensorDataset(x,y),[],
            dict(device=device,batch_size=2,eprop=False,random_tie_breaking=False,
                 evaluation_metric=metric,dtype_torch=torch.float32))


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("metric",["legacy_accuracy","expected_accuracy"])
@pytest.mark.parametrize("eprop",[False,True])
def test_actual_evaluation_rejects_nonfinite_frozen_master(device,metric,eprop,local_loaders):
    layers=layers_for(device,torch.float32,0.,eprop)
    p=dict(device=device,batch_size=2,nb_input_copies=1,data_steps=4,lower_bound=-1.,
           eprop=eprop,beta_mem=.5,quantize_weights=1,random_tie_breaking=False,
           evaluation_metric=metric,strict_training=False,dtype_torch=torch.float32)
    ds=TensorDataset(torch.ones((3,4,2),dtype=torch.float32),torch.zeros(3,dtype=torch.long))
    acc,t,pred=validation.compute_classification_accuracy(ds,layers,p)
    assert np.isfinite(acc) and sum(map(len,t))==3
    with torch.no_grad(): layers[0].rec_weights[0,0]=float("nan")
    with pytest.raises(FloatingPointError,match="recurrent master"):
        validation.compute_classification_accuracy(ds,layers,p)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
def test_native_narrow_model_inference_not_certified(device,dtype):
    layers=layers_for(device,dtype,0.,False)
    x=torch.zeros((1,4,2),dtype=dtype,device=device)
    p=dict(nb_input_copies=1,data_steps=4,lower_bound=None,eprop=False,quantize_weights=1)
    with torch.no_grad(),pytest.raises(ValueError,match="Unsupported inference dtype"):
        run_snn(x,layers,p)
