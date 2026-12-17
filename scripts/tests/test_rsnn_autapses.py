"""D32: optional autapses, local eligibility, and topology provenance.

The scalar forward/explicit finite-sum oracle does not call production
eligibility helpers. Autapses are one-step delayed and use the forward
quantized weight (not the floating master) in the local state Jacobian.
"""
import copy
import json

import numpy as np
import pytest
import torch

from scripts import braille_reading_rsnn as cli
from utils import nni_braille_reading_rsnn as nni
from utils import train_snn as training
from utils.neuron_models import recurrent_layer, quantize_weight
from utils.rsnn_checkpoint import (
    capture_model, save_model_checkpoint, load_model_checkpoint, restore_model,
    apply_checkpoint, ModelCheckpoint, LEGACY_FORMAT, LEGACY_CONTRACT, _validate,
)
from utils.rsnn_connectivity import connectivity, save_connectivity, load_active_connectivity
from utils.weight_telemetry import WeightTelemetry
from scripts.tests.test_corrected_eprop import make_case
from scripts.tests.test_rsnn_checkpoint import case, forward, equal_records, DEVICES, MODES


@pytest.mark.parametrize("entrypoint",[cli,nni])
def test_cli_default_and_explicit_autapses(entrypoint):
    assert entrypoint.parse_arguments([])["allow_autapses"] is False
    enabled=entrypoint.parse_arguments(["--allow-autapses"])
    disabled=entrypoint.parse_arguments(["--no-allow-autapses"])
    assert enabled["allow_autapses"] is True
    assert disabled["allow_autapses"] is False
    for p in (enabled,disabled):
        assert "allow_autapses" in p["_explicit_cli_dests"]


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("linear",[False,True])
@pytest.mark.parametrize("bits",[None,1,8])
@pytest.mark.parametrize("enabled",[False,True])
@pytest.mark.parametrize("sign",[-1.,1.])
def test_single_neuron_delayed_self_feedback_bptt(device,linear,bits,enabled,sign):
    layer=recurrent_layer(nb_inputs=1,nb_neurons=1,batch_size=1,
        fwd_weight_scale=.5,rec_weight_scale=.5,alpha=0.,beta=.5,
        device=torch.device(device),dtype=torch.float64,weight_variance=0.,
        gamma=2.,spike_threshold=.5,soft_reset=False,linear_decay=linear,
        allow_autapses=enabled)
    with torch.no_grad():
        layer.rec_weights.fill_(sign)
    layer.rec_weights.requires_grad_(True)
    drive=torch.tensor([[[1.],[0.]]],device=device,dtype=torch.float64)
    spikes,voltage=layer.compute_activity(drive,2,rec_weights=quantize_weight(layer.rec_weights,bits))
    assert voltage[0,0,0].item()==1.
    assert spikes[0,0,0].item()==1.
    assert voltage[0,1,0].item()==(sign if enabled else 0.)
    assert spikes[0,1,0].item()==float(enabled and sign>0)
    voltage[0,1,0].backward()
    assert layer.rec_weights.grad.item()==float(enabled)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("mode",["bellec","frenkel"])
@pytest.mark.parametrize("soft",[False,True])
@pytest.mark.parametrize("lower",[None,-.5])
@pytest.mark.parametrize("bits",[None,1,2])
@pytest.mark.parametrize("K",[None,3])
def test_autaptic_local_gradient_against_finite_sum(device,dtype,mode,soft,lower,bits,K,monkeypatch):
    noisy=bits is not None
    masters,args,expected=make_case(device,dtype,mode,soft,lower,noisy,bits,K,monkeypatch,
                                     allow_autapses=True)
    training.grads_batch(**args)
    rtol,atol=(3e-5,3e-6) if dtype==torch.float32 else (1e-10,1e-12)
    for actual,reference in zip(masters,expected):
        assert actual.grad is not None and actual.grad.grad_fn is None
        np.testing.assert_allclose(actual.grad.cpu().numpy(),reference,rtol=rtol,atol=atol)
    assert training.eprop_eligibility_variant(args["params"])==mode+"_extended_autaptic_local_jacobian"


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",["bellec","frenkel"])
@pytest.mark.parametrize("frozen",[False,True])
def test_autaptic_gradients_nonzero_and_frozen_feedback(device,mode,frozen,monkeypatch):
    # A controlled direct history, with nonzero surrogate and emitted
    # previous spikes. The exact finite-sum oracle above also checks
    # mixed histories, reset, clamp and refractory behavior.
    dtype=torch.float64
    masters,args,expected=make_case(device,dtype,mode,True,None,True,2,None,monkeypatch,
                                     allow_autapses=True,autaptic_signs=(1.,1.))
    if frozen:
        masters[1].requires_grad_(False)
    training.grads_batch(**args)
    for i,(w,reference) in enumerate(zip(masters,expected)):
        if i==1 and frozen:
            assert w.grad is None
        else:
            np.testing.assert_allclose(w.grad.cpu().numpy(),reference,rtol=1e-10,atol=1e-12)
    # A one-neuron hand calculation isolates the diagonal eligibility even
    # if the mixed-history fixture happened to have cancelling gradients.
    x=torch.ones((3,1,1),device=device,dtype=dtype)
    v=x.clone()*.75
    z=x.clone()
    wi=torch.ones((1,1),device=device,dtype=dtype,requires_grad=True)
    wr=torch.full((1,1),.5,device=device,dtype=dtype,requires_grad=not frozen)
    wo=torch.tensor([[1.],[-1.]],device=device,dtype=dtype,requires_grad=True)
    yo=x.new_tensor([[[.75,.25]]]*3)
    yt=x.new_tensor([[0.,1.]])
    params=dict(eprop_mode=mode,allow_autapses=True,soft_reset=True,
                beta_mem_rec=.5,beta_mem=.5,gamma=2.,delayed_output=None)
    training.grads_batch(x,yo,yt,1.,v,z,wi,wr,wo,params)
    psi=.225 if mode=="bellec" else 1.5
    jac=.5+.5*psi
    inst=[0.,psi,psi*(jac+1.)]
    if mode=="bellec":
        inst=[inst[0],inst[1],inst[2]+.5*inst[1]]
    if frozen:
        assert wr.grad is None
    else:
        assert wr.grad.item()==pytest.approx(1.5*sum(inst),rel=1e-12)
        assert wr.grad.item()>0
    assert wi.grad is not None and wi.grad.item()>0


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("bits",[None,1,8])
def test_topology_checkpoint_and_active_export(tmp_path,device,mode,bits):
    p,layers,x=case(mode,torch.float32,bits,device)
    p["allow_autapses"]=True
    layers[0].allow_autapses=True
    with torch.no_grad():
        layers[0].rec_weights.diagonal().fill_(.75)
    cp=capture_model(layers,p,2)
    assert cp.metadata["config"]["allow_autapses"] is True
    model=tmp_path/"model.pt"
    save_model_checkpoint(model,cp)
    loaded=load_model_checkpoint(model)
    clone=training.copy_layers(layers)
    restored=restore_model(loaded,p)
    assert clone[0].allow_autapses is restored[0].allow_autapses is True
    equal_records(forward(x,layers,p),forward(x,restored,p))
    equal_records(forward(x,layers,p),forward(x,clone,p))
    with pytest.raises(ValueError,match="autapse"):
        forward(x,layers,dict(p,allow_autapses=False))
    with pytest.raises(ValueError,match="allow_autapses"):
        restore_model(loaded,dict(p,allow_autapses=False))
    with pytest.raises(ValueError,match="allow_autapses"):
        apply_checkpoint(layers,loaded,dict(p,allow_autapses=False))
    monitor=WeightTelemetry(layers,bits)
    assert monitor.measure(layers)["weight_recurrent_active_eligible_entries"]==16
    with torch.no_grad():
        layers[0].rec_weights[0,0]=-1.
    change=monitor.measure(layers)
    assert change["weight_recurrent_active_master_mean_abs_change"]>0
    assert change["weight_recurrent_active_effective_changed_fraction"]==1/16
    path=tmp_path/"connectivity.npz"
    save_connectivity(path,layers,p,2)
    active,masks,meta=load_active_connectivity(path)
    assert meta["allow_autapses"] is True
    assert masks["rec_rec_weights"].all()
    np.testing.assert_array_equal(active["rec_rec_weights"],connectivity(layers,bits)["quantized_rec_rec_weights"])
    with pytest.raises(ValueError,match="autapse"):
        save_connectivity(tmp_path/"bad.npz",layers,dict(p,allow_autapses=False),2)


def test_legacy_checkpoint_is_disabled_only(tmp_path):
    p,layers,x=case()
    cp=capture_model(layers,p,1)
    meta=copy.deepcopy(cp.metadata)
    meta.update(format=LEGACY_FORMAT,scientific_contract=LEGACY_CONTRACT)
    meta["config"].pop("allow_autapses")
    old=_validate(ModelCheckpoint(meta,cp.weights))
    path=tmp_path/"legacy.pt"
    save_model_checkpoint(path,old)
    loaded=load_model_checkpoint(path)
    assert loaded.metadata==meta
    restored=restore_model(loaded,p)
    assert restored[0].allow_autapses is False
    equal_records(forward(x,layers,p),forward(x,restored,p))
    with pytest.raises(ValueError,match="allow_autapses"):
        restore_model(loaded,dict(p,allow_autapses=True))
    bad=copy.deepcopy(meta)
    bad["config"]["allow_autapses"]=True
    with pytest.raises(ValueError):
        _validate(ModelCheckpoint(bad,cp.weights))
