"""P5d: history contract and isolated nonfinite synaptic integrity tests."""
from contextlib import nullcontext

import pytest
import torch

from utils.neuron_models import feedforward_layer, recurrent_layer

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
LAYERS = [feedforward_layer, recurrent_layer]


def build(cls, device, dtype, alpha, *, eprop=False, linear=False):
    kw = dict(nb_inputs=2, nb_neurons=2, batch_size=3, fwd_weight_scale=1.,
              alpha=alpha, beta=.5, weight_variance=0., eprop=eprop,
              linear_decay=linear, device=torch.device(device), dtype=dtype,
              ref_per=2, gamma=15., spike_threshold=1., soft_reset=True)
    if cls is recurrent_layer:
        kw.update(rec_weight_scale=.02, allow_autapses=True)
    layer = cls(**kw)
    if cls is recurrent_layer:
        with torch.no_grad():
            layer.rec_weights.copy_(torch.tensor([[.25,-.5],[.125,.25]],
                                                 dtype=dtype,device=device))
    if cls is recurrent_layer and not eprop:
        # Direct layer construction does not enable training gradients.
        layer.rec_weights.requires_grad_(True)
    return layer


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", LAYERS)
@pytest.mark.parametrize("alpha", [0., .5])
@pytest.mark.parametrize("mode", ["bptt_exp", "bptt_linear", "eprop"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_optional_history_preserves_forward_and_backward(device, cls, alpha, mode, dtype, monkeypatch):
    layer = build(cls, device, dtype, alpha, eprop=mode=="eprop", linear=mode=="bptt_linear")
    # Two active rows of three allocated; odd length; unused trailing input
    # is intentionally nonfinite, and must not be checked by the direct helper.
    source = torch.tensor([[[1.5,-.5],[.25,1.5],[-.25,.25],[2.,-1.],[.5,.25],[float("nan"),0.]],
                           [[.5,1.5],[.5,-.25],[1.5,1.5],[-.25,1.],[.25,0.],[0.,float("inf")]]],
                          dtype=dtype,device=device)
    original_stack = torch.stack
    full_stacks=[]
    def record_stack(values,*args,**kw):
        if len(values)==5 and all(v.shape==(2,2) and v.dtype==dtype for v in values):
            full_stacks.append(1)
        return original_stack(values,*args,**kw)
    monkeypatch.setattr(torch,"stack",record_stack)
    records=[]
    for requested in (True,False):
        x=source.clone().requires_grad_(mode!="eprop")
        full_stacks.clear()
        with torch.no_grad() if mode=="eprop" else nullcontext():
            result=layer.compute_activity(x,5,lower_bound=-.5,return_syn=requested)
        assert len(result)==(3 if requested else 2)
        assert len(full_stacks)==(3 if requested else 2)
        z,v=result[:2]
        if requested:
            syn=x.new_zeros((2,2))
            prev=x.new_zeros((2,2))
            expected=[]
            for t in range(5):
                drive=x[:,t]
                if cls is recurrent_layer:
                    drive=drive+torch.einsum("ab,bc->ac",(prev,layer.rec_weights.t()))
                syn=alpha*syn+drive if alpha>0 else drive
                expected.append(syn)
                prev=z[:,t]
            assert torch.equal(result[2],original_stack(expected,dim=1))
        grads=[]
        if mode!="eprop":
            targets=(x,layer.rec_weights) if cls is recurrent_layer else (x,)
            grads=torch.autograd.grad(v.sum()+z.sum(),targets)
        records.append((z.detach().clone(),v.detach().clone(),
                        layer.refractory_rec.clone(),layer.ref_per_tensor.clone(),
                        [g.detach().clone() for g in grads]))
    for a,b in zip(records[0][:4],records[1][:4]):
        assert torch.equal(a,b)
    for a,b in zip(records[0][4],records[1][4]):
        assert torch.equal(a,b)
    assert all(torch.isfinite(g).all() for g in records[1][4])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", LAYERS)
@pytest.mark.parametrize("alpha", [0., .5])
@pytest.mark.parametrize("requested", [False,True])
@pytest.mark.parametrize("fault", [float("nan"),float("inf"),-float("inf")])
def test_nonfinite_synaptic_drive_rejected(device, cls, alpha, requested, fault, monkeypatch):
    layer=build(cls,device,torch.float32,alpha,eprop=True)
    x=torch.zeros((2,5,2),device=device)
    x[0,2,0]=fault
    # Normal production check: raw-drive failure retains priority.
    with pytest.raises(FloatingPointError,match="Non-finite pre-clamp, threshold difference or reset state"):
        layer.compute_activity(x,5,lower_bound=-.5,return_syn=requested)

    # Deliberately neutralize ONLY the three-scalar raw/threshold/reset
    # check, in the test. Actual nonfinite synaptic values remain untouched.
    # This proves the independent synaptic check is not accidentally gone
    # (otherwise the ordinary raw-drive check would hide that defect).
    original_stack=torch.stack
    count=[]
    def force_raw_flags(values,*args,**kwargs):
        if len(values)==3 and all(t.ndim==0 and t.dtype==torch.bool for t in values):
            count.append(1)
            return original_stack([torch.ones_like(t) for t in values],*args,**kwargs)
        return original_stack(values,*args,**kwargs)
    monkeypatch.setattr(torch,"stack",force_raw_flags)
    with pytest.raises(FloatingPointError,match="neuron dynamics: non-finite synaptic history"):
        layer.compute_activity(x,5,lower_bound=-.5,return_syn=requested)
    assert len(count)==5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", LAYERS)
@pytest.mark.parametrize("requested", [False,True])
def test_empty_timestep_helper_still_rejected(device,cls,requested):
    layer=build(cls,device,torch.float32,0.)
    with pytest.raises(RuntimeError,match="stack"):
        layer.compute_activity(torch.zeros((2,0,2),device=device),0,return_syn=requested)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode,cls", [("bptt_exponential",recurrent_layer),
                                     ("bptt_exponential",feedforward_layer),
                                     ("frenkel",recurrent_layer)])
@pytest.mark.parametrize("requested", [False,True])
def test_native_training_fault_aborts_before_optimizer(device,mode,cls,requested,monkeypatch):
    from torch.utils.data import DataLoader
    from scripts.tests.test_rsnn_rng_contract import training_fixture, ForbiddenTest
    from utils import train_snn as training
    from utils import validate_snn as validation
    p,ds,va=training_fixture(mode,device,0.,"expected_accuracy",0)
    p.update(epochs=1,return_extended_recs=requested,validation=True)
    def loader(*a,**kw):
        kw.update(num_workers=0,pin_memory=False)
        return DataLoader(*a,**kw)
    monkeypatch.setattr(training,"DataLoader",loader)
    monkeypatch.setattr(validation,"DataLoader",loader)
    original=cls.compute_activity
    injected=[]
    def corrupt(layer,input_activity,*a,**kw):
        assert kw["return_syn"]==requested
        # The projection has already passed run_snn's finite check.
        drive=input_activity.clone()
        with torch.no_grad():
            drive[0,2,0]=float("nan")
        injected.append(True)
        return original(layer,drive,*a,**kw)
    monkeypatch.setattr(cls,"compute_activity",corrupt)
    def forbidden_step(*args,**kwargs):
        pytest.fail("Optimizer called after a nonfinite synaptic drive")
    monkeypatch.setattr(torch.optim.Adamax,"step",forbidden_step)
    with pytest.raises(FloatingPointError,match="Non-finite pre-clamp, threshold difference or reset state"):
        training.build_and_train(params=p,ds_train=ds,ds_test=ForbiddenTest(),
                                 ds_validation=va,metric_history={})
    assert injected==[True]
