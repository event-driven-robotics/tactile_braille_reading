"""P5e.2 independent input ordering, native batch identity and lifetime tests."""
import weakref

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils import snn, train_snn as training, validate_snn as validation
from scripts.tests.test_rsnn_rng_contract import training_fixture, ForbiddenTest
from scripts.tests.test_rsnn_p5e1_weight_reuse import make_forward

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
COPIES = [1,2,4,8]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
@pytest.mark.parametrize("copies", COPIES)
def test_expanded_input_order_and_alias(device,dtype,copies):
    x=torch.arange(60,device=device,dtype=dtype).reshape(2,3,10)[:,:,::2]
    assert not x.is_contiguous()
    expanded=snn.expand_input_copies(x,copies)
    expected=torch.cat([x]*copies,dim=-1)
    assert torch.equal(expanded,expected)
    assert expanded.dtype==x.dtype and expanded.device==x.device
    assert (expanded is x)==(copies==1)
    assert expanded.shape==(2,3,5*copies)
    if copies>1:
        assert expanded.is_contiguous()
        assert expanded.untyped_storage().data_ptr()!=x.untyped_storage().data_ptr()
    else:
        assert expanded.stride()==x.stride()
    with pytest.raises(ValueError,match="nb_input_copies"):
        snn.expand_input_copies(x,0)


def local_loaders(monkeypatch):
    def loader(*a,**kw):
        kw.update(num_workers=0,pin_memory=False)
        return DataLoader(*a,**kw)
    monkeypatch.setattr(training,"DataLoader",loader)
    monkeypatch.setattr(validation,"DataLoader",loader)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
@pytest.mark.parametrize("mode", ["bellec","frenkel"])
@pytest.mark.parametrize("copies", COPIES)
def test_native_same_forward_expansion_and_release(device,dtype,mode,copies,monkeypatch):
    p,ds,va=training_fixture(mode,device,10.,"expected_accuracy",0)
    p.update(epochs=1,nb_input_copies=copies,dtype_torch=dtype,
             allow_autapses=copies in (2,8),return_extended_recs=copies==4,
             delayed_output=4 if copies==8 else None,
             quantize_weights=None if copies==1 else (1 if copies==4 else 8))
    if copies==2:
        p["train_rec_rec"]=False
    if copies==4:
        p["train_out_ff"]=False
    if copies==8:
        p["train_rec_ff"]=False
    ds=TensorDataset(ds.tensors[0].to(dtype),ds.tensors[1])
    va=TensorDataset(va.tensors[0].to(dtype),va.tensors[1])
    local_loaders(monkeypatch)
    original_expand=snn.expand_input_copies
    original_forward=training.run_snn
    original_grad=training.grads_batch
    original_step=torch.optim.Adamax.step
    active={}
    steps=[]
    prior=[]
    def expand(x,count):
        assert active and not active.get("ref"), "Repeated native expansion"
        result=original_expand(x,count)
        assert count==copies
        assert torch.equal(result,torch.cat([x]*copies,dim=-1))
        assert (result is x)==(copies==1)
        active.update(ref=weakref.ref(result),ptr=result.data_ptr(),
                      shape=tuple(result.shape),stride=result.stride())
        return result
    def forward(*a,**kw):
        assert not active
        if copies>1:
            assert all(ref() is None for ref in prior)
        sink=kw["_eprop_input_sink"]
        assert sink==[]
        active.update(sink=sink,batch=len(kw["inputs"]),grad=False)
        with monkeypatch.context() as m:
            m.setattr(snn,"expand_input_copies",expand)
            out=original_forward(*a,**kw)
        assert len(sink)==1 and sink[0] is active["ref"]()
        return out
    def grad(**kw):
        assert active["sink"]==[] and not active["grad"]
        tile=active["ref"]()
        assert tile is not None
        x=kw["expanded_input_history"]
        assert x.data_ptr()==active["ptr"]
        assert tuple(x.shape)==(active["shape"][1],active["shape"][0],active["shape"][2])
        assert x.stride()==(active["stride"][1],active["stride"][0],active["stride"][2])
        assert torch.equal(x,tile.permute(1,0,2))
        assert kw["input_math_weights"].shape[-1]==2*copies
        original_grad(**kw)
        active["grad"]=True
    def step(opt,*a,**kw):
        assert active["grad"] and active["sink"]==[]
        if copies>1:
            assert active["ref"]() is None, "Tile survives into optimizer update"
        prior.append(active["ref"])
        steps.append(active["batch"])
        active.clear()
        return original_step(opt,*a,**kw)
    monkeypatch.setattr(training,"run_snn",forward)
    monkeypatch.setattr(training,"grads_batch",grad)
    monkeypatch.setattr(torch.optim.Adamax,"step",step)
    # If a second direct training-module expansion is reintroduced, catch it.
    if hasattr(training,"expand_input_copies"):
        monkeypatch.setattr(training,"expand_input_copies",expand)
    training.build_and_train(params=p,ds_train=ds,ds_test=ForbiddenTest(),
                             ds_validation=va,metric_history={})
    assert steps==[4,3] and not active
    if copies>1:
        assert all(ref() is None for ref in prior)


@pytest.mark.parametrize("device", DEVICES)
def test_input_handoff_guards(device):
    layers,p,x=make_forward(device,torch.float32,False)
    with pytest.raises(ValueError,match="without autograd"):
        snn.run_snn(x,layers,p,_eprop_input_sink=[])
    with torch.no_grad():
        with pytest.raises(ValueError,match="must be empty"):
            snn.run_snn(x,layers,p,_eprop_input_sink=[x])
        bad=x.clone()
        bad[0,0,0]=float("nan")
        sink=[]
        with pytest.raises(FloatingPointError):
            snn.run_snn(bad,layers,p,_eprop_input_sink=sink)
        assert sink==[]
        sink=[]
        out,recs=snn.run_snn(x,layers,p,_eprop_input_sink=sink)
        assert sink.pop() is x and len(recs)==5
    layers,p,x=make_forward(device,torch.float32,False,eprop=False)
    with torch.no_grad():
        with pytest.raises(ValueError,match="manual e-prop"):
            snn.run_snn(x,layers,p,_eprop_input_sink=[])


@pytest.mark.parametrize("device", DEVICES)
def test_missing_input_handoff_aborts_before_optimizer(device,monkeypatch):
    p,ds,va=training_fixture("frenkel",device,0.,"expected_accuracy",0)
    p.update(epochs=1,nb_input_copies=2)
    local_loaders(monkeypatch)
    original=training.run_snn
    def forward(*a,**kw):
        kw.pop("_eprop_input_sink")
        return original(*a,**kw)
    def step(*a,**kw):
        pytest.fail("Optimizer called without same-forward input")
    monkeypatch.setattr(training,"run_snn",forward)
    monkeypatch.setattr(torch.optim.Adamax,"step",step)
    with pytest.raises(RuntimeError,match="Expected one same-forward expanded input handoff"):
        training.build_and_train(params=p,ds_train=ds,ds_test=ForbiddenTest(),
                                 ds_validation=va,metric_history={})
