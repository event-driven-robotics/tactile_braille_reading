"""P5e.1: exact same-forward mathematical weights, fresh per native batch."""
import weakref

import pytest
import torch
from torch.utils.data import DataLoader

from utils import snn, train_snn as training, validate_snn as validation
from utils.neuron_models import feedforward_layer, recurrent_layer
from scripts.tests.test_rsnn_rng_contract import training_fixture, ForbiddenTest

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
BITS = [None, 1, 8, 64]


def masters(layers):
    return (layers[0].ff_weights, layers[0].rec_weights, layers[1].ff_weights)


def oracle(master, bits):
    """Independent scalar grid definition for finite FP32/64 masters."""
    if bits is None:
        return master.detach()
    def q(v):
        if bits == 1:
            return 1. if v >= 0 else -1.
        m = float((1 << (bits - 1)) - 1)
        return round(min(1., max(-1., v)) * m) / m
    vals = [q(v) for v in master.detach().cpu().reshape(-1).tolist()]
    return torch.tensor(vals, dtype=master.dtype, device=master.device).reshape_as(master)


def make_forward(device, dtype, autapses, eprop=True):
    common = dict(nb_neurons=2, batch_size=3, fwd_weight_scale=1.,
                  alpha=0., beta=.5, weight_variance=0., eprop=eprop,
                  device=torch.device(device), dtype=dtype, ref_per=2,
                  gamma=15., spike_threshold=.5)
    layers = [recurrent_layer(nb_inputs=2, rec_weight_scale=.02,
                              allow_autapses=autapses, **common),
              feedforward_layer(nb_inputs=2, **common)]
    p = dict(eprop=eprop, allow_autapses=autapses, dtype_torch=dtype,
             data_steps=5, nb_input_copies=1, lower_bound=-.25,
             return_extended_recs=True, beta_mem=.5)
    x = torch.tensor([[[1.,0.],[0.,1.],[1.,1.],[0.,0.],[1.,0.]],
                      [[0.,1.],[1.,0.],[0.,0.],[1.,1.],[0.,1.]]],
                     device=device, dtype=dtype)
    return layers,p,x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("autapses", [False,True])
def test_forward_handoff_exact_fresh_and_debug(device,dtype,bits,autapses,monkeypatch):
    layers,p,x=make_forward(device,dtype,autapses)
    p["quantize_weights"]=bits
    w=masters(layers)
    for i,m in enumerate(w):
        m.requires_grad_(i!=1)
    original=snn.quantize_weight
    calls=[]
    def record(master,depth):
        result=original(master,depth)
        calls.append((master,result))
        return result
    monkeypatch.setattr(snn,"quantize_weight",record)
    previous=None
    for sign in (-1.,1.):
        # Controlled change crosses binary and multi-bit code boundaries,
        # without replacing master tensor objects.
        with torch.no_grad():
            for i,m in enumerate(w):
                m.copy_(m.new_tensor([[sign*.75,0.],[sign*1.25,sign*.25]]))
            sink=[]; diagnostics={}
            calls.clear()
            out,recs=snn.run_snn(x,layers,p,forward_diagnostics=diagnostics,
                                _eprop_weight_sink=sink)
            assert len(sink)==1 and len(calls)==3
            current=sink.pop()
            for master,proxy,call in zip(w,current,calls):
                assert call[0] is master and call[1] is proxy
                assert (proxy is master)==(bits is None)
                assert torch.equal(proxy,oracle(master,bits))
            assert set(diagnostics)=={"readout_projection","readout_weights"}
            assert diagnostics["readout_weights"] is not current[2]
            assert torch.equal(diagnostics["readout_weights"],current[2])
            assert torch.equal(diagnostics["readout_projection"],recs[4])
            if previous is not None:
                for old,new in zip(previous,current):
                    assert not torch.equal(old,new)
            previous=tuple(t.detach().clone() for t in current)
            # Ordinary public two-return contract remains equivalent.
            plain,plain_recs=snn.run_snn(x,layers,p)
            assert torch.equal(out,plain)
            assert len(recs)==len(plain_recs)==5
            assert all(torch.equal(a,b) for a,b in zip(recs,plain_recs))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["bellec","frenkel"])
@pytest.mark.parametrize("bits", BITS)
def test_native_batch_reuse_master_targets_and_release(device,mode,bits,monkeypatch):
    p,ds,va=training_fixture(mode,device,0.,"expected_accuracy",0)
    p.update(epochs=1,quantize_weights=bits,allow_autapses=bits in (1,8),
             return_extended_recs=bits==64)
    if bits==1:
        p["train_rec_rec"]=False
    if bits==8:
        p["train_out_ff"]=False
    if bits==64:
        p["train_rec_ff"]=False
    def loader(*a,**kw):
        kw.update(num_workers=0,pin_memory=False)
        return DataLoader(*a,**kw)
    monkeypatch.setattr(training,"DataLoader",loader)
    monkeypatch.setattr(validation,"DataLoader",loader)
    original_forward=training.run_snn
    original_q=snn.quantize_weight
    original_training_q=training.quantize_weight
    original_grad=training.grads_batch
    original_step=torch.optim.Adamax.step
    active={}
    steps=[]
    def forward(*a,**kw):
        assert not active
        assert not torch.is_grad_enabled()
        w=masters(kw["layers"])
        sink=kw["_eprop_weight_sink"]
        assert sink==[]
        calls=[]
        def record(master,depth):
            result=original_q(master,depth)
            calls.append((master,weakref.ref(result)))
            return result
        with monkeypatch.context() as m:
            m.setattr(snn,"quantize_weight",record)
            result=original_forward(*a,**kw)
        assert len(calls)==3 and len(sink)==1
        assert all(m is w0 and r() is q for (m,r),w0,q in zip(calls,w,sink[0]))
        active.update(masters=w,refs=tuple(r for _,r in calls),sink=sink,grad=False)
        return result
    def forbidden_requantize(*a,**kw):
        assert not active, "Training requantized instead of consuming forward weights"
        return original_training_q(*a,**kw)
    def grads(**kw):
        assert active and not active["grad"]
        assert active["sink"]==[]
        w=active["masters"]
        mathematical=(kw["input_math_weights"],kw["recurrent_math_weights"],kw["readout_math_weights"])
        for master,proxy,ref in zip(w,mathematical,active["refs"]):
            assert proxy is ref()
            assert torch.equal(proxy,oracle(master,bits))
            assert (proxy is master)==(bits is None)
        targets=kw["grad_targets"]
        if bits is None:
            assert targets is None
        else:
            assert all(a is b for a,b in zip(targets,w))
        original_grad(**kw)
        for master in w:
            assert (master.grad is not None)==master.requires_grad
        active["grad"]=True
    def step(opt,*a,**kw):
        assert active["grad"] and active["sink"]==[]
        w=active["masters"]
        if bits is not None:
            assert all(ref() is None for ref in active["refs"]), "Mathematical proxy retained across update"
        trainable=[t for group in opt.param_groups for t in group["params"]]
        assert {id(t) for t in trainable}=={id(t) for t in w if t.requires_grad}
        result=original_step(opt,*a,**kw)
        # Test-only controlled code change after the real first optimizer
        # update. The second forward must use the changed current masters.
        if not steps:
            with torch.no_grad():
                for master in trainable:
                    sign=-1. if float(master.reshape(-1)[0])>=0. else 1.
                    master.fill_(sign*.75)
        steps.append(1)
        active.clear()
        return result
    monkeypatch.setattr(training,"run_snn",forward)
    monkeypatch.setattr(training,"quantize_weight",forbidden_requantize)
    monkeypatch.setattr(training,"grads_batch",grads)
    monkeypatch.setattr(torch.optim.Adamax,"step",step)
    training.build_and_train(params=p,ds_train=ds,ds_test=ForbiddenTest(),
                             ds_validation=va,metric_history={})
    assert steps==[1,1] and not active


@pytest.mark.parametrize("device", DEVICES)
def test_handoff_guards_and_bptt_contract(device):
    layers,p,x=make_forward(device,torch.float32,False)
    p["quantize_weights"]=8
    with pytest.raises(ValueError,match="without autograd"):
        snn.run_snn(x,layers,p,_eprop_weight_sink=[])
    with torch.no_grad():
        with pytest.raises(ValueError,match="must be empty"):
            snn.run_snn(x,layers,p,_eprop_weight_sink=[None])
        sink=[]
        bad=x.clone()
        bad[0,0,0]=float("nan")
        with pytest.raises(FloatingPointError):
            snn.run_snn(bad,layers,p,_eprop_weight_sink=sink)
        assert sink==[]
    layers,p,x=make_forward(device,torch.float32,False,eprop=False)
    p["quantize_weights"]=8
    for m in masters(layers):
        m.requires_grad_(True)
    with torch.no_grad():
        with pytest.raises(ValueError,match="manual e-prop"):
            snn.run_snn(x,layers,p,_eprop_weight_sink=[])
    out,recs=snn.run_snn(x,layers,p)
    assert len(recs)==5
    (out.sum()+recs[0].sum()).backward()
    assert all(m.grad is not None for m in masters(layers))
