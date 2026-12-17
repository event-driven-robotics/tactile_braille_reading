"""Independent D12–D17/D23 oracles and production training checks.

Local derivatives are checked by explicit causal sums/products, not by
differentiating the recurrent network or calling production eligibility helpers.
"""
import math
import pickle
from itertools import product

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts import braille_reading_rsnn as cli
from utils import train_snn as training, validate_snn as validation
from utils.classification_metrics import classification_window, resolve_supervision
from utils.data_loader import event_schema, load_and_extract
from utils.neuron_models import feedforward_layer, recurrent_layer, quantize_weight
from utils.snn import run_snn

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]
MODES = ["bellec", "frenkel"]
DTYPES = [torch.float32, torch.float64]


def expected_weights(raw, bits):
    if bits is None:
        return raw.copy()
    if bits == 1:
        return np.where(raw >= 0, 1., -1.)
    m = (1 << (bits-1))-1
    return np.rint(np.clip(raw,-1,1)*m)/m


def scalar_forward(x, w, theta, lower, soft, beta=.5, kappa=.5, R=2, allow_autapses=False):
    B,T,I = x.shape
    wi,wr,wo = w
    H,C = wi.shape[0],wo.shape[0]
    v,z,u = [np.zeros((T,B,H)) for _ in range(3)]
    gate = np.ones_like(v,dtype=bool)
    ref = np.zeros_like(v,dtype=bool)
    readout = np.zeros((T,B,C))
    for b in range(B):
        m=np.zeros(H); prev=np.zeros(H); count=np.zeros(H,dtype=int)
        out=np.zeros(C)
        for t in range(T):
            for j in range(H):
                u[t,b,j] = beta*m[j]+sum(wi[j,i]*x[b,t,i] for i in range(I))+sum(
                    wr[j,i]*prev[i] for i in range(H) if allow_autapses or i!=j)
                gate[t,b,j] = lower is None or u[t,b,j]>=lower
                v[t,b,j] = u[t,b,j] if gate[t,b,j] else lower
                ref[t,b,j] = count[j]>0
                z[t,b,j] = float(v[t,b,j]>theta[t] and not ref[t,b,j])
            for j in range(H):
                emitted=z[t,b,j]
                count[j]=R if emitted else max(0,count[j]-1)
                m[j]=v[t,b,j]-emitted*theta[t] if soft else v[t,b,j]*(1-emitted)
            prev=z[t,b].copy()
            for o in range(C):
                out[o]=kappa*out[o]+sum(wo[o,j]*prev[j] for j in range(H))
            readout[t,b]=out
    exp=np.exp(readout-readout.max(axis=-1,keepdims=True))
    return v,z,gate,ref,readout,exp/exp.sum(axis=-1,keepdims=True),u


def finite_sum_oracle(x, v, z, yo, yt, wo, gate, ref, theta, nominal, mode,
                      soft, K, multipliers=(.7,1.3,1.1), beta=.5, kappa=.5, gamma=2., autaptic_weights=None):
    """Explicit local causal products and direct batch/time sums.

    For a contribution born at s, multiply the clamp at s and every
    later local transition through u. Bellec adds an independent output
    filter sum over u<=t; Frenkel takes only u=t.
    """
    T,B,I=x.shape
    H=z.shape[-1]; C=yo.shape[-1]
    result=[np.zeros((H,I)),np.zeros((H,H)),np.zeros((C,H))]
    start=0 if K in (None,0) else T-K
    for t,b in product(range(start,T),range(B)):
        err=yo[t,b]-yt[b]
        for j in range(H):
            ls=sum(err[o]*wo[o,j] for o in range(C))
            for family,width in ((0,I),(1,H)):
                for i in range(width):
                    if family==1 and i==j and autaptic_weights is None:
                        continue
                    total=0.
                    for u in (range(t+1) if mode=="bellec" else [t]):
                        h=(0.3/nominal if mode=="bellec" else gamma)*max(
                            0.,1-abs(v[u,b,j]-theta[u])/nominal)
                        if ref[u,b,j]: h=0.
                        for s in range(u+1):
                            q=x[s,b,i] if family==0 else (z[s-1,b,i] if s else 0.)
                            coefficient=float(gate[s,b,j])*q
                            for r in range(s+1,u+1):
                                jac = beta*(1. if soft else 1.-z[r-1,b,j])
                                if autaptic_weights is not None:
                                    prev_h = (0.3/nominal if mode=="bellec" else gamma)*max(
                                        0.,1-abs(v[r-1,b,j]-theta[r-1])/nominal)
                                    if ref[r-1,b,j]:
                                        prev_h = 0.
                                    jac += autaptic_weights[j]*prev_h
                                coefficient *= jac*float(gate[r,b,j])
                            total+=kappa**(t-u)*h*coefficient
                    result[family][j,i]+=multipliers[family]*ls*total
            for o in range(C):
                result[2][o,j]+=multipliers[2]*err[o]*sum(
                    kappa**(t-s)*z[s,b,j] for s in range(t+1))
    return result


def make_case(device,dtype,mode,soft,lower,noisy,bits,K,monkeypatch,allow_autapses=False,autaptic_signs=(1.,-1.)):
    x=np.array([[[0,1],[1,0],[1,1],[0,0],[1,0],[0,1],[0,0],[1,0]],
                [[1,0],[0,1],[0,0],[1,1],[0,1],[1,0],[0,0],[0,1]]],dtype=float)
    raw=[np.array([[.75,-.5],[-.75,.5]]),
         np.array([[.75,.75],[-.75,.75]]),
         np.array([[.75,-.75],[-.75,.75],[.5,.75]])]
    if allow_autapses:
        raw[1][0,0] = .75*autaptic_signs[0]
        raw[1][1,1] = .75*autaptic_signs[1]
    w= [expected_weights(a,bits) for a in raw]
    T=x.shape[1]; theta=np.array([1.25,0.,-.25,1.5,.5,1.25,.75,1.]) if noisy else np.ones(T)
    kw=dict(batch_size=3,fwd_weight_scale=1.,alpha=0.,beta=.5,
            weight_variance=20. if noisy else 0.,eprop=True,linear_decay=False,
            device=torch.device(device),dtype=dtype,ref_per=2,gamma=2.,spike_threshold=1.,soft_reset=soft)
    layers=[recurrent_layer(nb_inputs=2,nb_neurons=2,rec_weight_scale=.2,allow_autapses=allow_autapses,**kw),
            feedforward_layer(nb_inputs=2,nb_neurons=3,**kw)]
    masters=[layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]
    with torch.no_grad():
        for a,b in zip(masters,raw):
            a.copy_(a.new_tensor(b)); a.requires_grad_(True)
    p=dict(eprop=True,eprop_mode=mode,nb_input_copies=1,data_steps=T,
           allow_autapses=allow_autapses,
           lower_bound=lower,quantize_weights=bits,beta_mem=.5,beta_mem_rec=.5,
           dtype_torch=dtype,device=torch.device(device),nb_hidden=2,delayed_output=K,
           gamma=2.,soft_reset=soft,spike_threshold=1.,threshold_noise_std=20. if noisy else 0.,
           eprop_lr_layer=(.7,1.3,1.1),linear_decay=False,synapse=False)
    xx=torch.tensor(x,dtype=dtype,device=device)
    draws=[]
    def inject(*args,**kwargs):
        mean=kwargs["mean"]
        assert mean.ndim==0 and mean.device.type=="cpu"
        value=mean.new_tensor(theta[len(draws)])
        draws.append(float(value))
        return value
    with monkeypatch.context() as m, torch.no_grad():
        m.setattr(torch,"normal",inject)
        out,recs=run_snn(xx,layers,p)
    assert len(draws)==(T if noisy else 0)
    v,z,gate,ref,readout,yo,u=scalar_forward(x,w,theta,lower,soft,allow_autapses=allow_autapses)
    for actual,expected in ((recs[0],v),(recs[1],z),(recs[2],readout)):
        np.testing.assert_array_equal(actual.permute(1,0,2).cpu().numpy(),expected)
    np.testing.assert_allclose(out.permute(1,0,2).cpu().numpy(),yo,rtol=2e-6,atol=2e-7)
    np.testing.assert_array_equal(layers[0].refractory_rec.permute(1,0,2).cpu().numpy(),ref)
    np.testing.assert_array_equal(layers[0].threshold_rec.cpu().numpy(),theta)
    if lower is not None:
        np.testing.assert_array_equal(layers[0].clamp_rec.permute(1,0,2).cpu().numpy(),gate)
    else:
        assert layers[0].clamp_rec is None
    yt=np.eye(3)[[0,2]]
    expected=finite_sum_oracle(x.transpose(1,0,2),v,z,yo,yt,w[2],gate,ref,theta,1.,mode,soft,K,
                               autaptic_weights=np.diag(w[1]) if allow_autapses else None)
    with torch.no_grad(): q=[quantize_weight(a,bits) for a in masters]
    for a,b in zip(q,w): np.testing.assert_array_equal(a.detach().cpu().numpy(),b)
    args=dict(expanded_input_history=xx.permute(1,0,2),readout_probability_history=out.permute(1,0,2),one_hot_targets=xx.new_tensor(yt),nominal_threshold=1.,
              hidden_pre_reset_membrane_history=recs[0].permute(1,0,2),hidden_spike_history=recs[1].permute(1,0,2),
              input_math_weights=q[0],recurrent_math_weights=q[1],readout_math_weights=q[2],params=p,grad_targets=tuple(masters),
              refractory_mask=layers[0].refractory_rec.permute(1,0,2),
              clamp_gate=None if lower is None else layers[0].clamp_rec.permute(1,0,2),
              realized_threshold=layers[0].threshold_rec)
    return masters,args,expected


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("soft",[False,True])
@pytest.mark.parametrize("lower",[None,-.5])
@pytest.mark.parametrize("noisy",[False,True])
@pytest.mark.parametrize("K",[None,1,3,8])
def test_actual_forward_and_independent_local_gradient(device,dtype,mode,soft,lower,noisy,K,monkeypatch):
    # Both effective quantized feedback and unquantized cases covered.
    bits=2 if noisy else None
    masters,args,expected=make_case(device,dtype,mode,soft,lower,noisy,bits,K,monkeypatch)
    training.grads_batch(**args)
    rtol,atol=(3e-5,3e-6) if dtype==torch.float32 else (1e-10,1e-12)
    for a,b in zip(masters,expected):
        assert a.grad is not None and not a.grad.requires_grad and a.grad.grad_fn is None
        np.testing.assert_allclose(a.grad.cpu().numpy(),b,rtol=rtol,atol=atol)
    assert torch.count_nonzero(masters[1].grad.diag())==0
    assert training.eprop_eligibility_variant(args["params"])==(
        mode+"_factorized_presynaptic" if soft and lower is None else mode+"_extended_reset_clamp")


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("flags",[f for f in product([False,True],repeat=3)])
def test_frozen_targets_and_accumulation(device,mode,flags,monkeypatch):
    masters,args,expected=make_case(device,torch.float64,mode,True,-.5,True,2,3,monkeypatch)
    for w,flag in zip(masters,flags):
        w.requires_grad_(flag)
        w.grad=torch.zeros_like(w) if flag else torch.ones_like(w)
    training.grads_batch(**args)
    training.grads_batch(**args)
    for w,flag,e in zip(masters,flags,expected):
        if flag:
            np.testing.assert_allclose(w.grad.cpu().numpy(),2*e,rtol=1e-10,atol=1e-12)
            assert w.grad.grad_fn is None
        else:
            assert w.grad is None


@pytest.mark.parametrize("mode",MODES)
def test_clamp_equality_and_gate_including_direct_input(mode):
    # Equal-to-clamp and below-clamp have the same recorded v but distinct
    # local derivatives. Later recovery must not resurrect discarded history.
    x=torch.tensor([[[1.]],[[0.]]],dtype=torch.float64)
    v=torch.ones((2,1,1),dtype=x.dtype)
    z=torch.zeros_like(v)
    yo=torch.ones((2,1,1),dtype=x.dtype)
    mats=[torch.ones((1,1),dtype=x.dtype,requires_grad=True) for _ in range(3)]
    p=dict(eprop=True,eprop_mode=mode,soft_reset=True,lower_bound=1.,
           beta_mem_rec=.5,beta_mem=.5,gamma=.3,delayed_output=1)
    args=dict(expanded_input_history=x,readout_probability_history=yo,one_hot_targets=torch.zeros((1,1),dtype=x.dtype),nominal_threshold=1.,hidden_pre_reset_membrane_history=v,hidden_spike_history=z,
              input_math_weights=mats[0],recurrent_math_weights=mats[1],readout_math_weights=mats[2],params=p)
    with pytest.raises(ValueError,match="pre-clamp gate"): training.grads_batch(**args)
    for first,expected in ((False,0.),(True,.3 if mode=="bellec" else .15)):
        for w in mats: w.grad=None
        training.grads_batch(**args,clamp_gate=torch.tensor([[[first]],[[True]]]))
        assert mats[0].grad.item()==pytest.approx(expected)


@pytest.mark.parametrize("mode",MODES)
def test_late_supervision_keeps_all_three_early_histories(mode):
    x=torch.tensor([[[1.]],[[0.]],[[0.]],[[0.]]],dtype=torch.float64)
    z=x.new_tensor([[[1.,0.]],[[0.,0.]],[[0.,0.]],[[0.,0.]]])
    v=x.new_full(z.shape,.75)
    yo=x.new_tensor([[[.8,.2]],[[.8,.2]],[[.8,.2]],[[.25,.75]]])
    w=[x.new_ones((2,1)).requires_grad_(),x.new_ones((2,2)).requires_grad_(),
       x.new_tensor([[.75,.25],[-.75,-.25]]).requires_grad_()]
    p=dict(eprop=True,eprop_mode=mode,soft_reset=True,beta_mem_rec=.5,beta_mem=.5,
           gamma=.3,delayed_output=1)
    args=dict(expanded_input_history=x,readout_probability_history=yo,one_hot_targets=x.new_tensor([[1.,0.]]),nominal_threshold=1.,hidden_pre_reset_membrane_history=v,hidden_spike_history=z,
              input_math_weights=w[0],recurrent_math_weights=w[1],readout_math_weights=w[2],params=p)
    training.grads_batch(**args)
    first=[m.grad.clone() for m in w]
    assert all(torch.count_nonzero(g)>0 for g in first)
    for m in w: m.grad=None
    args["readout_probability_history"]=yo.clone(); args["readout_probability_history"][:3]=x.new_tensor([.1,.9])
    training.grads_batch(**args)
    for a,b in zip(first,w): torch.testing.assert_close(a,b.grad,rtol=0,atol=0)
    for m in w: m.grad=None
    p["threshold_noise_std"]=20.
    with pytest.raises(ValueError,match="realized thresholds"): training.grads_batch(**args)


@pytest.mark.parametrize("bad",[True,False,-1,9,1.5,"3"])
def test_invalid_supervision_rejected(bad):
    with pytest.raises(ValueError): resolve_supervision(dict(delayed_output=bad,eprop=True),8)


@pytest.mark.parametrize("K",[None,0,1,3,8])
def test_supervision_through_loader_and_cli(tmp_path,K):
    from utils import nni_braille_reading_rsnn as nni
    for parser in (cli.parse_arguments,nni.parse_arguments):
        p=parser(["--eprop"]+([] if K is None else ["--eprop-delayed-output",str(K)]))
        assert resolve_supervision(p,8)==(None if K in (None,0) else K)
    path=tmp_path/"encoded.pkl"
    with path.open("wb") as f:
        pickle.dump(dict(letter=["A","B"]*20,encoding_schema=event_schema("fa-sa-rows"),
            taxel_data=[np.zeros((1,1)) for _ in range(40)],
            fa_spikes=[np.array([[0.,0.]]) for _ in range(40)],
            sa_spikes=[np.empty((0,2)) for _ in range(40)]),f)
    p=dict(eprop=True,eprop_delayed_output=K,encoding_type="mechanoreceptor",
           max_time=8,time_bin_size=1,selected_channels=[0],validation=True,
           split_seed=42,dtype_torch=torch.float32)
    train,val,test,labels=load_and_extract(p,str(path),["A","B"])
    assert p["delayed_output"]==(None if K in (None,0) else K)
    assert classification_window(train.tensors[0],p["delayed_output"]).shape[1]==(K or 8)
    with pytest.raises(ValueError,match="requires e-prop"):
        resolve_supervision(dict(eprop=False,eprop_delayed_output=1),8)
    assert resolve_supervision(dict(eprop=False,delayed_output=1),8)==1


@pytest.fixture
def local_loaders(monkeypatch):
    def loader(*a,**kw):
        kw.update(num_workers=0,pin_memory=False)
        return DataLoader(*a,**kw)
    monkeypatch.setattr(training,"DataLoader",loader)
    monkeypatch.setattr(validation,"DataLoader",loader)


@pytest.mark.parametrize("metric",["legacy_accuracy","expected_accuracy"])
@pytest.mark.parametrize("eprop",[False,True])
def test_classification_window_and_full_activity(metric,eprop,local_loaders,monkeypatch):
    x=torch.zeros((3,4,2)); y=torch.ones(3,dtype=torch.long)
    ds=TensorDataset(x,y)
    # Contradictory early/late predictions. E-prop uses membrane probabilities.
    def forward(inputs,layers,params):
        v=x.new_tensor([[4.,0.],[4.,0.],[4.,0.],[0.,4.]]).expand(len(inputs),-1,-1)
        out=v.softmax(-1) if eprop else (v>0).float()
        h=torch.zeros_like(v)
        recs=[h,h,v]
        if params.get("return_extended_recs"): recs += [h,h]
        return out,recs
    monkeypatch.setattr(validation,"run_snn",forward)
    p=dict(eprop=eprop,device="cpu",batch_size=2,data_steps=4,random_tie_breaking=False,
           evaluation_metric=metric,strict_training=True,rng_master_seed=42)
    assert validation.compute_classification_accuracy(ds,[],p)[0]==0.
    p["eprop_delayed_output" if eprop else "delayed_output"]=1
    assert validation.compute_classification_accuracy(ds,[],p)[0]==1.
    traces=validation.get_network_activity(ds,[],p)
    assert len(traces)==6 and all(a.shape[1]==4 for series in traces for a in series)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("frozen",[0,1,2])
def test_actual_manual_training_no_graph_and_frozen_optimizer(device,mode,frozen,local_loaders,monkeypatch):
    from scripts.tests.test_rsnn_rng_contract import training_fixture, ForbiddenTest
    p,ds,va=training_fixture(mode,device,20.,"expected_accuracy",0)
    p.update(epochs=2,lower_bound=-.25,delayed_output=3)
    p[("train_rec_ff","train_rec_rec","train_out_ff")[frozen]]=False
    actual_forward=training.run_snn; actual_grad=training.grads_batch
    actual_step=torch.optim.Adamax.step
    seen=[]; steps=[]
    def forward(*a,**kw):
        assert not torch.is_grad_enabled()
        out,recs=actual_forward(*a,**kw)
        assert not out.requires_grad and all(t.grad_fn is None for t in recs)
        seen.append(kw["layers"])
        return out,recs
    def grad(**kw):
        assert not torch.is_grad_enabled()
        assert kw["clamp_gate"] is not None
        assert kw["realized_threshold"].shape==(8,)
        assert kw["params"]["delayed_output"]==3
        actual_grad(**kw)
        masters=kw["grad_targets"]
        assert masters[frozen].grad is None
        assert all(w.grad is None or w.grad.grad_fn is None for w in masters)
    def step(opt,*a,**kw):
        layers=seen[-1]
        mats=[layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]
        assert all(mats[frozen] is not w for group in opt.param_groups for w in group["params"])
        before=mats[frozen].detach().clone()
        result=actual_step(opt,*a,**kw)
        assert mats[frozen] not in opt.state
        torch.testing.assert_close(mats[frozen],before,rtol=0,atol=0)
        steps.append(1)
        return result
    monkeypatch.setattr(training,"run_snn",forward)
    monkeypatch.setattr(training,"grads_batch",grad)
    monkeypatch.setattr(torch.optim.Adamax,"step",step)
    loss,acc,best,_,initial=training.build_and_train(p,ds,ForbiddenTest(),ds_validation=va,metric_history={})
    assert len(loss)==2 and len(steps)==4 and np.isfinite(loss).all()
    assert p["eligibility_variant"]==mode+"_extended_reset_clamp"
    assert p["delayed_output"]==3


def test_explicit_bptt_late_loss_keeps_earlier_temporal_gradient():
    # Earlier drive contributes to later membrane; no truncation of state.
    layer=feedforward_layer(nb_inputs=1,nb_neurons=1,batch_size=1,fwd_weight_scale=1.,
        alpha=0.,beta=.5,eprop=False,linear_decay=False,device=torch.device("cpu"),
        dtype=torch.float64,ref_per=None,gamma=2.,spike_threshold=1.,soft_reset=True)
    drive=torch.tensor([[[.5],[0.],[0.]]],dtype=torch.float64,requires_grad=True)
    spikes,voltage=layer.compute_activity(drive,3)
    classification_window(spikes,1).sum().backward()
    assert drive.grad[0,0,0]>0
