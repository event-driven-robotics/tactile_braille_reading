"""D01–D04/D10–D11: independent noisy dynamics and BPTT tangent checks.

The frozen P2c/D09 suite also remains an acceptance requirement for the
unchanged deterministic state ordering. This oracle does not call any
production dynamics, threshold, reset, or surrogate helper.
"""
import numpy as np
import pytest
import torch

from utils.neuron_models import feedforward_layer, recurrent_layer
from utils.snn import run_snn

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]
DTYPES = [torch.float32, torch.float64]
KINDS = ["ff", "rec"]


def layer(kind, device, dtype, percent, **settings):
    kw = dict(nb_inputs=2, nb_neurons=2, batch_size=3, fwd_weight_scale=1.,
              alpha=.5, beta=.5, weight_variance=percent, eprop=False,
              linear_decay=False, device=torch.device(device), dtype=dtype,
              ref_per=2, gamma=15., spike_threshold=1.5, soft_reset=True)
    kw.update(settings)
    if kind == "rec":
        return recurrent_layer(**kw, rec_weight_scale=.02)
    return feedforward_layer(**kw)


def state(device):
    return [torch.get_rng_state().clone()] + (
        [torch.cuda.get_rng_state(device).clone()] if device.startswith("cuda") else [])


def same_state(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def oracle(x, w, theta, alpha, beta, linear, lower, ref, soft):
    """Independent scalar state and forward sensitivity to each x and W entry.

    Hard threshold in forward, specified surrogate derivative in backward,
    detached emitted-spike reset, no derivative through refractory counters.
    """
    B,T,H = x.shape
    P = x.size + (0 if w is None else w.size)
    traces = {k:np.zeros_like(x) for k in ("v","z","s","mask")}
    counters = np.zeros((B,H), dtype=int)
    grad = np.zeros(P)
    for b in range(B):
        m=np.zeros(H); s=m.copy(); z=m.copy(); r=np.zeros(H,dtype=int)
        dm=np.zeros((H,P)); ds=dm.copy(); dz=dm.copy()
        for t in range(T):
            a=x[b,t].copy()
            da=np.zeros((H,P))
            for j in range(H):
                da[j,(b*T+t)*H+j]=1.
                if w is not None:
                    for k in range(H):
                        if k!=j:
                            a[j]+=w[j,k]*z[k]
                            da[j]+=w[j,k]*dz[k]
                            da[j,x.size+j*H+k]+=z[k]
            if alpha>0:
                s=alpha*s+a; ds=alpha*ds+da
            else:
                s=a; ds=da
            if linear:
                leak=np.array([max(v-beta,0.) if v>=0 else min(v+beta,0.) for v in m])
                dl=(np.abs(m)>beta).astype(float)
            else:
                leak=beta*m; dl=np.full(H,beta)
            u=leak+s; du=dl[:,None]*dm+ds
            v=np.maximum(u,lower) if lower is not None else u
            dv=(u>=lower)[:,None]*du if lower is not None else du
            mask=r>0
            z=((v>theta[t])&~mask).astype(float)
            dz=((~mask)/(1+15*np.abs(v-theta[t]))**2)[:,None]*dv
            r=np.where(z>0,ref or 0,np.maximum(r-1,0))
            if soft:
                m=v-z*theta[t]; dm=dv
            else:
                m=v*(1-z); dm=(1-z)[:,None]*dv
            for key,val in zip(("v","z","s","mask"),(v,z,s,mask)):
                traces[key][b,t]=val
            cv=(1+b+t+np.arange(H))/16
            cz=(2+2*t+np.arange(H))/8
            grad+=(cv[:,None]*dv+cz[:,None]*dz).sum(axis=0)
        counters[b]=r
    return traces,counters,grad[:x.size].reshape(x.shape),(
        None if w is None else grad[x.size:].reshape(w.shape))


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("kind",KINDS)
@pytest.mark.parametrize("soft",[False,True])
@pytest.mark.parametrize("eprop",[False,True])
@pytest.mark.parametrize("linear",[False,True])
def test_noisy_state_and_tangent(device,dtype,kind,soft,eprop,linear,monkeypatch):
    # All forward fixture quantities are binary-exact. Includes equality,
    # negative and zero Gaussian draws, clamp and blocked threshold crossings.
    x=np.array([[[1.25,1.5],[.5,-1.],[.75,.25],[0.,.75],[-1.,0.],
                 [1.25,1.5],[.25,.25],[0.,0.]],
                [[1.5,1.25],[-1.,.5],[.25,.75],[.75,0.],[0.,-1.],
                 [1.5,1.25],[.25,.25],[0.,0.]]],dtype=float)
    theta=[1.25,1.75,0.,-.25,1.5,1.25,1.75,1.5]
    w=np.array([[3.,.25],[-.125,3.]]) if kind=="rec" else None
    alpha=.5; beta=.25 if linear else .5; ref=2; lower=-.5
    m=layer(kind,device,dtype,10.,soft_reset=soft,eprop=eprop,
            alpha=alpha,beta=beta,linear_decay=linear,ref_per=ref)
    xx=torch.tensor(x,dtype=dtype,device=device,requires_grad=not eprop)
    rw=torch.tensor(w,dtype=dtype,device=device,requires_grad=not eprop) if w is not None else None
    calls=[]
    def inject(*,mean,std):
        assert mean.ndim==std.ndim==0
        assert mean.device.type==std.device.type=="cpu"
        assert mean.item()==1.5
        assert std.item()==pytest.approx(.15)
        index=len(calls)
        calls.append(index)
        return mean.new_tensor(theta[index%len(theta)])
    monkeypatch.setattr(torch,"normal",inject)
    kw=dict(lower_bound=lower,return_syn=True)
    if rw is not None: kw["rec_weights"]=rw
    z,v,s=m.compute_activity(xx,x.shape[1],**kw)
    target,counters,gx,gw=oracle(x,w,theta,alpha,beta,linear,lower,ref,soft)
    mask=m.refractory_rec
    for actual,name in ((v,"v"),(z,"z"),(s,"s"),(mask,"mask")):
        np.testing.assert_array_equal(actual.detach().cpu().numpy(),target[name])
    np.testing.assert_array_equal(m.ref_per_tensor.cpu().numpy()[:2],counters)
    assert not m.ref_per_tensor[2].any()
    assert len(calls)==len(theta)
    if not eprop:
        b,t,j=np.indices(x.shape)
        cv=torch.tensor((1+b+t+j)/16,dtype=dtype,device=device)
        cz=torch.tensor((2+2*t+j)/8,dtype=dtype,device=device)
        (v*cv+z*cz).sum().backward()
        tol=(3e-5,2e-6) if dtype==torch.float32 else (1e-10,1e-12)
        np.testing.assert_allclose(xx.grad.cpu().numpy(),gx,rtol=tol[0],atol=tol[1])
        if rw is not None:
            np.testing.assert_allclose(rw.grad.cpu().numpy(),gw,rtol=tol[0],atol=tol[1])
            assert torch.count_nonzero(rw.grad.diag())==0
    # Fresh forward clears state, including unused capacity after a partial batch.
    with torch.no_grad():
        zz,vv,ss=m.compute_activity(xx,x.shape[1],**kw)
    assert len(calls)==2*len(theta)
    for a,b in ((z,zz),(v,vv),(s,ss),(mask,m.refractory_rec)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("kind",KINDS)
@pytest.mark.parametrize("soft",[False,True])
def test_disabled_and_zero_noise_are_exact_and_rng_free(device,dtype,kind,soft,monkeypatch):
    a=layer(kind,device,dtype,None,soft_reset=soft)
    b=layer(kind,device,dtype,0.,soft_reset=soft)
    if kind=="rec":
        with torch.no_grad(): b.rec_weights.copy_(a.rec_weights)
    def forbidden(*args,**kwargs):
        pytest.fail("disabled threshold noise called torch.normal")
    monkeypatch.setattr(torch,"normal",forbidden)
    x=torch.tensor([[[1.5,1.75],[.5,.75],[.25,.5],[1.,1.]]],
                   dtype=dtype,device=device)
    before=state(device)
    results=[]
    for m in (a,b):
        xx=x.clone().requires_grad_()
        z,v,s=m.compute_activity(xx,4,return_syn=True)
        (z.sum()+v.sum()).backward()
        results.append((z,v,s,m.refractory_rec.clone(),xx.grad))
        assert same_state(before,state(device))
    for u,v in zip(*results):
        torch.testing.assert_close(u,v,rtol=0,atol=0)
    assert a.weight_variance is None and b.weight_variance==0.


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("eprop",[False,True])
def test_fresh_scalar_gaussian_draws_per_layer_and_timestep(device,dtype,eprop,monkeypatch):
    # Inspect unmodified torch.normal results and independently reconstruct RNG.
    hidden=layer("rec",device,dtype,10.,eprop=eprop,spike_threshold=1.5)
    readout=layer("ff",device,dtype,20.,eprop=eprop,spike_threshold=1.25)
    x=torch.full((2,5,2),1.,device=device,dtype=dtype)
    original=torch.normal
    calls=[]
    def record(*,mean,std):
        v=original(mean=mean,std=std)
        assert v.ndim==0 and v.device.type=="cpu"
        calls.append((mean.clone(),std.clone(),v.clone()))
        return v
    torch.manual_seed(123)
    before=state(device)
    monkeypatch.setattr(torch,"normal",record)
    with torch.no_grad():
        run_snn(x,[hidden,readout],dict(nb_input_copies=1,data_steps=5,
            lower_bound=None,quantize_weights=None,eprop=eprop,beta_mem=.5))
    after=state(device)
    # E-prop readout is nonspiking; no threshold is applied there.
    assert len(calls)==(5 if eprop else 10)
    assert [float(m) for m,s,v in calls]==[1.5]*5+([] if eprop else [1.25]*5)
    assert [float(s) for m,s,v in calls]==pytest.approx([.15]*5+([] if eprop else [.25]*5))
    torch.set_rng_state(before[0])
    for mean,std,v in calls:
        torch.testing.assert_close(original(mean=mean,std=std),v,rtol=0,atol=0)
    assert same_state(after,state(device))


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("kind",KINDS)
@pytest.mark.parametrize("ref",[None,0,1,2,3])
@pytest.mark.parametrize("soft",[False,True])
def test_refractory_blocks_next_R_steps_and_resets_only_emitted_spikes(device,kind,ref,soft):
    m=layer(kind,device,torch.float64,0.,ref_per=ref,soft_reset=soft,
            eprop=True,alpha=0.,beta=1.,spike_threshold=1.)
    if kind=="rec":
        with torch.no_grad(): m.rec_weights.zero_()
    x=torch.full((2,9,2),1.25,device=device,dtype=torch.float64)
    z,v=m.compute_activity(x,9)
    expected,counters,_,_=oracle(x.cpu().numpy(),None,[1.]*9,0.,1.,False,None,ref,soft)
    np.testing.assert_array_equal(z.cpu().numpy(),expected["z"])
    np.testing.assert_array_equal(v.cpu().numpy(),expected["v"])
    if ref:
        np.testing.assert_array_equal(m.refractory_rec.cpu().numpy(),expected["mask"])
        np.testing.assert_array_equal(m.ref_per_tensor.cpu().numpy()[:2],counters)
    else:
        assert m.refractory_rec is None
    # Smaller final batch must not inherit previous counter/membrane state.
    zz,vv=m.compute_activity(x[:1],9)
    torch.testing.assert_close(zz,z[:1],rtol=0,atol=0)
    torch.testing.assert_close(vv,v[:1],rtol=0,atol=0)


@pytest.mark.parametrize("kind",KINDS)
@pytest.mark.parametrize("percent",[-1.,float("nan"),float("inf"),-float("inf")])
def test_invalid_noise_percentage(kind,percent):
    with pytest.raises(ValueError,match="finite and nonnegative"):
        layer(kind,"cpu",torch.float32,percent)


@pytest.mark.parametrize("kind",KINDS)
def test_integer_nominal_threshold_with_noise(kind):
    m=layer(kind,"cpu",torch.float32,10.,spike_threshold=1,eprop=True)
    with torch.no_grad():
        z,v=m.compute_activity(torch.ones((1,3,2),dtype=torch.float32),3)
    assert m.weight_variance==pytest.approx(.1)
    assert torch.isfinite(v).all() and torch.isfinite(z).all()


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("kind",KINDS)
def test_nonpositive_realized_threshold_on_emitted_spikes(device,kind,monkeypatch):
    # A zero threshold can emit without changing the membrane, and a negative
    # threshold can increase it under the approved subtractive-reset rule.
    # Do not silently clamp or resample these Gaussian realizations.
    m=layer(kind,device,torch.float64,10.,ref_per=None,soft_reset=True,
            eprop=True,alpha=0.,beta=1.)
    if kind=="rec":
        with torch.no_grad(): m.rec_weights.zero_()
    draws=iter([0.,0.,-.25,1.])
    monkeypatch.setattr(torch,"normal",lambda *,mean,std: mean.new_tensor(next(draws)))
    x=torch.tensor([[[0.,0.],[.5,.5],[0.,0.],[0.,0.]]],device=device,dtype=torch.float64)
    z,v=m.compute_activity(x,4)
    torch.testing.assert_close(z,x.new_tensor([[[0.,0.],[1.,1.],[1.,1.],[0.,0.]]]),rtol=0,atol=0)
    torch.testing.assert_close(v,x.new_tensor([[[0.,0.],[.5,.5],[.5,.5],[.75,.75]]]),rtol=0,atol=0)
