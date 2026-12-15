"""D05–D07: copy semantics, explicit RNG isolation and actual training replay."""
import hashlib
import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts import braille_reading_rsnn as cli
from utils import train_snn as training
from utils import validate_snn as validation
from utils.neuron_models import feedforward_layer, recurrent_layer
from utils.rsnn_rng import (RNGStreams, VERSION, begin_repetition, current_generator,
                            derive_seed, evaluation_params, rng_scope, write_rng_manifest)
from utils.snn import run_snn, compute_winning_neuron

DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]
MODES = ["bptt_linear", "bptt_exponential", "bellec", "frenkel"]


def global_state(device):
    return [torch.get_rng_state().clone()] + (
        [torch.cuda.get_rng_state(device).clone()] if device.startswith("cuda") else [])


def same_state(a,b):
    return all(torch.equal(x,y) for x,y in zip(a,b))


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def weights(layers):
    return [layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]


def layers_for(device, dtype, percent, eprop=False):
    kw=dict(nb_inputs=2,nb_neurons=2,batch_size=4,fwd_weight_scale=.8,
            alpha=0.,beta=.5,weight_variance=percent,eprop=eprop,
            linear_decay=False,device=torch.device(device),dtype=dtype,
            ref_per=2,gamma=15.,spike_threshold=.5,soft_reset=True)
    layers=[recurrent_layer(**kw,rec_weight_scale=.2),feedforward_layer(**kw)]
    with torch.no_grad():
        for w,values in zip(weights(layers),[[[.75,.125],[.125,.75]],
                                           [[.5,.25],[-.125,.5]],
                                           [[.75,.125],[.125,.75]]]):
            w.copy_(w.new_tensor(values))
    for w,flag in zip(weights(layers),(True,False,True)):
        w.requires_grad_(flag)
    return layers


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("percent",[None,0.,20.])
@pytest.mark.parametrize("eprop",[False,True])
def test_copy_preserves_config_and_trainability_without_rng(device,dtype,percent,eprop):
    layers=layers_for(device,dtype,percent,eprop)
    p=dict(nb_input_copies=1,data_steps=6,lower_bound=-.5,eprop=eprop,
           quantize_weights=8,beta_mem=.5)
    x=torch.ones((3,6,2),device=device,dtype=dtype)
    with rng_scope(noise=RNGStreams(42).generator("noise")):
        out,recs=run_snn(x,layers,p)
    # Include existing grads (with graph for e-prop-like tensors) and histories.
    for w in weights(layers):
        if w.requires_grad: w.grad=w*2
    before=global_state(device)
    stream=RNGStreams(44)
    g=stream.generator("noise")
    gs=g.get_state().clone()
    init=stream.generator("init",device)
    init_before=init.get_state().clone()
    with rng_scope(noise=g,initialization=init):
        clone=training.copy_layers(layers)
    assert torch.equal(init_before,init.get_state())
    assert same_state(before,global_state(device))
    assert torch.equal(gs,g.get_state())
    for original,copied in zip(layers,clone):
        for name,value in vars(original).items():
            if name in ("ff_weights","rec_weights","ref_per_tensor","refractory_rec","clamp_rec","threshold_rec"): continue
            assert getattr(copied,name)==value,name
        assert copied.refractory_rec is None
        assert getattr(copied,"clamp_rec",None) is None
        assert getattr(copied,"threshold_rec",None) is None
        assert not copied.ref_per_tensor.any()
        assert copied.ref_per_tensor.data_ptr()!=original.ref_per_tensor.data_ptr()
    for a,b in zip(weights(layers),weights(clone)):
        assert a.requires_grad==b.requires_grad
        assert b.is_leaf and b.grad is None and b.grad_fn is None
        assert a.data_ptr()!=b.data_ptr()
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    # Replayed positive noise must give the same traces with original and copy.
    results=[]
    for model in (layers,clone):
        with torch.no_grad(),rng_scope(noise=RNGStreams(13).generator("noise")):
            out,recs=run_snn(x[:2],model,p)
        results.append([out,*recs,model[0].refractory_rec])
    for a,b in zip(*results): torch.testing.assert_close(a,b,rtol=0,atol=0)
    with torch.no_grad(): weights(layers)[0].add_(1.)
    assert not torch.equal(weights(layers)[0],weights(clone)[0])


@pytest.mark.parametrize("device",DEVICES)
def test_named_generator_state_and_initialization_replay(device,tmp_path):
    seed=1234567
    # Independent byte-level seed derivation, not Python hash().
    target=int.from_bytes(hashlib.sha256(
        f"{VERSION}:{seed}:training_noise".encode()).digest()[:8],"big")%2**63
    assert derive_seed(seed,"training_noise")==target
    streams=RNGStreams(seed)
    roles=["shuffle","training_noise","train_loader","tie"]
    generators=[streams.generator(role) for role in roles]
    assert len({g.initial_seed() for g in generators})==len(roles)
    before=global_state(device)
    for i,g in enumerate(generators):
        torch.rand(i+1,generator=g)
    init=streams.generator("initialization",device)
    with rng_scope(initialization=init):
        first=layers_for(device,torch.float32,10.)
    saved=json.loads(json.dumps(streams.state_dict()))
    restored=RNGStreams.from_state_dict(saved)
    for role,dev in [(role,"cpu") for role in roles]+[("initialization",device)]:
        a,b=streams.generator(role,dev),restored.generator(role,dev)
        assert torch.equal(a.get_state(),b.get_state())
        torch.testing.assert_close(torch.rand(16,device=dev,generator=a),
                                   torch.rand(16,device=dev,generator=b),rtol=0,atol=0)
    assert same_state(before,global_state(device))
    assert current_generator("noise") is None
    with rng_scope(noise=generators[0]):
        with pytest.raises(RuntimeError):
            with rng_scope(noise=generators[1]):
                assert current_generator("noise") is generators[1]
                raise RuntimeError("scope exit")
        assert current_generator("noise") is generators[0]
    assert current_generator("noise") is None
    params={"seed":seed}
    begin_repetition(params,seed,0,split_seed=42)
    assert params["split_seed"]==42
    first_seed=params["repetition_seed"]
    begin_repetition(params,seed,1,split_seed=42)
    assert params["repetition_seed"]!=first_seed
    begin_repetition(params,seed,0,split_seed=42)
    assert params["repetition_seed"]==first_seed
    params["rng_training_state"]=saved
    path=write_rng_manifest(params,tmp_path,0)
    assert json.loads(path.read_text())["training"]==saved
    assert not json.loads(path.read_text())["exact_continuation"]
    with pytest.raises(FileExistsError): write_rng_manifest(params,tmp_path,0)


@pytest.fixture
def cpu_loaders(monkeypatch):
    def loader(*args,**kw):
        kw.update(num_workers=0,pin_memory=False)
        return DataLoader(*args,**kw)
    monkeypatch.setattr(training,"DataLoader",loader)
    monkeypatch.setattr(validation,"DataLoader",loader)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("metric",["legacy_accuracy","expected_accuracy"])
@pytest.mark.parametrize("eprop",[False,True])
def test_evaluation_noise_and_tie_streams_are_independent(device,metric,eprop,cpu_loaders,monkeypatch):
    layers=layers_for(device,torch.float32,40.,eprop)
    x=torch.ones((7,6,2),dtype=torch.float32)
    y=torch.arange(7)%2
    ds=TensorDataset(x,y)
    p=dict(device=device,batch_size=4,nb_input_copies=1,data_steps=6,
           lower_bound=-.5,eprop=eprop,quantize_weights=8,beta_mem=.5,
           random_tie_breaking=True,evaluation_metric=metric,rng_master_seed=42)
    original=torch.normal
    draws=[]
    def record(*args,**kw):
        assert kw.get("generator") is not None
        value=original(*args,**kw); draws.append(float(value)); return value
    monkeypatch.setattr(torch,"normal",record)
    before=global_state(device)
    configured=[]
    for predictions in (True,False):
        draws.clear()
        diag={}
        a,_,_=validation.compute_classification_accuracy(ds,layers,p,diagnostics=diag,
                                                         return_predictions=predictions)
        configured.append((a,list(draws),diag["accuracy_expected"],diag["margin_mean"]))
        assert len(draws)==2*6*(1 if eprop else 2)
        assert same_state(before,global_state(device))
    assert configured[0]==configured[1]
    draws.clear()
    validation.compute_classification_accuracy(ds,layers,dict(p,evaluation_seed=43))
    assert list(draws)!=configured[0][1]
    draws.clear()
    validation.compute_classification_accuracy(ds,layers,dict(p,evaluation_noise="disabled"))
    assert not draws
    assert [m.weight_variance for m in layers]==[.2,.2]
    # Matching explicit purpose replays the same draws in the separate trace pass.
    validation.get_network_activity(ds,layers,evaluation_params(p,"classification"))
    assert draws==configured[0][1]
    assert same_state(before,global_state(device))
    with pytest.raises(ValueError,match="evaluation_noise"):
        validation.compute_classification_accuracy(ds,layers,dict(p,evaluation_noise="invalid"))
    # Standalone tie selection never advances global RNG or threshold stream.
    counts=torch.zeros((64,1,2),device=device)
    noise=RNGStreams(1).generator("noise")
    ns=noise.get_state().clone()
    with rng_scope(noise=noise):
        _,a=compute_winning_neuron(counts,p)
        _,b=compute_winning_neuron(counts,p)
    assert torch.equal(a,b) and set(a.tolist())=={0,1}
    assert torch.equal(ns,noise.get_state()) and same_state(before,global_state(device))


class ForbiddenTest:
    def __len__(self): raise AssertionError("Held-out dataset accessed")
    def __getitem__(self,index): raise AssertionError("Held-out dataset accessed")


def training_fixture(mode,device,noise,metric,interval):
    # Seven uniquely identifiable tactile input patterns, unequal final batch.
    x=torch.zeros((7,8,2),dtype=torch.float32)
    for i in range(7):
        x[i,:3,0]=torch.tensor([(i>>j)&1 for j in range(3)])
        x[i,3:,i%2]=1.
    y=torch.arange(7)%3
    ds=TensorDataset(x,y)
    va=TensorDataset(x.flip(1).contiguous(),y.roll(1))
    p=cli.parse_arguments([])
    p.update(device=torch.device(device),dtype_torch=torch.float32,cuda=device.startswith("cuda"),
             eprop=not mode.startswith("bptt"),eprop_mode=mode if not mode.startswith("bptt") else "frenkel",
             linear_decay=mode=="bptt_linear",synapse=False,selected_channels=[0],
             letters=["A","B","C"],nb_hidden=3,nb_input_copies=1,batch_size=4,epochs=3,
             data_steps=8,time_step=.001,tau_mem=.06,tau_mem_rec=.06,spike_threshold=.5,
             threshold_noise_std=noise,soft_reset=True,ref_per_timesteps=2,delayed_output=None,
             quantize_weights=8,learning_rate=.03,gamma=15.,reg_spikes=.0015,reg_neurons=.01,
             train_rec_ff=True,train_rec_rec=True,train_out_ff=True,validation=True,debug=False,
             early_stop_epochs=0,train_eval_interval=interval,evaluation_metric=metric,
             random_tie_breaking=True,strict_training=True,weight_telemetry=bool(interval),
             rng_master_seed=987654,evaluation_noise="configured")
    return p,ds,va


def training_arm(mode,device,noise,metric,stress,monkeypatch):
    p,ds,va=training_fixture(mode,device,noise,metric,int(stress))
    initial_global=global_state(device)
    original_forward=training.run_snn
    original_step=torch.optim.Adamax.step
    original_normal=torch.normal
    batches=[]; steps=[]; noise_draws=[]; live=[]
    def forward(*args,**kw):
        inputs=kw["inputs"]; live[:]=kw["layers"]
        draws=[]
        def record(*a,**k):
            assert k.get("generator") is current_generator("noise")
            v=original_normal(*a,**k); draws.append(float(v)); return v
        with monkeypatch.context() as m:
            m.setattr(torch,"normal",record)
            out,recs=original_forward(*args,**kw)
        batches.append([sha(inputs),sha(out),*[sha(t) for t in recs]])
        noise_draws.append(draws)
        return out,recs
    def step(opt,*a,**kw):
        w=[t for group in opt.param_groups for t in group["params"]]
        grads=[sha(t.grad) for t in w]
        result=original_step(opt,*a,**kw)
        steps.append([grads,[sha(t) for t in w]])
        return result
    def epoch_callback(row):
        if not stress: return
        copied=training.copy_layers(live)
        params=evaluation_params(p,"extra_diagnostic")
        validation.compute_classification_accuracy(va,copied,params,diagnostics={})
        validation.get_network_activity(va,live,params)
        torch.rand(31) # deliberately perturb unrelated global state
        if device.startswith("cuda"): torch.rand(31,device=device)
    with monkeypatch.context() as m:
        m.setattr(training,"run_snn",forward)
        m.setattr(torch.optim.Adamax,"step",step)
        losses,acc,best,_,initial=training.build_and_train(
            params=p,ds_train=ds,ds_test=ForbiddenTest(),ds_validation=va,
            metric_history={},epoch_callback=epoch_callback)
    assert len(steps)==len(batches)==6
    assert len(losses)==3
    assert all(np.isfinite(losses))
    assert all(len(d)==(0 if noise==0 else 8*(2 if mode.startswith("bptt") else 1))
               for d in noise_draws)
    if not stress: assert same_state(initial_global,global_state(device))
    return dict(losses=losses,accuracy=acc,batches=batches,steps=steps,noise=noise_draws,
                best=[sha(t) for t in weights(best)],
                initial={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in initial.items()},
                rng_training=p["rng_training_state"],rng_initialization=p["rng_initialization_state"])


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("metric",["legacy_accuracy","expected_accuracy"])
@pytest.mark.parametrize("noise",[0.,20.])
def test_training_reproducibility_with_extra_diagnostics(device,mode,metric,noise,cpu_loaders,monkeypatch):
    torch.manual_seed(7)
    a=training_arm(mode,device,noise,metric,False,monkeypatch)
    torch.manual_seed(99)
    b=training_arm(mode,device,noise,metric,True,monkeypatch)
    assert a==b


def test_evaluation_cli_options():
    from utils import nni_braille_reading_rsnn as nni
    for parser in (cli.parse_arguments,nni.parse_arguments):
        default=parser([])
        assert default["evaluation_noise"]=="configured"
        assert default["evaluation_seed"] is None
        explicit=parser(["--evaluation-noise","disabled","--evaluation-seed","123"])
        assert explicit["evaluation_noise"]=="disabled"
        assert explicit["evaluation_seed"]==123


def test_invalid_rng_state_version_and_duplicate_streams():
    s=RNGStreams(42); s.generator("noise")
    state=s.state_dict()
    with pytest.raises(ValueError,match="version"):
        RNGStreams.from_state_dict(dict(state,version="unknown"))
    with pytest.raises(ValueError,match="Duplicate"):
        RNGStreams.from_state_dict(dict(state,streams=state["streams"]*2))
    broken=dict(state["streams"][0],state=[256])
    with pytest.raises(ValueError,match="bytes"):
        RNGStreams.from_state_dict(dict(state,streams=[broken]))
