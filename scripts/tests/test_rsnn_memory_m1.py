"""M1: actual native history lifetimes and exact pinned training transaction."""
import ast
import hashlib
import os
from pathlib import Path
import weakref

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.tests.test_corrected_eprop import DEVICES, DTYPES, MODES
from scripts.tests.test_rsnn_rng_contract import (ForbiddenTest, training_fixture,
                                                  global_state, weights)
from utils import train_snn as training, validate_snn as validation
from utils.rsnn_rng import current_generator

RECORDINGS = ("refractory_rec","clamp_rec","threshold_rec","ref_per_tensor")


def pinned_train():
    path = os.environ.get("RSNN_M1_BASELINE")
    if not path:
        pytest.skip("M1 runner supplies immutable integrated-S2 native train source")
    node = next(n for n in ast.parse(Path(path).read_text(encoding="utf-8")).body
                if isinstance(n,ast.FunctionDef) and n.name=="train")
    ns = dict(vars(training))
    exec(compile(ast.Module(body=[node],type_ignores=[]),path,"exec"),ns)
    return ns["train"]


def freeze(v):
    """Value-only evidence: no retained tensor/view/storage objects."""
    if isinstance(v,torch.Tensor):
        a = v.detach().cpu().contiguous().numpy()
        return dict(dtype=str(v.dtype),device=str(v.device),shape=list(v.shape),
                    stride=list(v.stride()),offset=v.storage_offset(),
                    sha256=hashlib.sha256(a.tobytes()).hexdigest())
    if isinstance(v,np.ndarray):
        return dict(dtype=str(v.dtype),shape=list(v.shape),
                    sha256=hashlib.sha256(v.tobytes()).hexdigest())
    if isinstance(v,np.generic):
        return freeze(v.item())
    if isinstance(v,float):
        return v.hex()  # retains signed zero; stable representation for NaN metadata
    if isinstance(v,dict):
        return {k:freeze(x) for k,x in v.items() if not str(k).startswith("timing_") or k=="timing_batch_count"}
    if isinstance(v,(tuple,list)):
        return [freeze(x) for x in v]
    return v


def layer_state(layers):
    return freeze([[getattr(layer,k,None) for k in RECORDINGS] for layer in layers])


def local_loader(*a,**kw):
    kw.update(num_workers=0,pin_memory=False)
    return DataLoader(*a,**kw)


def exercise(device,dtype,mode,route,config,baseline,monkeypatch,fault=None,*,early_release=None):
    """Run actual builder/native train, testing entry boundaries without holding histories."""
    p,ds,va = training_fixture(mode,device,20.,"expected_accuracy",1)
    p.update(epochs=2 if fault is None else 1,dtype_torch=dtype,
             debug=route=="debug",return_extended_recs=route=="extended",
             lower_bound=None if config==0 else -.5,
             soft_reset=config==0,allow_autapses=config==1,
             quantize_weights=None if config==0 else 8,
             delayed_output=None if config==0 else 3,
             nb_input_copies=1 if config==0 else 2)
    if config==1:
        p["train_rec_rec"]=False
    if config==0 and route=="ordinary":
        p["ref_per_timesteps"]=0
    metrics = {} if config==1 or route!="ordinary" else None
    if metrics is None:
        p["weight_telemetry"]=False
    ds=TensorDataset(ds.tensors[0].to(dtype),ds.tensors[1])
    va=TensorDataset(va.tensors[0].to(dtype),va.tensors[1])
    release = p["eprop"] and route=="ordinary" and not baseline
    # Historical pinned train functions retain the M1 optimizer-entry contract.
    if early_release is None:
        early_release = release
    assert not early_release or release
    refs,mask_refs,live,layer_refs = [],[],[],[]
    batches,steps,evaluations,epochs,models,events = [],[],[],[],[],[]
    orig_forward,orig_grad = training.run_snn,training.grads_batch
    orig_eval,orig_step = training.compute_classification_accuracy,torch.optim.Adamax.step
    orig_check=training.check_update_inputs
    orig_train=training.train
    initial_global=freeze(global_state(device))
    seen_eval_for_batch=0

    def boundary(label):
        if not refs:
            return
        alive=[ref() is not None for ref in refs[-1]]
        assert alive==[not release]*len(alive), (label,alive,release)
        if p["eprop"] and mask_refs:
            ref=mask_refs[-1]
            if ref is not None:
                assert (ref() is not None)==(not release), (label,"local refractory view")
        events.append((label,len(batches)))

    def forward(*a,**kw):
        boundary("next_forward")
        live[:]=kw["layers"]
        out,recs=orig_forward(*a,**kw)
        assert len(recs)==(5 if route=="extended" else 3)
        refs.append(tuple(weakref.ref(t) for t in (out,*recs)))
        layer_refs[:]=[(layer,k,weakref.ref(t)) for layer in live for k in RECORDINGS
                      if (t:=getattr(layer,k,None)) is not None]
        g=current_generator("noise")
        batches.append(freeze(dict(input=kw["inputs"],histories=[out,*recs],
                        layer=layer_state(live),noise=g.get_state(),
                        diagnostics=kw.get("forward_diagnostics"),
                        math=kw.get("_eprop_weight_sink"),expanded=kw.get("_eprop_input_sink"))))
        if len(batches)==2:
            if fault=="activity":
                out[0,0,0]=float("nan")
            elif fault=="handoff":
                kw["_eprop_input_sink"].clear()
        return out,recs

    def grad(**kw):
        mask=kw["refractory_mask"]
        mask_refs.append(None if mask is None else weakref.ref(mask))
        orig_grad(**kw)
        if len(batches)==2 and fault=="gradient":
            raise RuntimeError("injected post-eligibility failure")

    def check(loss,scores,named,opt):
        orig_check(loss,scores,named,opt)
        if len(batches)==2 and fault=="preupdate":
            raise RuntimeError("injected pre-update failure")

    def step(opt,*a,**kw):
        expected_alive = [False,False,True,False] if early_release else [True]*len(refs[-1])
        assert [ref() is not None for ref in refs[-1]] == expected_alive
        assert all(getattr(layer,k) is ref() for layer,k,ref in layer_refs)
        ws=[w for group in opt.param_groups for w in group["params"]]
        before=freeze([w.grad for w in ws])
        result=orig_step(opt,*a,**kw)
        if len(batches)==2 and fault=="postupdate":
            opt.state[ws[0]]["exp_inf"].fill_(float("nan"))
        steps.append(dict(grads=before,masters=freeze(ws),optimizer=freeze(opt.state_dict())))
        return result

    def evaluate(*a,**kw):
        nonlocal seen_eval_for_batch
        boundary("epoch_evaluation")
        if seen_eval_for_batch != len(batches):
            # Layer-owned histories remain published at the first eval boundary.
            assert all(getattr(layer,k) is ref() for layer,k,ref in layer_refs)
            seen_eval_for_batch=len(batches)
        result=orig_eval(*a,**kw)
        evaluations.append(freeze((result,kw.get("diagnostics"),layer_state(live))))
        return result

    with monkeypatch.context() as m:
        m.setattr(training,"DataLoader",local_loader)
        m.setattr(validation,"DataLoader",local_loader)
        m.setattr(training,"run_snn",forward)
        m.setattr(training,"grads_batch",grad)
        m.setattr(training,"check_update_inputs",check)
        m.setattr(training,"compute_classification_accuracy",evaluate)
        m.setattr(torch.optim.Adamax,"step",step)
        m.setattr(training,"train",pinned_train() if baseline else orig_train)
        args=dict(params=p,ds_train=ds,ds_test=ForbiddenTest(),ds_validation=va,
                  metric_history=metrics,model_callback=lambda *v:models.append(freeze(v)))
        if metrics is not None:
            args["epoch_callback"]=lambda row:epochs.append(freeze(row))
        if fault is None:
            losses,acc,best,decays,initial=training.build_and_train(**args)
            result=freeze((losses,acc,weights(best),decays,initial))
            error=None
        else:
            with pytest.raises((RuntimeError,FloatingPointError)) as caught:
                training.build_and_train(**args)
            error=(type(caught.value).__name__,str(caught.value))
            result=None

    assert current_generator("noise") is None
    assert freeze(global_state(device))==initial_global
    if fault is None:
        assert len(batches)==len(steps)==4 and len(evaluations)==4
        assert sum(label=="next_forward" for label,_ in events)==3
        assert sum(label=="epoch_evaluation" for label,_ in events)==4
        assert all(ref() is None for group in refs for ref in group)
        assert all(ref is None or ref() is None for ref in mask_refs)
    else:
        assert len(batches)==2 and len(steps)==(2 if fault=="postupdate" else 1)
        assert not evaluations and not epochs and not models
        assert events==[("next_forward",1)]
        # Rejected-frame traceback ownership is deliberately not a lifetime gate.
    return freeze(dict(result=result,error=error,batches=batches,steps=steps,
                       evaluations=evaluations,metrics=metrics,epochs=epochs,models=models,
                       final_masters=weights(live),final_gradients=[w.grad for w in weights(live)],
                       final_recordings=layer_state(live),events=events,
                       rng_training=p.get("rng_training_state"),
                       rng_initialization=p.get("rng_initialization_state")))


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("dtype",DTYPES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("config",[0,1])
def test_native_lifetime_and_exact_replay(device,dtype,mode,config,monkeypatch):
    got=exercise(device,dtype,mode,"ordinary",config,False,monkeypatch)
    if os.environ.get("RSNN_M1_BASELINE"):
        assert got==exercise(device,dtype,mode,"ordinary",config,True,monkeypatch)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode,route",[("bellec","debug"),("frenkel","extended"),
                                      ("bptt_linear","ordinary"),("bptt_exponential","ordinary")])
def test_excluded_lifetime_routes(device,mode,route,monkeypatch):
    got=exercise(device,torch.float32,mode,route,1,False,monkeypatch)
    if os.environ.get("RSNN_M1_BASELINE"):
        assert got==exercise(device,torch.float32,mode,route,1,True,monkeypatch)


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("fault",["activity","handoff","gradient","preupdate","postupdate"])
def test_failed_second_batch_preserves_rejection(device,mode,fault,monkeypatch):
    got=exercise(device,torch.float32,mode,"ordinary",1,False,monkeypatch,fault)
    if os.environ.get("RSNN_M1_BASELINE"):
        assert got==exercise(device,torch.float32,mode,"ordinary",1,True,monkeypatch,fault)
