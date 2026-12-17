#!/usr/bin/env python3
"""P2f.2 synthetic persistence diagnostics. Only self-generated trusted files.
The tensor/config checkpoint below is a research feasibility probe, not production
format, automatic fallback, full training-loop resume, or migration tool.
"""
import argparse
import copy
import hashlib
import importlib
import json
import platform
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from rsnn_noise_probe import L0, git, safe, fixture, update, sha, rng, sync
from utils.classification_metrics import classification_window
from rsnn_learning_precision_probe import build
from utils.snn import run_snn
from utils.train_snn import save_weights, apply_resume_weights, load_weights_from_model, copy_layers
from utils.neuron_models import quantize_weight

KEYS=("rec_ff_weights","rec_rec_weights","out_weights")
MODES=("bptt","bellec","frenkel")
DTYPES=(torch.float32,torch.float64)
CFG=SimpleNamespace(batch=4,steps=64,hidden=12,seed=42)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def capture(fn):
    try:
        return dict(status="ok",result=fn())
    except Exception as e:
        return dict(status="exception",type=type(e).__name__,message=str(e),
                    traceback=traceback.format_exc())

def model_info(layers):
    result=[]
    for layer in layers:
        info={k:getattr(layer,k,None) for k in ("nb_inputs","nb_neurons","batch_size",
              "alpha","beta","ref_per","gamma","spike_threshold","soft_reset","linear_decay",
              "eprop","weight_variance")}
        info.update(device=str(layer.device),dtype=str(layer.dtype))
        counter=getattr(layer,"ref_per_tensor",None)
        info["counter_shape"]=list(counter.shape) if counter is not None else None
        info["weights"]={k:dict(hash=sha(t),dtype=str(t.dtype),device=str(t.device),
                 requires_grad=t.requires_grad) for k in ("ff_weights","rec_weights")
                 if (t:=getattr(layer,k,None)) is not None}
        result.append(info)
    return result

@torch.no_grad()
def forward(layers,x,p):
    torch.manual_seed(123)
    out,recs=run_snn(x,layers,p)
    sync(x.device)
    return dict(hashes=[sha(t) for t in (out,*recs)],shapes=[list(t.shape) for t in (out,*recs)],
                dtypes=[str(t.dtype) for t in (out,*recs)],
                finite=all(bool(torch.isfinite(t).all()) for t in (out,*recs)),
                scores=classification_window(out,p.get("delayed_output")).sum(1,dtype=torch.float64).cpu().tolist(),
                rng_after=rng(x.device))

def same_array_weights(weights,expected):
    return {k:bool(np.array_equal(weights[k],expected[k])) for k in KEYS}

def legacy_case(device,dtype,mode,fix,folder):
    cli=importlib.import_module("scripts.braille_reading_rsnn")
    layers,w,p,x,y,opt=build(device,dtype,mode,False,fix,CFG)
    # Deliberately nondefault saved dynamics and freeze flag.
    for layer in layers:
        layer.weight_variance=.1
        layer.soft_reset=True
        layer.spike_threshold=1.25
    w[1].requires_grad_(False)
    p.update(batch_size=CFG.batch,spike_threshold=1.25,soft_reset=True,
             threshold_noise_std=8.,ref_per_timesteps=3,gamma=15.,
             linear_decay=False,selected_channels=list(range(12)),letters=list("GHIJKL"),
             delayed_output=8 if mode!="bptt" else None)
    base=forward(layers,x,p)
    path=folder/"self_generated_layers.pt"
    torch.save(layers,path)
    selected=folder/"self_generated_selected.pt"
    torch.save(copy_layers(layers),selected)
    default=capture(lambda:model_info(cli._prepare_layers_for_inference(path,p)))
    weights=load_weights_from_model(str(path),map_location="cpu")
    # Explicit trusted experiment arm: intercept only the exact file made above;
    # use unchanged inference helper downstream of deserialization. Never fallback.
    original_load=torch.load
    def trusted_load(name,*a,**kw):
        if Path(name).resolve()!=path.resolve():
            raise AssertionError("Unexpected checkpoint path")
        kw["weights_only"]=False
        return original_load(name,*a,**kw)
    def reload(cfg,inp):
        with patch.object(cli.torch,"load",side_effect=trusted_load):
            restored=cli._prepare_layers_for_inference(path,cfg)
        return dict(layers=model_info(restored),
                    forward=capture(lambda:forward(restored,inp,cfg)))
    other_dtype=torch.float64 if dtype==torch.float32 else torch.float32
    # Change one family of settings at a time; model params vs saved attrs visible.
    variants=[
        ("matching",{},x),
        ("smaller_batch",{"batch_size":2},x[:2]),
        ("larger_batch",{"batch_size":CFG.batch+1},torch.cat((x,x[:1]),0)),
        ("dynamics_override",{"spike_threshold":.5,"gamma":2.,"soft_reset":False,
                               "ref_per_timesteps":1,"threshold_noise_std":0.,
                               "beta_mem":.5,"beta_mem_rec":.5},x),
        ("dtype_override",{"dtype_torch":other_dtype},x.to(other_dtype)),
        ("quantization_override",{"quantize_weights":1},x),
        ("algorithm_override",{"eprop":mode=="bptt"},x),
    ]
    arms={}
    for name,changes,inp in variants:
        cfg={**p,**changes}
        arms[name]=dict(requested={k:str(v) if isinstance(v,torch.dtype) else v
                                  for k,v in changes.items()},
                        observation=capture(lambda:reload(cfg,inp)))
    selected_layers=torch.load(selected,map_location=device,weights_only=False)
    return dict(dtype=str(dtype),mode=mode,source=model_info(layers),baseline=base,
                checkpoint_bytes=path.stat().st_size,checkpoint_sha256=digest(path),
                default_inference=default,trusted_arms=arms,
                weights_only_warm_start=same_array_weights(weights,save_weights(layers)),
                selected_copy=model_info(selected_layers),
                selected_weights_equal=same_array_weights(save_weights(selected_layers),weights))

def map_case(device,dtype,fix):
    layers,w,p,x,y,opt=build(device,dtype,"bptt",False,fix,CFG)
    weights=save_weights(layers)
    canonical=[(s,i) for s in ("FA","SA") for i in range(12)]
    legacy=[v for s in ("FA","SA") for v in [(s,i) for i in range(1,12)]+[(s,None)]]
    maps={"canonical":canonical,"legacy_shifted":legacy,
          "reordered":canonical[1:12]+canonical[:1]+canonical[13:]+canonical[12:13]}
    result=[]
    for name,feature_map in maps.items():
        dest,_,cfg,_,_,_=build(device,dtype,"bptt",False,fix,CFG)
        cfg.update(feature_map=feature_map,letters=list("GHIJKL"))
        applied=capture(lambda:(apply_resume_weights(dest,weights,cfg),
                         same_array_weights(save_weights(dest),weights))[1])
        result.append(dict(name=name,feature_map=feature_map,source_feature_map=canonical,
                           identity_matches=feature_map==canonical,legacy_apply=applied))
    dest,_,cfg,_,_,_=build(device,dtype,"bptt",False,fix,CFG)
    cfg.update(letters=list("LKJIHG"))
    classes=capture(lambda:(apply_resume_weights(dest,weights,cfg),
                           same_array_weights(save_weights(dest),weights))[1])
    wrong={**weights,"rec_ff_weights":weights["rec_ff_weights"][:,:-1]}
    wrong_shape=capture(lambda:apply_resume_weights(dest,wrong,cfg))
    nonfinite={k:v.copy() for k,v in weights.items()}
    nonfinite["rec_ff_weights"][0,0]=np.nan
    bad=capture(lambda:(apply_resume_weights(dest,nonfinite,cfg),
                        bool(torch.isfinite(dest[0].ff_weights).all()))[1])
    # Independent marker of meaning, not dataset loading: use identical weight
    # columns with a physical taxel-1 event in canonical vs shifted coordinates.
    marker=torch.zeros((2,1,24),device=device,dtype=dtype)
    marker[0,0,1]=1; marker[1,0,0]=1
    projection=torch.einsum("bti,hi->bth",marker,quantize_weight(w[0],8))
    return dict(dtype=str(dtype),feature_maps=result,source_classes=list("GHIJKL"),
                reordered_classes=list("LKJIHG"),class_reorder_legacy_apply=classes,
                wrong_shape_legacy_apply=wrong_shape,nonfinite_legacy_apply=bad,
                physical_taxel1_projection=projection.detach().cpu().tolist(),
                projection_equal=bool(torch.equal(projection[0],projection[1])))

def pack_rng(device):
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(device)
                if device.type=="cuda" else None)

def restore_rng(state,device):
    torch.set_rng_state(state["cpu"].cpu())
    if device.type=="cuda": torch.cuda.set_rng_state(state["cuda"].cpu(),device)

def update_record(obj,device,mode):
    layers,w,p,x,y,opt=obj
    # Fresh ordering draws are intentional, so RNG restoration is exercised.
    order=torch.randperm(x.shape[0])
    obj=(layers,w,p,x[order.to(device)],y[order.to(device)],opt)
    with torch.set_grad_enabled(mode=="bptt"):
        _,loss,out,recs=update(obj,device,mode)
    sync(device)
    def hashes(t): return sha(t)
    return dict(order=order.tolist(),loss=float(loss.detach()),output=hashes(out),
                traces=[hashes(t) for t in recs],gradients=[hashes(t.grad) for t in w],
                master=[hashes(t) for t in w],effective=[hashes(quantize_weight(t,8)) for t in w],
                optimizer=[{k:hashes(v) if torch.is_tensor(v) else v for k,v in opt.state[t].items()} for t in w],
                finite=all(bool(torch.isfinite(t).all()) for t in w),rng=rng(device))

def continuation_case(device,dtype,mode,fix,folder):
    torch.manual_seed(42)
    obj=build(device,dtype,mode,False,fix,CFG)
    layers,w,p,x,y,opt=obj
    first=update_record(obj,device,mode)
    meta=dict(schema_version=1,purpose="synthetic_update_boundary_probe",mode=mode,
              dtype=str(dtype),feature_map=[[s,i] for s in ("FA","SA") for i in range(12)],
              classes=list("GHIJKL"),quantize_weights=8,preprocessing="canonical_synthetic",
              batch_size=CFG.batch,data_steps=CFG.steps,seed=42,
              beta_mem=p["beta_mem"],beta_mem_rec=p["beta_mem_rec"],lower_bound=p["lower_bound"],
              refractory_steps=3,noise_percent=0.,soft_reset=False,linear_decay=False,
              gamma=15.,threshold=1.,trainable=[True,True,True])
    checkpoint=dict(metadata=meta,weights={k:t.detach().cpu().clone() for k,t in zip(KEYS,w)},
                    optimizer=copy.deepcopy(opt.state_dict()),rng=pack_rng(device),update_index=1)
    path=folder/"tensor_config.pt"
    torch.save(checkpoint,path)
    expected=update_record(obj,device,mode)
    loaded=torch.load(path,map_location="cpu",weights_only=True)
    if loaded["metadata"]!=meta: raise AssertionError("Unexpected metadata roundtrip")
    restored=build(device,dtype,mode,False,fix,CFG)
    def load_masters(target):
        apply_resume_weights(target[0],{k:v.numpy() for k,v in loaded["weights"].items()},target[2])
    load_masters(restored)
    restored[-1].load_state_dict(loaded["optimizer"])
    restore_rng(loaded["rng"],device)
    continued=update_record(restored,device,mode)
    warm=build(device,dtype,mode,False,fix,CFG)
    load_masters(warm)
    empty_before=len(warm[-1].state)==0
    restore_rng(loaded["rng"],device)
    warmed=update_record(warm,device,mode)
    return dict(dtype=str(dtype),mode=mode,checkpoint_sha256=digest(path),checkpoint_bytes=path.stat().st_size,
                metadata=loaded["metadata"],safe_load=True,first=first,uninterrupted=expected,
                continued=continued,warm_started=warmed,warm_optimizer_empty_before=empty_before,
                continued_equal={k:expected[k]==continued[k] for k in expected},
                warm_equal={k:expected[k]==warmed[k] for k in expected})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu"); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.threads<1: p.error("positive threads required")
    # Production source and dependency manifest guard; research scripts may evolve.
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           ":(exclude)scripts/research/**"): p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    device=torch.device(a.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        p.error("Unavailable device; no fallback")
    torch.set_num_threads(a.threads); torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    fix=fixture(CFG)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=digest(Path(__file__)),
                imported_harness_sha256={s:digest(Path(__file__).parent/s) for s in
                    ("rsnn_noise_probe.py","rsnn_learning_precision_probe.py")},
                args={**vars(a),"output":str(a.output)},fixture=vars(CFG),
                python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
                platform=platform.platform(),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                cases={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(a.output)
    def case(name,fn):
        print(name,flush=True)
        try: report["cases"][name]=fn()
        except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
        save()
    with tempfile.TemporaryDirectory(prefix="rsnn_p2f_checkpoint_",dir=a.output.parent) as tmp:
        folder=Path(tmp)
        for dtype in DTYPES:
            case(f"map_{dtype}",lambda:map_case(device,dtype,fix))
            for mode in MODES:
                case(f"legacy_{dtype}_{mode}",lambda:legacy_case(device,dtype,mode,fix,folder))
                case(f"continuation_{dtype}_{mode}",lambda:continuation_case(device,dtype,mode,fix,folder))
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
