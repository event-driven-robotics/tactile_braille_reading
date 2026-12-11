#!/usr/bin/env python3
"""P2d integration: observe actual L0 train(), frozen gradients and no_grad parity."""
import argparse
import gc
import hashlib
import importlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from rsnn_noise_probe import L0, DT, git, sha, rng, sync, fixture, build, safe, reset_rng
from rsnn_noise_replay import ForbiddenTest
from rsnn_eprop_probe import memory, differences, arr

train_module = importlib.import_module("utils.train_snn")
NAMES=("input","recurrent","output")

def layer_weights(layers):
    return [layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]

def run_case(a,device,mode,frozen,grad_enabled,fix):
    # Seven generated samples, configured max batch size four.
    cfg=SimpleNamespace(batch=4,steps=64,hidden=12,seed=a.seed)
    layers,w,p,_,_,unused_opt=build(cfg,device,mode,0.,fix)
    del unused_opt
    for name,t in zip(NAMES,w): t.requires_grad_(name!=frozen)
    initial=[sha(t) for t in w]
    p.update(batch_size=4,epochs=2,learning_rate=.07944159,letters=list("GHIJKL"),
             reg_spikes=.0015,reg_neurons=.01,debug=False,early_stop_epochs=0,
             train_eval_interval=0,evaluation_metric="expected_accuracy",
             random_tie_breaking=True,strict_training=True)
    data=TensorDataset(fix[0],fix[1])
    validation=TensorDataset(fix[0].flip(1).contiguous(),fix[1].roll(1))
    steps=[]; forwards=[]; grad_calls=[]
    orig_forward=train_module.run_snn
    orig_grads=train_module.grads_batch
    orig_step=torch.optim.Adamax.step

    def observed_forward(*args,**kw):
        x=kw["inputs"] if "inputs" in kw else args[0]
        out,recs=orig_forward(*args,**kw)
        forwards.append(dict(batch=int(x.shape[0]),input_hash=sha(x),output_hash=sha(out),
                             trace_hashes=[sha(t) for t in recs],
                             trace_requires_grad=[t.requires_grad for t in recs]))
        return out,recs

    def observed_grads(*args,**kw):
        grad_calls.append(dict(target=sha(kw["yt"]),probabilities=sha(kw["yo"]),
                               mask=sha(kw["refractory_mask"]) if kw.get("refractory_mask") is not None else None,
                               grad_enabled=torch.is_grad_enabled()))
        return orig_grads(*args,**kw)

    def observed_step(opt,*args,**kw):
        # Record only detached values/hashes; do not retain tensor graph references.
        before=[sha(t) for t in w]
        gradients=[arr(t.grad).tolist() if t.grad is not None else None for t in w]
        flags=[None if t.grad is None else t.grad.requires_grad for t in w]
        fn=[None if t.grad is None or t.grad.grad_fn is None else type(t.grad.grad_fn).__name__ for t in w]
        norm=[float(t.grad.detach().norm()) if t.grad is not None else None for t in w]
        finite=[bool(torch.isfinite(t.grad).all()) if t.grad is not None else None for t in w]
        result=orig_step(opt,*args,**kw)
        sync(device)
        steps.append(dict(index=len(steps),before=before,after=[sha(t) for t in w],
                          master=[arr(t).tolist() for t in w],gradients=gradients,
                          gradient_hashes=[sha(t.grad) if t.grad is not None else None for t in w],
                          gradient_requires_grad=flags,gradient_fn=fn,gradient_norm=norm,finite=finite,
                          optimizer_membership=[any(t is q for g in opt.param_groups for q in g["params"]) for t in w],
                          optimizer=[{k:sha(v) if torch.is_tensor(v) else v for k,v in opt.state.get(t,{}).items()} for t in w],
                          memory=memory(device),rng=rng(device)))
        return result

    reset_rng(a.seed)
    gc.collect()
    if device.type=="cuda":
        torch.cuda.empty_cache(); sync(device); torch.cuda.reset_peak_memory_stats(device)
    before_memory=memory(device)
    before_rng=rng(device)
    start=time.perf_counter()
    try:
        with torch.set_grad_enabled(grad_enabled), \
             patch.object(train_module,"run_snn",new=observed_forward), \
             patch.object(train_module,"grads_batch",new=observed_grads), \
             patch.object(torch.optim.Adamax,"step",new=observed_step):
            loss,acc,selected=train_module.train(p,data,layers,dataset_test=ForbiddenTest(),
                                                dataset_validation=validation)
        sync(device)
        elapsed=time.perf_counter()-start
        result=dict(mode=mode,frozen=frozen,grad_enabled=grad_enabled,
                    initial=initial,final=[sha(t) for t in w],
                    final_requires_grad=[t.requires_grad for t in w],
                    selected=[sha(t) for t in layer_weights(selected)],
                    selected_requires_grad=[t.requires_grad for t in layer_weights(selected)],
                    loss=loss,accuracy=acc,forwards=forwards,grad_calls=grad_calls,steps=steps,
                    expected_updates=4,observed_updates=len(steps),
                    batches_correct=[r["batch"] for r in forwards]==[4,3,4,3],
                    elapsed_seconds=elapsed,before_rng=before_rng,after_rng=rng(device),
                    before_memory=before_memory,after_train_memory=memory(device))
    finally:
        # Cleanup only after measured training; do not change legacy behavior in loop.
        for t in w: t.grad=None
        gc.collect()
        if device.type=="cuda": torch.cuda.empty_cache()
    result["after_grad_cleanup"]=memory(device)
    return result

def compare(a,b):
    def compare_optional(x,y):
        if x is None or y is None: return dict(exact=x is y)
        return differences(x,y)
    steps=[]
    for s,t in zip(a["steps"],b["steps"]):
        steps.append(dict(exact={k:s[k]==t[k] for k in ("before","after","gradient_hashes","optimizer","optimizer_membership","rng")},
                          gradients=[compare_optional(x,y) for x,y in zip(s["gradients"],t["gradients"])],
                          master=[differences(x,y) for x,y in zip(s["master"],t["master"])]))
    forward_keys=("batch","input_hash","output_hash","trace_hashes")
    grad_keys=("target","probabilities","mask")
    return dict(exact={k:a[k]==b[k] for k in ("initial","final","selected","loss","accuracy","before_rng","after_rng","final_requires_grad","selected_requires_grad")},
                same_step_count=len(a["steps"])==len(b["steps"])==4,
                same_forward_count=len(a["forwards"])==len(b["forwards"])==4,
                same_grad_count=len(a["grad_calls"])==len(b["grad_calls"])==4,
                forward_matches=[all(x[k]==y[k] for k in forward_keys) for x,y in zip(a["forwards"],b["forwards"])],
                grad_call_matches=[all(x[k]==y[k] for k in grad_keys) for x,y in zip(a["grad_calls"],b["grad_calls"])],
                steps=steps)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu"); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42); p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.threads<1: p.error("positive threads required")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           *[":(exclude)scripts/research/"+s for s in ("rsnn_legacy_probe.py","rsnn_noise_probe.py",
              "rsnn_noise_replay.py","rsnn_dynamics_probe.py","rsnn_eprop_probe.py",
              "rsnn_eprop_paper_probe.py","rsnn_eprop_train_probe.py")]):
        p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    device=torch.device(a.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        p.error("Unavailable device; no fallback")
    torch.set_num_threads(a.threads); torch.set_default_dtype(DT)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    fix=fixture(SimpleNamespace(batch=7,steps=64,hidden=12,seed=a.seed))
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                imported_harness_sha256={s:hashlib.sha256((Path(__file__).parent/s).read_bytes()).hexdigest()
                    for s in ("rsnn_noise_probe.py","rsnn_noise_replay.py","rsnn_eprop_probe.py")},
                args={**vars(a),"output":str(a.output)},python=sys.version,torch=str(torch.__version__),
                platform=platform.platform(),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                fixture=dict(input_sha256=sha(fix[0]),labels_sha256=sha(fix[1]),initial_sha256=[sha(t) for t in fix[2]]),
                cases={},comparisons={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,separators=(",",":"))+"\n")
        tmp.replace(a.output)
    for mode in ("bellec","frenkel"):
        for frozen in (None,*NAMES):
            base=f"{mode}_{frozen}"
            for enabled in (True,False):
                name=f"{base}_{'graph' if enabled else 'no_grad'}"
                print(name,flush=True)
                try: report["cases"][name]=run_case(a,device,mode,frozen,enabled,fix)
                except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
                gc.collect()
                if device.type=="cuda": torch.cuda.empty_cache()
                save()
            if base+"_graph" in report["cases"] and base+"_no_grad" in report["cases"]:
                try: report["comparisons"][base]=compare(report["cases"][base+"_graph"],report["cases"][base+"_no_grad"])
                except Exception: report["errors"].append(dict(case=base+"_compare",traceback=traceback.format_exc()))
                save()
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
