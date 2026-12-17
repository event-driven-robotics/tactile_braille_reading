#!/usr/bin/env python3
"""D05–D07: immediate-predecessor comparisons and native RNG isolation evidence.

No held-out evaluation. All old implementation modules are read from the
pinned Git object, never checked out or installed over current code.
"""
import argparse
import gc
import importlib
import json
import platform
import sys
import statistics
import tempfile
import time
import traceback
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from rsnn_noise_probe import git, fixture, rng, safe, sha, sync, snapshot, update
from rsnn_realistic_profile import file_hash, memory, gpu_status
from rsnn_p3_data_probe import prepare
from rsnn_noise_replay import ForbiddenTest
import rsnn_learning_precision_probe as builder
from utils import neuron_models as neurons, snn, validate_snn as validation
from utils.rsnn_rng import RNGStreams, rng_scope, evaluation_params

training = importlib.import_module("utils.train_snn")
PREDECESSOR="f1cbb870b9f8327b1c81c9e3682ef6cb91338bf0"
MODES=(("bptt_linear","bptt",True),("bptt_exponential","bptt",False),
       ("bellec","bellec",False),("frenkel","frenkel",False))
ALLOWED={"utils/rsnn_rng.py","utils/neuron_models.py","utils/snn.py",
         "utils/train_snn.py","utils/validate_snn.py","utils/classification_metrics.py",
         "scripts/braille_reading_rsnn.py","utils/nni_braille_reading_rsnn.py",
         "scripts/monitor_controlled_rsnn.py","scripts/tests/test_rsnn_rng_contract.py",
         "scripts/research/rsnn_p3_rng_probe.py"}


def prior_module(name):
    path=f"utils/{name}.py"
    module=types.ModuleType(f"utils._predecessor_{name}")
    module.__package__="utils"
    module.__file__=path
    exec(compile(git("show",f"{PREDECESSOR}:{path}"),path,"exec"),module.__dict__)
    return module


def implementations():
    n,s,v,t=[prior_module(name) for name in ("neuron_models","snn","validate_snn","train_snn")]
    s.quantize_weight=n.quantize_weight
    v.run_snn=s.run_snn
    v.compute_winning_neuron=s.compute_winning_neuron
    t.run_snn=s.run_snn
    t.compute_winning_neuron=s.compute_winning_neuron
    t.compute_classification_accuracy=v.compute_classification_accuracy
    for name in ("feedforward_layer","recurrent_layer","ste_fn","quantize_weight"):
        setattr(t,name,getattr(n,name))
    return {"predecessor":SimpleNamespace(neurons=n,snn=s,validation=v,training=t),
            "corrected":SimpleNamespace(neurons=neurons,snn=snn,validation=validation,training=training)}


def model(impl,device,mode,linear,fix,cfg,noise,soft):
    torch.manual_seed(cfg.seed)
    with patch.object(builder,"feedforward_layer",impl.neurons.feedforward_layer), \
         patch.object(builder,"recurrent_layer",impl.neurons.recurrent_layer):
        obj=builder.build(device,torch.float32,mode,linear,fix,cfg)
    layers,w,p,*_=obj
    for layer in layers:
        layer.weight_variance=None if noise is None else layer.spike_threshold*noise/100
        layer.soft_reset=soft
    p["soft_reset"]=soft
    return obj


def copy_arm(impl,device,fix,cfg,repeats):
    layers,w,p,x,y,opt=model(impl,device,"bptt",False,fix,cfg,20.,True)
    w[1].requires_grad_(False)
    with torch.no_grad(): impl.snn.run_snn(x,layers,p)
    rows=[]
    for i in range(repeats+1):
        sync(device)
        before=rng(device)
        start=time.perf_counter()
        clone=impl.training.copy_layers(layers)
        sync(device)
        elapsed=time.perf_counter()-start
        after=rng(device)
        cw=[clone[0].ff_weights,clone[0].rec_weights,clone[1].ff_weights]
        assert [sha(a) for a in w]==[sha(a) for a in cw]
        assert all(a.data_ptr()!=b.data_ptr() for a,b in zip(w,cw))
        rows.append(dict(index=i,warmup=i==0,seconds=elapsed,before=before,after=after,
                         std=[m.weight_variance for m in clone],
                         flags=[t.requires_grad for t in cw]))
    # Compare replayed original and selected copies with the same initial CPU RNG.
    traces=[]
    for layers_to_run in (layers,clone):
        torch.manual_seed(cfg.seed)
        with torch.no_grad():
            o,r=impl.snn.run_snn(x,layers_to_run,p)
        traces.append([sha(o),*[sha(t) for t in r]])
    return dict(rows=rows,median_seconds=statistics.median(r["seconds"] for r in rows[1:]),
                original_std=[m.weight_variance for m in layers],
                original_flags=[t.requires_grad for t in w],
                replay_hashes=traces,replay_exact=traces[0]==traces[1])


def train_arm(impl,device,mode_config,metric,stress,native=False):
    name,mode,linear=mode_config
    cfg=SimpleNamespace(batch=4,steps=32,hidden=12,seed=42)
    f=fixture(SimpleNamespace(batch=7,steps=cfg.steps,hidden=cfg.hidden,seed=cfg.seed))
    layers,w,p,_,_,_=model(impl,device,mode,linear,f,cfg,20.,True)
    ds=TensorDataset(f[0].float(),f[1])
    va=TensorDataset(f[0].flip(1).contiguous().float(),f[1].roll(1))
    p.update(batch_size=4,epochs=3,learning_rate=.03,letters=list("GHIJKL"),
             reg_spikes=.0015,reg_neurons=.01,debug=False,early_stop_epochs=0,
             train_eval_interval=1 if stress else 0,evaluation_metric=metric,
             random_tie_breaking=True,strict_training=True,weight_telemetry=True,
             rng_master_seed=42)
    original_forward=impl.training.run_snn
    original_step=torch.optim.Adamax.step
    original_normal=torch.normal
    batches=[]; steps=[]; noise=[]
    def forward(*a,**kw):
        draws=[]
        def record(*args,**kwargs):
            v=original_normal(*args,**kwargs)
            draws.append(float(v))
            return v
        with patch.object(torch,"normal",record):
            out,recs=original_forward(*a,**kw)
        batches.append([sha(kw["inputs"]),sha(out),*[sha(t) for t in recs]])
        noise.append(draws)
        return out,recs
    def step(opt,*args,**kwargs):
        ts=[t for group in opt.param_groups for t in group["params"]]
        gradients=[sha(t.grad) for t in ts]
        assert all(bool(torch.isfinite(t.grad).all()) for t in ts)
        result=original_step(opt,*args,**kwargs)
        assert all(bool(torch.isfinite(t).all()) for t in ts)
        steps.append([gradients,[sha(t) for t in ts]])
        return result
    def callback(row):
        if stress:
            copied=impl.training.copy_layers(layers)
            q=evaluation_params(p,"extra_diagnostic")
            impl.validation.compute_classification_accuracy(va,copied,q,diagnostics={})
            impl.validation.get_network_activity(va,layers,q)
    def loader(*a,**kw):
        kw.update(num_workers=0,pin_memory=False)
        return DataLoader(*a,**kw)
    from contextlib import ExitStack
    torch.manual_seed(cfg.seed)
    before=rng(device)
    sync(device)
    started=time.perf_counter()
    with ExitStack() as stack:
        stack.enter_context(patch.object(impl.training,"run_snn",forward))
        stack.enter_context(patch.object(torch.optim.Adamax,"step",step))
        if not native:
            stack.enter_context(patch.object(impl.training,"DataLoader",loader))
            stack.enter_context(patch.object(impl.validation,"DataLoader",loader))
        losses,accuracy,best=impl.training.train(
            p,ds,layers,dataset_test=ForbiddenTest(),dataset_validation=va,
            metric_history={},epoch_callback=callback)
    sync(device)
    elapsed=time.perf_counter()-started
    assert len(steps)==len(batches)==6 and len(losses)==3
    assert all(len(d)==cfg.steps*(2 if mode=="bptt" else 1) for d in noise)
    bw=[best[0].ff_weights,best[0].rec_weights,best[1].ff_weights]
    result=dict(initial_shape=[list(t.shape) for t in w],losses=losses,
                accuracy=accuracy,batches=batches,steps=steps,noise=noise,
                best=[sha(t) for t in bw],best_std=[m.weight_variance for m in best],
                best_flags=[t.requires_grad for t in bw],final=[sha(t) for t in w],
                private_state=p.get("rng_training_state"))
    for t in w: t.grad=None
    return dict(mode=name,metric=metric,stress=stress,native_workers=native,
                seconds=elapsed,before=before,after=rng(device),scientific=result)


def comparison(a,b):
    return {key:a["scientific"][key]==b["scientific"][key] for key in a["scientific"]}


def full_batch(impl,device,mode_config,fix,cfg,corrected):
    name,mode,linear=mode_config
    gc.collect()
    if device.type=="cuda":
        sync(device)
        torch.cuda.empty_cache()
    obj=model(impl,device,mode,linear,fix,cfg,10.,False)
    layers,w,p,_,_,opt=obj
    initial=[sha(t) for t in w]
    torch.manual_seed(cfg.seed)
    before=rng(device)
    g=torch.Generator(device="cpu")
    g.set_state(torch.get_rng_state())
    if device.type=="cuda":
        sync(device)
        torch.cuda.reset_peak_memory_stats(device)
    if corrected:
        with rng_scope(noise=g):
            timing,loss,out,recs=update(obj,device,mode)
    else:
        timing,loss,out,recs=update(obj,device,mode)
    after=rng(device)
    mem=memory(device)
    scientific=snapshot(obj,loss,out,recs)
    scientific["hidden_refractory"]=sha(layers[0].refractory_rec)
    scientific["readout_refractory"]=sha(layers[1].refractory_rec) if mode=="bptt" else None
    assert bool(torch.isfinite(loss).all()) and bool(torch.isfinite(out).all())
    assert all(bool(torch.isfinite(t).all()) for t in recs)
    assert all(bool(torch.isfinite(t).all()) and bool(torch.isfinite(t.grad).all()) for t in w)
    assert all(bool(torch.isfinite(v).all()) for t in w for v in opt.state[t].values() if torch.is_tensor(v))
    for t in w: t.grad=None
    return dict(initial=initial,before=before,after=after,private_noise_after=sha(g.get_state()),
                timing=timing,memory=mem,scientific=scientific)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device",default="cpu")
    a.add_argument("--trusted-encoded",type=Path)
    a.add_argument("--repeats",type=int,default=3)
    a.add_argument("--copy-repeats",type=int,default=20)
    a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    if min(p.repeats,p.copy_repeats)<1: a.error("positive repeat counts required")
    if git("status","--porcelain"): a.error("Use a clean checkout")
    changed=git("diff","--name-only",PREDECESSOR,"HEAD","--","utils","scripts",
                "requirements.txt","pyproject.toml").splitlines()
    if set(changed)-ALLOWED: a.error(f"Unexpected scoped differences: {set(changed)-ALLOWED}")
    device=torch.device(p.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        a.error("Unavailable device; no fallback")
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    p.output.parent.mkdir(parents=True,exist_ok=True)
    with p.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",predecessor=PREDECESSOR,head=git("rev-parse","HEAD"),
        blobs={path:git("rev-parse",f"HEAD:{path}") for path in sorted(ALLOWED)},
        harness_sha256=file_hash(Path(__file__)),
        imported_harness_sha256={s:file_hash(Path(__file__).parent/s) for s in
            ("rsnn_noise_probe.py","rsnn_learning_precision_probe.py","rsnn_p3_data_probe.py",
             "rsnn_realistic_profile.py","rsnn_data_impact_probe.py","rsnn_index_probe.py","rsnn_noise_replay.py")},
        device=str(device),torch=str(torch.__version__),python=sys.version,
        numpy=np.__version__,platform=platform.platform(),
        tf32=torch.backends.cuda.matmul.allow_tf32,matmul_precision=torch.get_float32_matmul_precision(),
        gpu_before=gpu_status() if device.type=="cuda" else None,
        args={**vars(p),"output":str(p.output),"trusted_encoded":str(p.trusted_encoded) if p.trusted_encoded else None},
        copies={},training=[],native_workers=[],full_batch={},errors=[])
    def save():
        tmp=p.output.with_suffix(p.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(p.output)
    try:
        impl=implementations()
        cfg=SimpleNamespace(batch=128,steps=64,hidden=12,seed=42)
        fix=fixture(cfg)
        # Native constructor and copy cost at realistic layer dimensions.
        for variant in impl:
            report["copies"][variant]=copy_arm(impl[variant],device,fix,cfg,p.copy_repeats)
            save()
        c=report["copies"]["corrected"]
        assert c["replay_exact"]
        assert all(r["before"]==r["after"] and r["std"]==c["original_std"]
                   and r["flags"]==c["original_flags"] for r in c["rows"])
        for config in MODES:
            for metric in ("legacy_accuracy","expected_accuracy"):
                for variant in impl:
                    print(f"{config[0]} {metric} {variant}: training cadence pair",flush=True)
                    a=train_arm(impl[variant],device,config,metric,False)
                    b=train_arm(impl[variant],device,config,metric,True)
                    eq=comparison(a,b)
                    report["training"].append(dict(variant=variant,base=a,stress=b,equal=eq))
                    save()
                    if variant=="corrected":
                        assert all(eq.values()),eq
                        assert a["before"]==a["after"] and b["before"]==b["after"]
                        assert a["scientific"]["best_std"]==[.2,.2]
                        assert a["scientific"]["best_flags"]==[True,True,True]
        # Native four-worker loader check on BPTT and e-prop representative modes.
        for config in (MODES[1],MODES[3]):
            a=train_arm(impl["corrected"],device,config,"expected_accuracy",False,True)
            b=train_arm(impl["corrected"],device,config,"expected_accuracy",True,True)
            eq=comparison(a,b)
            report["native_workers"].append(dict(base=a,stress=b,equal=eq)); save()
            assert all(eq.values()) and a["before"]==a["after"] and b["before"]==b["after"]
        if p.trusted_encoded:
            with tempfile.TemporaryDirectory(prefix="rsnn_p3_rng_",dir=p.output.parent) as tmp:
                ds,meta=prepare(p.trusted_encoded,Path(tmp),16)
            report["data"]=meta; save()
            x=ds["canonical"]["train"].tensors[0][:128].clone()
            y=ds["canonical"]["train"].tensors[1][:128].clone()
            g=torch.Generator(device="cpu").manual_seed(42)
            w=[torch.randn((12,24),generator=g,dtype=torch.float64)/24**.5,
               torch.randn((12,12),generator=g,dtype=torch.float64)*.02/12**.5,
               torch.randn((6,12),generator=g,dtype=torch.float64)/12**.5]
            cfg=SimpleNamespace(batch=128,steps=3700,hidden=12,seed=42)
            fix=(x,y,w)
            for config in MODES:
                pairs=[]
                row=dict(input=sha(x),labels=sha(y),pairs=pairs)
                report["full_batch"][config[0]]=row
                for i in range(p.repeats+1):
                    pair={}
                    order=("predecessor","corrected") if i%2 else ("corrected","predecessor")
                    for variant in order:
                        print(f"{config[0]} {variant} full batch {i}",flush=True)
                        pair[variant]=full_batch(impl[variant],device,config,fix,cfg,variant=="corrected")
                    a,b=pair["predecessor"],pair["corrected"]
                    pairs.append(dict(index=i,warmup=i==0,order=order,**pair))
                    save()
                    assert a["initial"]==b["initial"] and a["before"]==b["before"]
                    assert a["scientific"]==b["scientific"]
                    assert b["before"]==b["after"] and a["after"]["cpu"]==b["private_noise_after"]
                    assert a["before"]["cpu"]!=a["after"]["cpu"]
                row["median_seconds"]={variant:{
                    phase:statistics.median(r[variant]["timing"][phase] for r in pairs[1:])
                    for phase in ("forward","gradient","optimizer","total")} for variant in impl}
                save()
        report["status"]="COMPLETE"
    except Exception:
        report["status"]="ERROR"
        report["errors"].append(traceback.format_exc())
    finally:
        report["gpu_after"]=gpu_status() if device.type=="cuda" else None
        save()
    return int(report["status"]!="COMPLETE")


if __name__=="__main__":
    raise SystemExit(main())
