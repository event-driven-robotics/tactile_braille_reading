#!/usr/bin/env python3
"""P2g remaining synthetic audit cases, no actual held-out evaluation."""
import argparse
import importlib
import json
import logging
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch.utils.data import TensorDataset
from rsnn_noise_probe import L0, git, safe, sha, rng, fixture
from rsnn_realistic_profile import file_hash
from rsnn_learning_precision_probe import build
from rsnn_noise_replay import ForbiddenTest
from rsnn_monitoring_probe import loader, evaluate, capture
from utils import validate_snn as validation
from utils.snn import run_snn
from utils.neuron_models import quantize_weight

TRAIN=importlib.import_module("utils.train_snn")
CFG=SimpleNamespace(batch=4,steps=64,hidden=12,seed=42)

def setup(device,mode="bptt"):
    fix=fixture(SimpleNamespace(batch=7,steps=64,hidden=12,seed=42))
    layers,w,p,_,_,_=build(device,torch.float32,mode,False,fix,CFG)
    data=TensorDataset(fix[0].float(),fix[1])
    val=TensorDataset(fix[0].flip(1).contiguous().float(),fix[1].roll(1))
    p.update(batch_size=4,epochs=1,learning_rate=.07944159,letters=list("GHIJKL"),
             reg_spikes=.0015,reg_neurons=.01,debug=False,early_stop_epochs=0,
             train_eval_interval=0,evaluation_metric="expected_accuracy",
             random_tie_breaking=False,strict_training=True)
    return layers,w,p,data,val

def debug_case(device):
    layers,w,p,data,val=setup(device)
    p["debug"]=True
    history={}; first={}; messages=[]
    original=TRAIN.run_snn
    step=torch.optim.Adamax.step
    def forward(*args,**kw):
        out,recs=original(*args,**kw)
        if not first:
            z=recs[1].detach().clone()
            q=quantize_weight(w[2].detach(),8)
            first.update(hidden=z,master_before=w[2].detach().clone(),
                         effective_before=q.detach().clone(),
                         input_shape=list(kw["inputs"].shape))
        return out,recs
    def observed_step(opt,*args,**kw):
        result=step(opt,*args,**kw)
        if "master_after" not in first: first["master_after"]=w[2].detach().clone()
        return result
    class Handler(logging.Handler):
        def emit(self,record): messages.append(record.getMessage())
    logger=logging.Logger("rsnn_p2g_debug",level=logging.DEBUG)
    logger.addHandler(Handler())
    torch.manual_seed(42)
    with patch.object(TRAIN,"logger",logger),patch.object(TRAIN,"run_snn",forward),patch.object(torch.optim.Adamax,"step",observed_step):
        loss,acc,_=TRAIN.train(p,data,layers,dataset_test=ForbiddenTest(),dataset_validation=val,
                              metric_history=history)
    z=first["hidden"]
    def vals(t): return t.detach().cpu().tolist()
    legacy_h2=torch.einsum("abc,cd->abd",z,first["master_after"].t())
    correct_h2=torch.einsum("abc,cd->abd",z,first["effective_before"].t())
    return dict(loss=loss,accuracy=acc,history=history,input_shape=first["input_shape"],
        logged=[m for m in messages if "Spike count distribution" in m or "Input current (h2)" in m],
        legacy_hidden_mean=vals(z.sum(0).mean(0)),correct_hidden_mean=vals(z.sum(1).mean(0)),
        legacy_projection_mean=vals(legacy_h2.mean((0,1))),correct_projection_mean=vals(correct_h2.mean((0,1))),
        legacy_projection_hash=sha(legacy_h2),correct_projection_hash=sha(correct_h2),
        max_projection_difference=float((legacy_h2-correct_h2).abs().max()))

def trace_case(device,mode,policy):
    layers,w,p,data,val=setup(device,mode)
    for layer in layers: layer.weight_variance=.3
    p.update(evaluation_metric="legacy_accuracy" if policy=="legacy" else "expected_accuracy",
             delayed_output=8 if mode!="bptt" else None)
    outputs=[]; draws=[]
    orig_normal=torch.normal
    def normal(*a,**kw):
        v=orig_normal(*a,**kw); draws.append(float(v.item())); return v
    def forward(*a,**kw):
        out,recs=run_snn(*a,**kw)
        outputs.append((out.detach().cpu().clone(),recs[1].detach().cpu().clone()))
        return out,recs
    torch.manual_seed(42)
    start=rng(device)
    with patch.object(validation,"DataLoader",loader),patch.object(validation,"run_snn",forward),patch.object(torch,"normal",normal):
        ev=evaluate(data,layers,p)
        eval_rng=rng(device)
        first=outputs.copy(); first_draws=draws.copy(); outputs.clear(); draws.clear()
        if policy=="intervening_rng": torch.rand(31)
        validation.get_network_activity(data,layers,p)
    a,b=[torch.cat([r[0] for r in records]) for records in (first,outputs)]
    ah,bh=[torch.cat([r[1] for r in records]) for records in (first,outputs)]
    k=p["delayed_output"]
    scores=b[:,-k:,:].sum(1) if k else b.sum(1)
    return dict(policy=policy,mode=mode,evaluation=ev,initial_rng=start,after_eval_rng=eval_rng,
        eval_draws=first_draws,trace_draws=draws,draws_equal=first_draws==draws,
        eval_output_hash=sha(a),trace_output_hash=sha(b),
        eval_hidden_hash=sha(ah),trace_hidden_hash=sha(bh),
        output_differing_entries=int((a!=b).sum()),hidden_differing_entries=int((ah!=bh).sum()),
        trace_predictions=scores.argmax(1).tolist(),
        prediction_mismatches=int((scores.argmax(1)!=torch.tensor(ev["predictions"])).sum()))

def early_stop(device,name,schedule):
    layers,w,p,data,val=setup(device)
    p.update(epochs=4,early_stop_epochs=2,early_stop_threshold=20.,
             train_eval_interval=1,evaluation_metric="legacy_accuracy")
    calls=[]
    def evaluation(*a,**kw):
        ds=kw["dataset"] if "dataset" in kw else a[0]
        if ds is data:
            i=sum(c["split"]=="train" for c in calls)
            v=schedule[i]
            calls.append(dict(split="train",epoch=i+1,accuracy=v))
        elif ds is val:
            v=.25; calls.append(dict(split="validation",accuracy=v))
        else: raise AssertionError("Unexpected evaluation dataset")
        return v,[],[]
    torch.manual_seed(42)
    with patch.object(TRAIN,"compute_classification_accuracy",evaluation):
        loss,acc,_=TRAIN.train(p,data,layers,dataset_test=ForbiddenTest(),dataset_validation=val)
    return dict(name=name,schedule=schedule,completed_epochs=len(loss),calls=calls,
                threshold=1/6+.2,loss=loss,accuracy=acc)

def hpo_case():
    from utils.nni_training_param_optimization_backbone import aggregate_metrics
    base=dict(validation_accuracy=.4,training_accuracy=.5,training_loss=1.2)
    variants={"valid_low":{**base,"test_accuracy":.1},"valid_high":{**base,"test_accuracy":.9},
              "missing":base,"nan":{**base,"test_accuracy":float("nan")},
              "out_of_range":{**base,"test_accuracy":1.1}}
    return {k:capture(lambda:aggregate_metrics([r],1)) for k,r in variants.items()}

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device",default="cpu"); a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",":(exclude)scripts/research/**"):
        a.error("Production differs from L0")
    if git("status","--porcelain"): a.error("Use a clean checkout")
    device=torch.device(p.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        a.error("Unavailable device; no fallback")
    torch.set_num_threads(2); torch.set_default_dtype(torch.float32)
    p.output.parent.mkdir(parents=True,exist_ok=True)
    with p.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",legacy=L0,head=git("rev-parse","HEAD"),
        harness_sha256=file_hash(Path(__file__)),device=str(device),torch=str(torch.__version__),
        cases={},errors=[])
    def save():
        tmp=p.output.with_suffix(p.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(p.output)
    def case(name,fn):
        print(name,flush=True)
        try: report["cases"][name]=fn()
        except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
        save()
    case("debug",lambda:debug_case(device))
    for mode in ("bptt","bellec","frenkel"):
        for policy in ("expected","legacy","intervening_rng"):
            case(f"trace_{mode}_{policy}",lambda:trace_case(device,mode,policy))
    for name,schedule in (("improving_below",[.1,.3,.5,.5]),("declining_above",[.8,.4,.1,.1]),
            ("below_after_window",[.5,.5,.1,.1]),("equal_threshold",[.1,1/6+.2,.1,.1])):
        case(name,lambda:early_stop(device,name,schedule))
    case("hpo_aggregate",hpo_case)
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))
if __name__=="__main__":
    raise SystemExit(main())
