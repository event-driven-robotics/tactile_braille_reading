#!/usr/bin/env python3
"""P2f.3 synthetic evaluation failure, trace consistency and reporting probes."""
import argparse
import hashlib
import json
import logging
import platform
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from rsnn_noise_probe import L0, git, safe, fixture, sha, rng
from rsnn_learning_precision_probe import build
from utils import validate_snn as validation
from utils.snn import run_snn
from utils.classification_metrics import classification_window, expected_correctness
from scripts.create_circuit_level_spk_file import (load_spike_records, neuron_id_map,
    infer_timing_header_values, write_circuit_spike_file)

CFG=SimpleNamespace(batch=4,steps=64,hidden=12,seed=42)
MODES=("bptt","bellec","frenkel")

def loader(*a,**kw):
    # Deterministic lightweight diagnostic, not a production worker benchmark.
    kw.update(num_workers=0,pin_memory=False)
    return DataLoader(*a,**kw)

def capture(fn):
    try: return dict(status="ok",result=fn())
    except Exception as e: return dict(status="exception",type=type(e).__name__,message=str(e))

def evaluate(ds,layers,p,diagnostics=False):
    m={} if diagnostics else None
    acc,truth,pred=validation.compute_classification_accuracy(ds,layers,p,diagnostics=m)
    return dict(accuracy=float(acc),truth=np.concatenate(truth).tolist() if truth else [],
                predictions=np.concatenate(pred).tolist() if pred else [],metrics=m)

def fault_cases(device,mode):
    # Three batches [2,2,1], only middle batch fails or contains nonfinite activity.
    # All clean samples are correct; skipped middle batch would falsely look perfect.
    x=torch.zeros((5,2,2),dtype=torch.float32)
    y=torch.tensor([0,0,1,1,0])
    x[:,0,0]=torch.arange(5)
    ds=TensorDataset(x,y)
    cases=[]
    for fault in ("none","exception","readout_nan","hidden_voltage_nan","hidden_spike_nan"):
        for metric,strict,diagnostics in (("legacy_accuracy",False,False),
                ("legacy_accuracy",True,False),("legacy_accuracy",False,True),
                ("expected_accuracy",False,False),("expected_accuracy",False,True)):
            seen=[]
            def fake(inputs,layers,params):
                ids=inputs[:,0,0].long()
                seen.extend(ids.cpu().tolist())
                bad=bool((ids==2).any())
                if bad and fault=="exception": raise RuntimeError("Injected middle-batch failure")
                target=y[ids.cpu()].to(device)
                logits=torch.nn.functional.one_hot(target,2).float()[:,None,:].expand(-1,2,-1).clone()
                hidden=torch.zeros((len(ids),2,3),device=device)
                v=hidden.clone()
                if bad and fault=="readout_nan": logits[0,0,0]=float("nan")
                if bad and fault=="hidden_voltage_nan": v[0,0,0]=float("nan")
                if bad and fault=="hidden_spike_nan": hidden[0,0,0]=float("nan")
                out=torch.softmax(logits,dim=2) if mode!="bptt" else logits
                return out,[v,hidden,logits]
            p=dict(device=device,batch_size=2,eprop=mode!="bptt",delayed_output=None,
                   random_tie_breaking=False,evaluation_metric=metric,strict_training=strict)
            with patch.object(validation,"DataLoader",loader),patch.object(validation,"run_snn",fake):
                observed=capture(lambda:evaluate(ds,[],p,diagnostics))
            cases.append(dict(fault=fault,metric=metric,strict=strict,diagnostics=diagnostics,
                              samples_attempted=seen,observed=observed))
    return cases

def trace_case(device,mode,noise,fix,folder):
    layers,w,p,x,y,opt=build(device,torch.float32,mode,False,fix,CFG)
    # Seven records including a partial final batch. Original actual L0 forward.
    ds=TensorDataset(torch.cat((fix[0],fix[0][:3].flip(1)),0).float(),
                     torch.cat((fix[1],fix[1][:3]),0))
    p.update(batch_size=4,evaluation_metric="expected_accuracy",random_tie_breaking=False,
             strict_training=True,delayed_output=8 if mode!="bptt" else None)
    for layer in layers:
        layer.weight_variance=noise
    records=[]
    def record(*a,**kw):
        out,recs=run_snn(*a,**kw)
        records.append(dict(output=out.detach().cpu().clone(),
            hidden=recs[1].detach().cpu().clone(),
            hidden_ref=layers[0].refractory_rec.detach().cpu().clone()))
        return out,recs
    torch.manual_seed(42)
    before=rng(device)
    with patch.object(validation,"DataLoader",loader),patch.object(validation,"run_snn",record):
        ev=evaluate(ds,layers,p,True)
        after_eval=rng(device)
        eval_records=records.copy(); records.clear()
        arrays=validation.get_network_activity(ds,layers,p)
        after_trace=rng(device)
    ev_out=torch.cat([r["output"] for r in eval_records])
    ev_hidden=torch.cat([r["hidden"] for r in eval_records])
    saved=[np.concatenate(a,axis=0) for a in arrays]
    saved_out=torch.from_numpy(saved[0])
    saved_hidden=torch.from_numpy(saved[1])
    labels=ds.tensors[1]
    ev_scores=classification_window(ev_out,p["delayed_output"]).sum(1)
    saved_scores=classification_window(saved_out,p["delayed_output"]).sum(1)
    # Evaluation score reproduction on CPU from captured probabilities may differ
    # at roundoff on CUDA; compare recorded winners and exact output hashes separately.
    winners=saved_scores.argmax(1)
    archive=folder/"synthetic_traces.npz"
    np.savez_compressed(archive,spk_rec_readout_test=saved[0],spk_rec_hidden_test=saved[1])
    exported=load_spike_records(archive)
    z=exported[0][1]
    path=folder/"synthetic_output.txt"
    write_circuit_spike_file(z,neuron_id_map([z.shape[2]])[0],0,path,
        "synthetic","synthetic",infer_timing_header_values({"time_step":.001},z.shape[1]))
    lines=path.read_text().splitlines()
    start=next(i for i,s in enumerate(lines) if s.startswith("TIME"))+1
    return dict(noise_std=noise,mode=mode,evaluation=ev,eval_batch_sizes=[len(r["output"]) for r in eval_records],
        rng_before=before,rng_after_evaluation=after_eval,rng_after_activity=after_trace,
        output_hash_evaluation=sha(ev_out),output_hash_saved=sha(saved_out),
        hidden_hash_evaluation=sha(ev_hidden),hidden_hash_saved=sha(saved_hidden),
        differing_output_entries=int((ev_out!=saved_out).sum()),
        differing_hidden_entries=int((ev_hidden!=saved_hidden).sum()),
        evaluation_scores=ev_scores.tolist(),saved_scores=saved_scores.tolist(),
        saved_argmax=winners.tolist(),prediction_mismatches=int((winners!=torch.tensor(ev["predictions"])).sum()),
        saved_expected_accuracy=float(expected_correctness(saved_scores,labels).mean()),
        saved_shapes=[list(a.shape) for a in saved],saved_output_min=float(saved[0].min()),
        saved_output_max=float(saved[0].max()),saved_output_binary=bool(np.all((saved[0]==0)|(saved[0]==1))),
        actual_hidden_refractory_shapes=[list(r["hidden_ref"].shape) for r in records],
        returned_arrays_count=len(arrays),exporter_accepted=True,
        exporter_output_event_count=len(lines)-start-z.shape[1],
        positive_output_entries_sample0=int((z[0]>0).sum()))

def masked_master(device,mode,fix):
    layers,w,p,x,y,opt=build(device,torch.float32,mode,False,fix,CFG)
    ds=TensorDataset(fix[0].float(),fix[1])
    p.update(batch_size=4,evaluation_metric="expected_accuracy",random_tie_breaking=False,
             strict_training=True,quantize_weights=1)
    with torch.no_grad(): w[0][0,0]=float("nan")
    with patch.object(validation,"DataLoader",loader):
        result=capture(lambda:evaluate(ds,layers,p,True))
    return dict(master_finite=bool(torch.isfinite(w[0]).all()),observed=result)

def reporting_fixture():
    # Independent deterministic demonstration of legacy aggregation/axis formulas,
    # not a measured actual training-loop result.
    z=torch.tensor([[[1.,0.],[1.,1.],[0.,0.]],[[0.,1.],[0.,0.],[1.,1.]]])
    losses=[1.,3.]; sizes=[4,1]
    return dict(batch_losses=losses,batch_sizes=sizes,legacy_epoch_mean=float(np.mean(losses)),
        sample_weighted_mean=float(np.average(losses,weights=sizes)),
        hidden_spikes=z.tolist(),legacy_debug_mean=z.sum(0).mean(0).tolist(),
        correct_mean_spike_count=z.sum(1).mean(0).tolist())

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device",default="cpu"); a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           ":(exclude)scripts/research/**"): a.error("Production differs from L0")
    if git("status","--porcelain"): a.error("Use a clean checkout")
    device=torch.device(p.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        a.error("Unavailable device; no fallback")
    torch.set_num_threads(2); torch.set_default_dtype(torch.float64); torch.manual_seed(42)
    fix=fixture(CFG)
    p.output.parent.mkdir(parents=True,exist_ok=True)
    with p.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        imported_harness_sha256={s:hashlib.sha256((Path(__file__).parent/s).read_bytes()).hexdigest()
            for s in ("rsnn_noise_probe.py","rsnn_learning_precision_probe.py")},
        device=str(device),python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
        platform=platform.platform(),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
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
    with tempfile.TemporaryDirectory(prefix="rsnn_p2f_monitor_",dir=p.output.parent) as tmp:
        folder=Path(tmp)
        case("reporting_formula",reporting_fixture)
        for mode in MODES:
            case(f"faults_{mode}",lambda:fault_cases(device,mode))
            case(f"masked_master_{mode}",lambda:masked_master(device,mode,fix))
            for noise in (None,.3):
                case(f"trace_{mode}_{noise}",lambda:trace_case(device,mode,noise,fix,folder))
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
