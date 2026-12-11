#!/usr/bin/env python3
"""P2b: actual two-layer noise/replay, selection and trusted local reload diagnostics.
Synthetic BPTT only; no production modifications, no real data or test evaluation.
"""
import argparse
import hashlib
import importlib
import json
import math
import statistics
import sys
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import Dataset, TensorDataset

from rsnn_noise_probe import L0, ROOT, DT, git, sha, rng, sync, fixture, build, safe, reset_rng
from utils.snn import run_snn
from utils.train_snn import train
from utils.validate_snn import compute_classification_accuracy

class ForbiddenTest(Dataset):
    def __len__(self):
        raise AssertionError("Synthetic test sentinel must not be accessed")
    def __getitem__(self, index):
        raise AssertionError("Synthetic test sentinel must not be accessed")

def weights(layers):
    return [sha(layers[0].ff_weights),sha(layers[0].rec_weights),sha(layers[1].ff_weights)]

def trace_hashes(output):
    out,recs=output
    return [sha(out),*[sha(t) for t in recs]]

def record_normal(fn):
    original=torch.normal
    samples=[]
    def wrapper(*args,**kw):
        value=original(*args,**kw)
        samples.append(dict(value=float(value.item()),shape=list(value.shape),
                            device=str(value.device),mean=float(kw["mean"].item()),
                            std=float(kw["std"].item())))
        return value
    with patch.object(torch,"normal",side_effect=wrapper):
        result=fn()
    return result,samples

def corr(a,b):
    if len(a)!=len(b) or len(a)<2: return None
    am,bm=statistics.mean(a),statistics.mean(b)
    da=[x-am for x in a]; db=[x-bm for x in b]
    d=math.sqrt(sum(x*x for x in da)*sum(x*x for x in db))
    return sum(x*y for x,y in zip(da,db))/d if d else None

@torch.no_grad()
def distribution(args,device,fix):
    layers,_,p,x,_,_=build(args,device,"bptt",10.,fix)
    reset_rng(args.seed)
    start=rng(device)
    recorded=[]
    for j in range(args.sequences):
        result,draws=record_normal(lambda:run_snn(x,layers,p))
        if len(draws)!=2*args.steps:
            raise RuntimeError(f"Expected {2*args.steps} draws, got {len(draws)}")
        recorded.append(dict(draws=draws,trace_hashes=trace_hashes(result)))
    end=rng(device)
    # Replay first forward, without instrumentation, from same seed.
    reset_rng(args.seed)
    unwrapped=trace_hashes(run_snn(x,layers,p))
    unwrapped_rng=rng(device)
    reset_rng(args.seed)
    wrapped,draws=record_normal(lambda:run_snn(x,layers,p))
    wrapped_rng=rng(device)
    t=args.steps
    hidden=[[d["value"] for d in a["draws"][:t]] for a in recorded]
    out=[[d["value"] for d in a["draws"][t:]] for a in recorded]
    def moments(seqs):
        vals=[x for s in seqs for x in s]
        return dict(n=len(vals),mean=statistics.mean(vals),std=statistics.stdev(vals),
                    min=min(vals),max=max(vals),lag1=corr(
                        [x for s in seqs for x in s[:-1]],[x for s in seqs for x in s[1:]]),
                    nonpositive=sum(v<=0 for v in vals))
    return dict(expected_mean=1.,expected_std=.1,initial_rng=start,final_rng=end,
                hidden=moments(hidden),readout=moments(out),
                cross_layer_same_t=corr([x for s in hidden for x in s],[x for s in out for x in s]),
                replay_draws_exact=draws==recorded[0]["draws"],
                replay_wrapped_exact=trace_hashes(wrapped)==recorded[0]["trace_hashes"],
                replay_unwrapped_exact=unwrapped==recorded[0]["trace_hashes"],
                wrapped_unwrapped_rng_equal=wrapped_rng==unwrapped_rng,
                records=recorded,
                note="Readout and hidden call order from L0 run_snn; pass-through instrumentation, no injected samples. Correlations descriptive, no formal independence proof.")

def selected_path(args,device,fix,noise,folder):
    layers,_,p,_,_,_=build(args,device,"bptt",noise,fix)
    p.update(batch_size=args.batch,epochs=1,learning_rate=.07944159,
             letters=list("GHIJKL"),reg_spikes=.0015,reg_neurons=.01,
             debug=False,early_stop_epochs=0,train_eval_interval=0,
             evaluation_metric="expected_accuracy",random_tie_breaking=True,
             strict_training=True)
    # Synthetic validation differs from training; no test dataset is read.
    train_data=TensorDataset(fix[0],fix[1])
    val_data=TensorDataset(fix[0].flip(1).contiguous(),fix[1].roll(1))
    reset_rng(args.seed)
    loss,acc,selected=train(p,train_data,layers,dataset_test=ForbiddenTest(),
                            dataset_validation=val_data)
    sync(device)
    def eval_model(model,metric):
        cfg={**p,"evaluation_metric":metric}
        reset_rng(args.seed)
        before=rng(device)
        (score,_,_),draws=record_normal(lambda:compute_classification_accuracy(
            val_data,model,cfg,return_predictions=False))
        return dict(accuracy=float(score),draws=draws,before=before,after=rng(device))
    def info(model):
        return dict(std=[m.weight_variance for m in model],weight_hashes=weights(model),
                    expected_eval=eval_model(model,"expected_accuracy"),
                    legacy_eval=eval_model(model,"legacy_accuracy"))
    # This file is created by this invocation, never loads an uploaded pickle.
    path=folder/f"selected_{noise}.pt"
    torch.save(selected,path)
    trusted=torch.load(path,map_location=device,weights_only=False)
    result=dict(noise_percent=noise,training_loss=loss,training_accuracy=acc,
                final=info(layers),selected=info(selected),trusted_reload=info(trusted),
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # Exercise actual legacy inference entry point separately; do not mask errors.
    try:
        cli=importlib.import_module("scripts.braille_reading_rsnn")
        loaded=cli._prepare_layers_for_inference(path,p)
        result["cli_reload"]=dict(status="ok",model=info(loaded))
    except Exception:
        result["cli_reload"]=dict(status="exception",traceback=traceback.format_exc())
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--steps",type=int,default=256)
    p.add_argument("--hidden",type=int,default=12)
    p.add_argument("--sequences",type=int,default=16)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if min(a.threads,a.batch,a.hidden,a.steps,a.sequences)<1 or a.steps<2:
        p.error("positive dimensions and at least two timesteps")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           ":(exclude)scripts/research/rsnn_legacy_probe.py",
           ":(exclude)scripts/research/rsnn_noise_probe.py",
           ":(exclude)scripts/research/rsnn_noise_replay.py"):
        p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    device=torch.device(a.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        p.error("Unavailable device; no fallback")
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(DT)
    reset_rng(a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    fix=fixture(a)
    report=dict(schema_version=1,status="RUNNING",legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                imported_harness_sha256=hashlib.sha256((Path(__file__).parent/"rsnn_noise_probe.py").read_bytes()).hexdigest(),
                args={**vars(a),"output":str(a.output)},torch=str(torch.__version__),python=sys.version,
                fixture=dict(input_sha256=sha(fix[0]),labels_sha256=sha(fix[1]),initial_sha256=[sha(w) for w in fix[2]]),
                cases={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),indent=2,allow_nan=False)+"\n")
        tmp.replace(a.output)
    def case(name,fn):
        print(name,flush=True)
        try: report["cases"][name]=fn()
        except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
        save()
    case("two_layer_noise",lambda:distribution(a,device,fix))
    with tempfile.TemporaryDirectory(prefix="rsnn_p2b_checkpoint_",dir=a.output.parent) as tmp:
        for noise in (None,0.,10.):
            case(f"selection_{noise}",lambda n=noise:selected_path(a,device,fix,n,Path(tmp)))
    report["status"]="ERROR" if report["errors"] else "COMPLETE"
    save()
    print(a.output,flush=True)
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
