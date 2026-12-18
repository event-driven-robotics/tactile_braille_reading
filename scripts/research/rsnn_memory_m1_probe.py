"""One serial fresh-process two-batch CUDA memory arm, no timing benchmark."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import weakref

import torch
from torch.utils.data import TensorDataset

from scripts.tests.test_rsnn_memory_m1 import freeze,local_loader,pinned_train
from scripts.tests.test_rsnn_rng_contract import training_fixture,ForbiddenTest,weights
from utils import train_snn as training
from utils.rsnn_rng import current_generator


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("baseline","candidate"),required=True)
    parser.add_argument("--mode",choices=("bellec","frenkel"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    device="cuda:0"
    B,T,I,H,C=128,3700,24,12,6
    p,_,_=training_fixture(args.mode,device,20.,"legacy_accuracy",0)
    p.update(epochs=1,batch_size=B,data_steps=T,nb_hidden=H,nb_inputs=I,
             selected_channels=list(range(I//2)),letters=list("ABCDEF"),
             nb_input_copies=1,quantize_weights=8,soft_reset=False,lower_bound=-.5,
             validation=False,return_extended_recs=False,debug=False,
             weight_telemetry=False,train_eval_interval=0)
    g=torch.Generator(device="cpu").manual_seed(765)
    x=torch.randint(0,2,(2*B,T,I),generator=g,dtype=torch.uint8).to(torch.float32)
    y=torch.arange(2*B)%C
    ds=TensorDataset(x,y)
    metrics={}
    orig_forward,orig_train,orig_step=training.run_snn,training.train,torch.optim.Adamax.step
    refs=[]
    records=[]
    steps=[]
    measurements={}
    live=[]

    def memory():
        torch.cuda.synchronize(device)
        return dict(allocated=torch.cuda.memory_allocated(device),
                    reserved=torch.cuda.memory_reserved(device),
                    peak_allocated=torch.cuda.max_memory_allocated(device),
                    peak_reserved=torch.cuda.max_memory_reserved(device))

    def forward(*a,**kw):
        entry=memory()
        prior_alive=[] if not refs else [ref() is not None for ref in refs[-1]]
        if refs:
            assert prior_alive==[args.arm=="baseline"]*4
        live[:]=kw["layers"]
        out,recs=orig_forward(*a,**kw)
        after=memory()
        assert len(recs)==3
        refs.append([weakref.ref(t) for t in (out,*recs)])
        sizes=[t.numel()*t.element_size() for t in (out,*recs)]
        storages={t.untyped_storage().data_ptr():t.untyped_storage().nbytes()
                  for t in (out,*recs)}
        records.append(dict(entry=entry,after_forward=after,prior_alive=prior_alive,
                            logical_bytes=sizes,distinct_storage_bytes=sum(storages.values()),
                            evidence=freeze([out,*recs,current_generator("noise").get_state()])))
        return out,recs

    def step(opt,*a,**kw):
        ws=[w for group in opt.param_groups for w in group["params"]]
        grads=freeze([w.grad for w in ws])
        result=orig_step(opt,*a,**kw)
        steps.append(freeze((grads,ws,opt.state_dict())))
        return result

    def train(*a,**kw):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        measurements["train_entry"]=memory()
        result=selected(*a,**kw)
        measurements["train_exit"]=memory()
        return result

    with patch.object(training,"run_snn",forward),patch.object(training,"DataLoader",local_loader), \
         patch.object(torch.optim.Adamax,"step",step):
        selected=pinned_train() if args.arm=="baseline" else orig_train
        with patch.object(training,"train",train):
            losses,accuracy,best,decays,initial=training.build_and_train(
                params=p,ds_train=ds,ds_test=ForbiddenTest(),ds_validation=None,metric_history=metrics)
    assert len(records)==len(steps)==2
    assert all(ref() is None for group in refs for ref in group)
    evidence=freeze(dict(forwards=[r["evidence"] for r in records],steps=steps,
                         losses=losses,accuracy=accuracy,best=weights(best),decays=decays,
                         initial=initial,metrics=metrics,rng=p["rng_training_state"],
                         initialization_rng=p["rng_initialization_state"]))
    for record in records:
        del record["evidence"]
    result=dict(arm=args.arm,mode=args.mode,B=B,T=T,I=I,H=H,C=C,
                measurements=measurements,batches=records,scientific=evidence,
                note="synchronized boundary diagnostics, one uninterrupted train-scope allocator peak; no timing claim")
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="scientific"},indent=2))


if __name__=="__main__":
    main()
