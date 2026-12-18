"""M3b: one fresh-process CUDA arm, both activity boundaries, no timing benchmark."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import weakref

import torch
from torch.utils.data import TensorDataset

from scripts.tests.test_rsnn_memory_m1 import freeze,local_loader,layer_state
from scripts.tests.test_rsnn_memory_m1b import ForwardObserver
from scripts.tests.test_rsnn_memory_m3b import PredicateObserver,pinned,regions,K
from scripts.tests.test_rsnn_rng_contract import training_fixture,ForbiddenTest,weights
from utils import neuron_models as nm, train_snn as training, snn, rsnn_integrity as ri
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
    orig_train,orig_step=training.train,torch.optim.Adamax.step
    refs=[]
    records=[]
    steps=[]
    measurements={}
    live=[]
    predicate=PredicateObserver()
    native_check=training.check_activity
    selected=args.arm=="candidate"
    assert ri._FINITE_CHUNK_ELEMENTS==K
    def memory():
        torch.cuda.synchronize(device)
        return dict(allocated=torch.cuda.memory_allocated(device),
                    reserved=torch.cuda.memory_reserved(device),
                    peak_allocated=torch.cuda.max_memory_allocated(device),
                    peak_reserved=torch.cuda.max_memory_reserved(device))

    def phase_peak_bounds(entry,after,kind):
        # No peak reset within train: if a new high-water mark was reached
        # inside this phase, its peak is exact. Otherwise report an interval.
        peak="peak_"+kind
        upper=after[peak]
        lower=(upper if upper>entry[peak] else max(entry[kind],after[kind]))
        return dict(lower=lower,upper=upper,exact=lower==upper)

    def forward(*a,**kw):
        entry=memory()
        prior_alive=[] if not refs else [ref() is not None for ref in refs[-1]]
        if refs:
            assert prior_alive==[False]*4  # M1 active in both arms
        live[:]=kw["layers"]
        observer=ForwardObserver(T,True,sample=memory,capture=False)
        count=len(predicate.calls)
        with observer.install():
            fn=snn.run_snn if selected else pinned(snn,"run_snn")
            out,recs=fn(*a,**kw)
        observer.accepted(out,recs,kw)
        network_calls=predicate.calls[count:]
        check_calls(network_calls)
        after=memory()
        assert observer.hidden_writes==2*T  # M2a remains active in both arms
        assert observer.input_ref() is None and observer.readout_ref() is None
        assert all(ref() is None for ref in observer.steps)
        samples=[dict(phase="forward_entry",**entry),*observer.samples,dict(phase="forward_exit",**after)]
        phases=[dict(start=a["phase"],end=b["phase"],
                     allocated_peak_bounds=phase_peak_bounds(a,b,"allocated"),
                     reserved_peak_bounds=phase_peak_bounds(a,b,"reserved"))
                for a,b in zip(samples,samples[1:])]
        assert len(recs)==3
        refs.append([weakref.ref(t) for t in (out,*recs)])
        sizes=[t.numel()*t.element_size() for t in (out,*recs)]
        storages={t.untyped_storage().data_ptr():t.untyped_storage().nbytes()
                  for t in (out,*recs)}
        records.append(dict(entry=entry,after_forward=after,prior_alive=prior_alive,
                            logical_bytes=sizes,distinct_storage_bytes=sum(storages.values()),
                            samples=samples,phase_bounds=phases,hidden_writes=observer.hidden_writes,
                            network_predicates=network_calls,
                            evidence=freeze([out,*recs,layer_state(live),
                                kw.get("_eprop_weight_sink"),kw.get("_eprop_input_sink"),
                                current_generator("noise").get_state()])))
        return out,recs

    def check_calls(calls):
        if not selected:
            assert not calls
            return
        large=[c for c in calls if c["n"]>K]
        assert sorted(c["n"] for c in large)==sorted([B*T*H]*2+[B*T*C]*2)
        assert all(c["regions"]==regions(c["n"],K) for c in large)
        assert all(c["regions"]==[[0,c["n"]]] for c in calls if c["n"]<=K)

    def returned_activity(*a,**kw):
        assert len(records)==len(steps)+1 and "returned_activity" not in records[-1]
        assert ri._BOUNDED_ACTIVITY.get()==selected
        entry=memory()
        count=len(predicate.calls)
        native_check(*a,**kw)
        after=memory()
        calls=predicate.calls[count:]
        check_calls(calls)
        records[-1]["returned_activity"]=dict(entry=entry,exit=after,predicates=calls,
            allocated_peak_bounds=phase_peak_bounds(entry,after,"allocated"),
            reserved_peak_bounds=phase_peak_bounds(entry,after,"reserved"))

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
        fn=orig_train if selected else pinned(training,"train")
        result=fn(*a,**kw)
        measurements["train_exit"]=memory()
        return result

    with predicate.install(),patch.object(training,"check_activity",returned_activity), \
         patch.object(training,"run_snn",forward),patch.object(training,"DataLoader",local_loader), \
         patch.object(torch.optim.Adamax,"step",step),patch.object(training,"train",train):
        losses,accuracy,best,decays,initial=training.build_and_train(
            params=p,ds_train=ds,ds_test=ForbiddenTest(),ds_validation=None,metric_history=metrics)
    assert len(records)==len(steps)==2
    assert nm._DIRECT_HIDDEN_HISTORY.get() is None and not ri._BOUNDED_ACTIVITY.get()
    assert all("returned_activity" in v for v in records)
    assert len(predicate.calls)==sum(len(v["network_predicates"])+len(v["returned_activity"]["predicates"]) for v in records)
    assert all(ref() is None for group in refs for ref in group)
    evidence=freeze(dict(forwards=[r["evidence"] for r in records],steps=steps,
                         losses=losses,accuracy=accuracy,best=weights(best),decays=decays,
                         initial=initial,metrics=metrics,rng=p["rng_training_state"],
                         initialization_rng=p["rng_initialization_state"]))
    for record in records:
        del record["evidence"]
    result=dict(arm=args.arm,mode=args.mode,B=B,T=T,I=I,H=H,C=C,
                measurements=measurements,batches=records,scientific=evidence,
                note="synchronized consumer boundaries; uninterrupted train peak; phase peak bounds not independently reset; no timing claim")
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="scientific"},indent=2))


if __name__=="__main__":
    main()
