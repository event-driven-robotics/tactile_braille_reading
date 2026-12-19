"""M4b paired scientific and memory arms; timings are diagnostic only."""
import ast
import hashlib
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import weakref

import torch
from torch.utils.data import TensorDataset

from scripts.tests.test_rsnn_memory_m1 import freeze,local_loader,layer_state
from scripts.tests.test_rsnn_memory_m1b import ForwardObserver
from scripts.tests.test_rsnn_memory_m3b import PredicateObserver,regions,K
from scripts.tests.test_rsnn_rng_contract import training_fixture,ForbiddenTest,weights
from utils import neuron_models as nm, train_snn as training, snn, rsnn_integrity as ri
from utils.rsnn_rng import current_generator


from scripts.research.rsnn_memory_m4a_probe import EDITS as LOCALIZATION_EDITS
from scripts.research.rsnn_memory_m4b_static import BASE_BLOB,blob,restore_train,transform


def verified_source(path,arm):
    baseline=path.read_text(encoding="utf-8")
    assert blob(baseline)==BASE_BLOB
    candidate=Path(training.__file__).read_text(encoding="utf-8")
    assert restore_train(candidate)==baseline and transform(baseline)==candidate
    return baseline if arm=="baseline" else candidate


def observer_edits(arm):
    edits=[]
    for before,after in LOCALIZATION_EDITS:
        if arm=="candidate" and before.startswith("                    del input_math_weights"):
            tail="\n                    if release_training_locals:\n                        del hidden_pre_reset_membrane_history, readout_activity, readout_probabilities\n                        del x_local"
            before+=tail
            after=before+"\n                    _m4a_mark('handoff_cleanup_complete', batch_index)"
        if arm=="candidate" and before.startswith("            # Ordinary manual training"):
            before=before.replace("all returned histories","the remaining local histories")
            after="            _m4a_mark('m1_cleanup_entry', batch_index)\n"+before
        if arm=="candidate" and before.startswith("                del readout_probabilities"):
            before="                del hidden_spike_history, hidden_refractory_mask\n        optimization_seconds"
            after="                del hidden_spike_history, hidden_refractory_mask\n            _m4a_mark('m1_cleanup_complete', batch_index)\n        optimization_seconds"
        edits.append((before,after))
    before="                    hidden_pre_reset_membrane_history, hidden_spike_history, _readout_membrane_history = recs[:3]"
    if arm=="candidate":
        before+="\n                    if release_training_locals:\n                        del recs, _readout_membrane_history"
    edits.append((before,before+"\n                    _m4a_mark('history_unpack_complete', batch_index)"))
    return edits


BATCH_EDIT=("        optimization_seconds = time.perf_counter() - optimization_started",
            "        _m4b_batches(batch_seconds)\n        optimization_seconds = time.perf_counter() - optimization_started")


def instrumented_source(source,arm,*,diagnostics=True,raw_batches=False):
    edits=observer_edits(arm) if diagnostics else []
    if raw_batches:
        edits=[*edits,BATCH_EDIT]
    changed=transform(source,edits)
    assert transform(changed,edits,True)==source
    class Strip(ast.NodeTransformer):
        def visit_Expr(self,node):
            call=node.value
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id in (
                    "_m4a_mark","_m4a_alias","_m4a_input","_m4b_batches"):
                return None
            return self.generic_visit(node)
    assert ast.dump(Strip().visit(ast.parse(changed)))==ast.dump(ast.parse(source))
    compile(changed,"<M4b instrumented verified source>","exec")
    return changed


def compile_train(source,callbacks):
    node=next(n for n in ast.parse(source).body
              if isinstance(n,ast.FunctionDef) and n.name=="train")
    ns=dict(vars(training),**callbacks)
    exec(compile(ast.Module(body=[node],type_ignores=[]),"<M4b verified train>","exec"),ns)
    return ns["train"]


def fixture(mode):
    device="cuda:0"
    B,T,I,H,C=128,3700,24,12,6
    p,_,_=training_fixture(mode,device,20.,"legacy_accuracy",0)
    p.update(epochs=1,batch_size=B,data_steps=T,nb_hidden=H,nb_inputs=I,
             selected_channels=list(range(I//2)),letters=list("ABCDEF"),
             nb_input_copies=1,quantize_weights=8,soft_reset=False,lower_bound=-.5,
             validation=False,return_extended_recs=False,debug=False,
             weight_telemetry=False,train_eval_interval=0)
    g=torch.Generator(device="cpu").manual_seed(765)
    x=torch.randint(0,2,(2*B,T,I),generator=g,dtype=torch.uint8).to(torch.float32)
    y=torch.arange(2*B)%C
    return p,TensorDataset(x,y)


def timing_metrics(metrics):
    return {k:v for k,v in metrics.items() if k.startswith("timing_")}



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--arm",choices=("baseline","candidate"),required=True)
    parser.add_argument("--mode",choices=("bellec","frenkel"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    device="cuda:0"
    B,T,I,H,C=128,3700,24,12,6
    p,ds=fixture(args.mode)
    metrics={}
    orig_train,orig_step=training.train,torch.optim.Adamax.step
    refs=[]
    records=[]
    steps=[]
    measurements={}
    live=[]
    predicate=PredicateObserver()
    native_check=training.check_activity
    selected=True
    source=verified_source(args.reference,args.arm)
    observed=instrumented_source(source,args.arm)
    early=args.arm=="candidate"
    transaction=[]
    inputs=[]
    aliases=[]
    active_batch=0
    original_finite=ri.finite_tensors
    assert ri._FINITE_CHUNK_ELEMENTS==K
    def memory():
        torch.cuda.synchronize(device)
        return dict(allocated=torch.cuda.memory_allocated(device),
                    reserved=torch.cuda.memory_reserved(device),
                    peak_allocated=torch.cuda.max_memory_allocated(device),
                    peak_reserved=torch.cuda.max_memory_reserved(device))

    def mark(label,batch=None):
        nonlocal active_batch
        if batch is not None:
            active_batch=batch
        row=dict(phase=label,batch=active_batch,**memory(),
                 last_forward_batch=len(refs),
                 last_forward_alive=[ref() is not None for ref in refs[-1]] if refs else [],
                 input_batch=len(inputs),
                 input_alive=inputs[-1]() is not None if inputs else False)
        transaction.append(row)
        if label in ("returned_activity_entry","returned_activity_accepted","returned_scope_exit"):
            assert row["last_forward_alive"]==[True]*4
        if label in ("history_unpack_complete","score_entry","score_complete","eligibility_entry","eligibility_complete"):
            assert row["last_forward_alive"]==([True,True,True,False] if early else [True]*4)
            assert row["input_alive"]
        if label in ("handoff_cleanup_complete","loss_complete","monitoring_complete","pre_update_entry","optimizer_step_entry","m1_cleanup_entry"):
            assert row["last_forward_alive"]==([False,False,True,False] if early else [True]*4)
            assert row["input_alive"]== (not early)
        if label=="m1_cleanup_complete":
            assert row["last_forward_alive"]==[False]*4
            assert row["input_alive"]== (not early)
    def input_seen(t,batch):
        assert batch==len(inputs)+1 and t.device.type=="cuda"
        inputs.append(weakref.ref(t))
    def input_alias(x,expanded,batch):
        assert batch==active_batch and inputs[-1]() is x
        row=dict(batch=batch,same_object=x is expanded,
                 same_storage=x.untyped_storage().data_ptr()==expanded.untyped_storage().data_ptr(),
                 logical_bytes=x.numel()*x.element_size(),
                 storage_bytes=x.untyped_storage().nbytes())
        assert row["same_object"] and row["same_storage"]
        aliases.append(row)
    def finite(named,stage):
        if stage!="batch":
            return original_finite(named,stage)
        assert not ri._BOUNDED_ACTIVITY.get()
        assert len(named)==1 and named[0][0]=="input"
        assert named[0][1] is inputs[-1]()
        mark("batch_finite_entry")
        result=original_finite(named,stage)
        mark("batch_finite_accepted")
        return result

    def phase_peak_bounds(entry,after,kind):
        # No peak reset within train: if a new high-water mark was reached
        # inside this phase, its peak is exact. Otherwise report an interval.
        peak="peak_"+kind
        upper=after[peak]
        lower=(upper if upper>entry[peak] else max(entry[kind],after[kind]))
        return dict(lower=lower,upper=upper,exact=lower==upper)

    def forward(*a,**kw):
        mark("forward_entry")
        entry=memory()
        prior_alive=[] if not refs else [ref() is not None for ref in refs[-1]]
        if refs:
            assert prior_alive==[False]*4  # M1 active in both arms
        live[:]=kw["layers"]
        observer=ForwardObserver(T,True,sample=memory,capture=False)
        count=len(predicate.calls)
        with observer.install():
            out,recs=snn.run_snn(*a,**kw)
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
        mark("forward_exit_before_evidence")
        records.append(dict(entry=entry,after_forward=after,prior_alive=prior_alive,
                            logical_bytes=sizes,distinct_storage_bytes=sum(storages.values()),
                            samples=samples,phase_bounds=phases,hidden_writes=observer.hidden_writes,
                            network_predicates=network_calls,
                            evidence=freeze([out,*recs,layer_state(live),
                                kw.get("_eprop_weight_sink"),kw.get("_eprop_input_sink"),
                                current_generator("noise").get_state()])))
        mark("forward_evidence_complete")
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
        mark("returned_activity_entry")
        entry=memory()
        count=len(predicate.calls)
        native_check(*a,**kw)
        after=memory()
        mark("returned_activity_accepted")
        calls=predicate.calls[count:]
        check_calls(calls)
        records[-1]["returned_activity"]=dict(entry=entry,exit=after,predicates=calls,
            allocated_peak_bounds=phase_peak_bounds(entry,after,"allocated"),
            reserved_peak_bounds=phase_peak_bounds(entry,after,"reserved"))

    def step(opt,*a,**kw):
        mark("optimizer_evidence_entry")
        ws=[w for group in opt.param_groups for w in group["params"]]
        grads=freeze([w.grad for w in ws])
        mark("optimizer_step_entry")
        result=orig_step(opt,*a,**kw)
        mark("optimizer_step_complete")
        steps.append(freeze((grads,ws,opt.state_dict())))
        mark("optimizer_evidence_complete")
        return result

    def train(*a,**kw):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        measurements["train_entry"]=memory()
        mark("train_entry")
        fn=compile_train(observed,dict(_m4a_mark=mark,_m4a_input=input_seen,_m4a_alias=input_alias))
        result=fn(*a,**kw)
        mark("train_exit")
        measurements["train_exit"]=memory()
        return result

    with predicate.install(),patch.object(ri,"finite_tensors",finite),patch.object(training,"check_activity",returned_activity), \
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
    assert len(inputs)==len(aliases)==2
    phases=[dict(batch_start=a["batch"],batch_end=b["batch"],start=a["phase"],end=b["phase"],
                 allocated_peak_bounds=phase_peak_bounds(a,b,"allocated"),
                 reserved_peak_bounds=phase_peak_bounds(a,b,"reserved"))
            for a,b in zip(transaction,transaction[1:])]
    result=dict(arm=args.arm,mode=args.mode,B=B,T=T,I=I,H=H,C=C,
                raw_native_timing=timing_metrics(metrics),
                transaction=transaction,transaction_bounds=phases,input_aliases=aliases,
                measurements=measurements,batches=records,scientific=evidence,
                note="matched heavy scientific/memory observation; raw native timings not primary runtime evidence")
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="scientific"},indent=2))


if __name__=="__main__":
    main()
