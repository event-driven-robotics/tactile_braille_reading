"""M4a: research-only training allocation localization; no production candidate."""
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


BASE_BLOB="d45488ee265915cdbcfc3d9f29d50f4a66419163"
EDITS=[
  [
    "            if performance is not None:\n                performance.reset()",
    "            _m4a_mark('batch_received', batch_index)\n            if performance is not None:\n                performance.reset()"
  ],
  [
    "            x_local, y_local = x_local.to(\n                params['device']), y_local.to(params['device'])",
    "            _m4a_mark('transfer_entry', batch_index)\n            x_local, y_local = x_local.to(\n                params['device']), y_local.to(params['device'])\n            _m4a_input(x_local, batch_index)\n            _m4a_mark('transfer_complete', batch_index)"
  ],
  [
    "            check_batch(x_local, y_local, params, layers, training=True)\n            optimizer.zero_grad()",
    "            _m4a_mark('batch_check_entry', batch_index)\n            check_batch(x_local, y_local, params, layers, training=True)\n            _m4a_mark('batch_check_accepted', batch_index)\n            optimizer.zero_grad()\n            _m4a_mark('zero_grad_complete', batch_index)"
  ],
  [
    "                check_activity(readout_activity, recs, x_local, params, layers)",
    "                check_activity(readout_activity, recs, x_local, params, layers)\n            _m4a_mark('returned_scope_exit', batch_index)"
  ],
  [
    "                    class_scores = temporal_sum(classification_window(readout_probabilities, params.get(\"delayed_output\")))",
    "                    _m4a_mark('score_entry', batch_index)\n                    class_scores = temporal_sum(classification_window(readout_probabilities, params.get(\"delayed_output\")))\n                    _m4a_mark('score_complete', batch_index)"
  ],
  [
    "                    grads_batch(expanded_input_history=same_forward_expanded_inputs.permute(1, 0, 2),",
    "                    _m4a_alias(x_local, same_forward_expanded_inputs, batch_index)\n                    _m4a_mark('eligibility_entry', batch_index)\n                    grads_batch(expanded_input_history=same_forward_expanded_inputs.permute(1, 0, 2),"
  ],
  [
    "                                realized_threshold=layers[0].threshold_rec)\n                    # No mathematical proxy",
    "                                realized_threshold=layers[0].threshold_rec)\n                    _m4a_mark('eligibility_complete', batch_index)\n                    # No mathematical proxy"
  ],
  [
    "                    del input_math_weights, recurrent_math_weights, readout_math_weights, same_forward_expanded_inputs",
    "                    del input_math_weights, recurrent_math_weights, readout_math_weights, same_forward_expanded_inputs\n                    _m4a_mark('handoff_cleanup_complete', batch_index)"
  ],
  [
    "            if online_metrics is not None:\n                batch_correctness = online_metrics.update",
    "            _m4a_mark('loss_complete', batch_index)\n            if online_metrics is not None:\n                batch_correctness = online_metrics.update"
  ],
  [
    "            # D30: use the actual forward tensor, never recompute from updated masters.",
    "            _m4a_mark('monitoring_complete', batch_index)\n            # D30: use the actual forward tensor, never recompute from updated masters."
  ],
  [
    "            check_update_inputs(training_loss, class_scores, all_weights, optimizer)\n            optimizer.step()\n            check_masters(layers, params, training=True)\n            check_optimizer(optimizer, after_step=True)",
    "            _m4a_mark('pre_update_entry', batch_index)\n            check_update_inputs(training_loss, class_scores, all_weights, optimizer)\n            _m4a_mark('pre_update_accepted', batch_index)\n            optimizer.step()\n            _m4a_mark('optimizer_wrapper_complete', batch_index)\n            check_masters(layers, params, training=True)\n            _m4a_mark('masters_accepted', batch_index)\n            check_optimizer(optimizer, after_step=True)\n            _m4a_mark('optimizer_state_accepted', batch_index)"
  ],
  [
    "            # Ordinary manual training has consumed all returned histories.",
    "            _m4a_mark('m1_cleanup_entry', batch_index)\n            # Ordinary manual training has consumed all returned histories."
  ],
  [
    "                del readout_probabilities, hidden_refractory_mask\n        optimization_seconds",
    "                del readout_probabilities, hidden_refractory_mask\n            _m4a_mark('m1_cleanup_complete', batch_index)\n        optimization_seconds"
  ]
]

def git_blob(s):
    data=s.encode("utf-8")
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()

def instrumented_source(source):
    assert git_blob(source)==BASE_BLOB
    changed=source
    for before,after in EDITS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(EDITS):
        assert restored.count(after)==1,after
        restored=restored.replace(after,before,1)
    assert restored==source
    # Independently remove only the inserted observer expression statements.
    class Strip(ast.NodeTransformer):
        def visit_Expr(self,node):
            call=node.value
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id in ("_m4a_mark","_m4a_alias","_m4a_input"):
                return None
            return self.generic_visit(node)
    assert ast.dump(Strip().visit(ast.parse(changed)))==ast.dump(ast.parse(source))
    compile(changed,"<M4a instrumented reference>","exec")
    return changed

def instrumented_train(source,callbacks):
    node=next(n for n in ast.parse(instrumented_source(source)).body
              if isinstance(n,ast.FunctionDef) and n.name=="train")
    namespace=dict(vars(training),**callbacks)
    exec(compile(ast.Module(body=[node],type_ignores=[]),"<M4a instrumented reference>","exec"),namespace)
    return namespace["train"]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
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
    selected=True
    source=args.reference.read_text(encoding="utf-8")
    assert source==Path(training.__file__).read_text(encoding="utf-8")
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
        if label=="m1_cleanup_complete":
            assert row["last_forward_alive"]==[False]*4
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
        fn=instrumented_train(source,dict(_m4a_mark=mark,_m4a_input=input_seen,_m4a_alias=input_alias))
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
    result=dict(arm="localized",mode=args.mode,B=B,T=T,I=I,H=H,C=C,
                transaction=transaction,transaction_bounds=phases,input_aliases=aliases,
                measurements=measurements,batches=records,scientific=evidence,
                note="research-only inserted observation statements; matched M3b scientific evidence; uninterrupted peaks; no timing claim")
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="scientific"},indent=2))


if __name__=="__main__":
    main()
