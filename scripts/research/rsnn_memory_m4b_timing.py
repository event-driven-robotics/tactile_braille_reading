"""M4b matched lightweight wall timing and separate coarse event diagnostics.

No forward-history hashing, weakref observers or allocator phase synchronization.
Final model/scientific summaries are captured only after the measured train call.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from scripts.research.rsnn_memory_m4b_probe import (
    compile_train,fixture,instrumented_source,timing_metrics,verified_source)
from scripts.tests.test_rsnn_memory_m1 import freeze,local_loader
from scripts.tests.test_rsnn_rng_contract import ForbiddenTest,weights
from utils import train_snn as training,snn,rsnn_integrity as ri


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--mode",choices=("bellec","frenkel"),required=True)
    parser.add_argument("--arm",choices=("baseline","candidate"),required=True)
    parser.add_argument("--protocol",choices=("lightweight","diagnostic"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    diagnostic=args.protocol=="diagnostic"
    source=verified_source(args.reference,args.arm)
    observed=instrumented_source(source,args.arm,diagnostics=diagnostic,raw_batches=True)
    p,ds=fixture(args.mode)
    metrics={}
    raw_batches=[]
    timings={}
    marks=[]
    batch=0
    device="cuda:0"

    def mark(label,index=None):
        nonlocal batch
        if index is not None:
            batch=index
        event=torch.cuda.Event(enable_timing=True)
        host=time.perf_counter_ns()
        event.record(torch.cuda.current_stream(device))
        marks.append((batch,label,host,event))

    def batches(values):
        raw_batches.append([float(v) for v in values])

    def no_op(*a):
        pass

    def wrap(fn,start,end):
        def call(*a,**kw):
            mark(start)
            value=fn(*a,**kw)
            mark(end)
            return value
        return call

    original_finite=ri.finite_tensors
    def finite(named,stage):
        if stage!="batch":
            return original_finite(named,stage)
        assert not ri._BOUNDED_ACTIVITY.get()
        mark("batch_finite_entry")
        result=original_finite(named,stage)
        mark("batch_finite_accepted")
        return result

    def train(*a,**kw):
        fn=compile_train(observed,dict(_m4a_mark=mark,_m4a_input=no_op,
                                      _m4a_alias=no_op,_m4b_batches=batches))
        torch.cuda.synchronize(device)
        wall=time.perf_counter()
        cpu=time.process_time()
        if diagnostic:
            mark("train_entry")
        value=fn(*a,**kw)
        if diagnostic:
            mark("train_exit")
        torch.cuda.synchronize(device)
        timings["train_wall_seconds"]=time.perf_counter()-wall
        timings["train_cpu_seconds"]=time.process_time()-cpu
        return value

    with ExitStack() as stack:
        stack.enter_context(patch.object(training,"DataLoader",local_loader))
        stack.enter_context(patch.object(training,"train",train))
        if diagnostic:
            stack.enter_context(patch.object(ri,"finite_tensors",finite))
            stack.enter_context(patch.object(snn,"check_activity",
                wrap(snn.check_activity,"network_activity_entry","network_activity_accepted")))
            stack.enter_context(patch.object(training,"check_activity",
                wrap(training.check_activity,"returned_activity_entry","returned_activity_accepted")))
            stack.enter_context(patch.object(training,"run_snn",
                wrap(training.run_snn,"forward_entry","forward_exit")))
            stack.enter_context(patch.object(torch.optim.Adamax,"step",
                wrap(torch.optim.Adamax.step,"optimizer_step_entry","optimizer_step_complete")))
        build_wall=time.perf_counter()
        losses,accuracy,best,decays,initial=training.build_and_train(
            params=p,ds_train=ds,ds_test=ForbiddenTest(),ds_validation=None,metric_history=metrics)
        torch.cuda.synchronize(device)
        timings["builder_wall_seconds"]=time.perf_counter()-build_wall
    assert len(raw_batches)==1 and len(raw_batches[0])==2
    assert timings["train_wall_seconds"]>0
    timings["samples_per_second"]=len(ds)/timings["train_wall_seconds"]
    timings["raw_batch_seconds"]=raw_batches
    timings["raw_native_metrics"]=timing_metrics(metrics)
    phase=[]
    if diagnostic:
        assert marks[0][:2]==(0,"train_entry") and marks[-1][:2]==(2,"train_exit")
        for a,b in zip(marks,marks[1:]):
            phase.append(dict(batch_start=a[0],batch_end=b[0],start=a[1],end=b[1],
                              host_elapsed_seconds=(b[2]-a[2])/1e9,
                              gpu_stream_elapsed_ms=a[3].elapsed_time(b[3])))
        assert all(v["host_elapsed_seconds"]>=0 and v["gpu_stream_elapsed_ms"]>=0 for v in phase)
    evidence=freeze(dict(losses=losses,accuracy=accuracy,best=weights(best),decays=decays,
                         initial=initial,metrics=metrics,rng=p["rng_training_state"],
                         initialization_rng=p["rng_initialization_state"]))
    row=dict(mode=args.mode,arm=args.arm,protocol=args.protocol,timing=timings,
             phase_timing=phase,scientific_final=evidence,
             note="CUDA stream elapsed is not summed kernel time; timing excludes final evidence hashing")
    args.out.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in row.items() if k!="scientific_final"},indent=2))


if __name__=="__main__":
    main()
