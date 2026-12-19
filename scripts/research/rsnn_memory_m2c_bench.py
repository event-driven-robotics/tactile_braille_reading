"""Bounded isolated native hidden-forward measurements; no training."""
import argparse
import json
from pathlib import Path
import time
import weakref
import torch

from scripts.research import rsnn_memory_m2c_core as core
from scripts.research.rsnn_memory_m5a_probe import storage_summary, bounds
from scripts.tests.test_rsnn_memory_m1 import freeze, layer_state
from scripts.tests.test_rsnn_rng_contract import global_state
from utils import neuron_models as nm
from utils.rsnn_rng import rng_scope

B,T,H=128,3700,12
WINDOW=range(1024,1056)
MAX_EVENTS=250000
MAX_BYTES=32*1024*1024
LOWER=-.5

def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def fixture():
    device="cuda:0"
    g=torch.Generator(device=device).manual_seed(3071)
    with rng_scope(initialization=g):
        model=nm.recurrent_layer(nb_inputs=H,nb_neurons=H,batch_size=B,
            fwd_weight_scale=.5,rec_weight_scale=.25,alpha=0.,beta=.5,
            weight_variance=None,eprop=True,linear_decay=False,
            device=torch.device(device),dtype=torch.float32,ref_per=2,gamma=3.,
            spike_threshold=.75,soft_reset=True,allow_autapses=False)
    # Fixed deterministic projection; no RNG consumption in forward.
    b=torch.arange(B,device=device).view(B,1,1)
    t=torch.arange(T,device=device).view(1,T,1)
    h=torch.arange(H,device=device).view(1,1,H)
    x=((b+3*t+5*h)%17-8).to(torch.float32)/4
    w=((torch.arange(H*H,device=device).reshape(H,H)%9)-4).to(torch.float32)/32
    assert x.is_contiguous() and w.is_contiguous()
    return model,x,w,freeze(g.get_state())

def invoke(fn,model,x,w):
    with nm._direct_hidden_history_scope(model,x,enabled=True):
        return fn(model,x,x.shape[1],LOWER,w,False)

def sample(label):
    torch.cuda.synchronize()
    return dict(phase=label,allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())

class Allocation:
    def __init__(self,arm,model):
        self.arm=arm
        self.samples=[]
        self.storage={}
        self.old=[weakref.ref(getattr(model,k)) for k in core.ATTRS]
        self.attachments={}
        self.new={}
        self.steps={}
    def mark(self,label):
        self.samples.append(sample(label))
    def observe(self,label,model,*args):
        if label=="activation":
            assert args==(self.arm!="R",True)
            return
        self.mark(label)
        attached=[getattr(model,k) is old() for k,old in zip(core.ATTRS,self.old)]
        alive=[old() is not None for old in self.old]
        self.attachments[label]=dict(attached=attached,alive=alive)
        if label in ("loop_entry","loop_complete"):
            self.storage[label]={}
            for arm,name,rec in zip(("F","C"),("refractory","clamp"),args):
                if arm==self.arm:
                    core.layout(rec,B,T,H,torch.device("cuda:0"))
                    if label=="loop_entry":
                        self.new[name]=weakref.ref(rec)
                    else:
                        assert rec is self.new[name]()
                else:
                    assert type(rec) is list and len(rec)==(0 if label=="loop_entry" else T)
                    if label=="loop_complete":
                        self.steps[name]=[weakref.ref(v) for v in rec]
                self.storage[label][name]=storage_summary(rec)
        if label in ("refractory_published","clamp_published"):
            name=label.removesuffix("_published")
            v=getattr(model,name+"_rec")
            core.layout(v,B,T,H,torch.device("cuda:0"))
            if name in self.new:
                assert v is self.new[name]()
            else:
                assert all(ref() is not None for ref in self.steps[name])
                assert all(ref().untyped_storage().data_ptr()!=v.untyped_storage().data_ptr()
                           for ref in self.steps[name])
    def finish(self):
        assert all(ref() is None for ref in self.old)
        assert all(ref() is None for refs in self.steps.values() for ref in refs)
        phases=[s["phase"] for s in self.samples]
        assert phases==["entry","loop_entry","loop_complete","raw_entry","raw_accepted",
                       "checks_accepted","refractory_published","clamp_published",
                       "threshold_published","returned"]
        intervals=[dict(start=a["phase"],end=b["phase"],
                        allocated_peak_bounds=bounds(a,b,"allocated"),
                        reserved_peak_bounds=bounds(a,b,"reserved"))
                   for a,b in zip(self.samples,self.samples[1:])]
        return dict(samples=self.samples,intervals=intervals,recording_storage=self.storage,
                    previous=self.attachments,old_released=True,step_lists_released=True)

def device(v):
    return v["device_type"].upper().split(".")[-1]

class Profile:
    def __init__(self,arm,out):
        self.arm=arm
        self.out=out
        self.prof=None
        self.scope=None
        self.closed=False
        self.timesteps=[]
        self.completed=[]
        self.enter_ns=None
        self.exit_ns=None
    def begin(self,t):
        if t not in WINDOW:
            return
        if t==WINDOW.start:
            assert self.prof is None
            self.prof=torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,profile_memory=True,with_stack=False)
            start=time.perf_counter_ns()
            self.prof.__enter__()
            self.enter_ns=time.perf_counter_ns()-start
        assert self.scope is None and not self.closed
        self.timesteps.append(t)
        self.scope=torch.profiler.record_function(f"M2c_step_t{t}")
        self.scope.__enter__()
    def end(self,t):
        if t not in WINDOW:
            return
        assert self.timesteps[-1]==t and self.scope is not None
        self.scope.__exit__(None,None,None)
        self.scope=None
        self.completed.append(t)
        if t==WINDOW.stop-1:
            self.close()
    def close(self):
        if self.scope is not None:
            self.scope.__exit__(None,None,None)
            self.scope=None
        if self.prof is not None and not self.closed:
            self.closed=True
            start=time.perf_counter_ns()
            self.prof.__exit__(None,None,None)
            self.exit_ns=time.perf_counter_ns()-start
    def save(self):
        raw_path=self.out.with_name(self.out.stem+"_operators.json")
        summary_path=self.out.with_name(self.out.stem+"_operators_summary.json")
        meta=dict(arm=self.arm,timesteps=self.timesteps,completed=self.completed,
                  enter_host_ns=self.enter_ns,exit_host_ns=self.exit_ns,
                  raw_event_file=raw_path.name,status="incomplete")
        dump(summary_path,meta)
        if self.prof is None or not self.closed:
            return meta
        events=self.prof.events()
        fields=("count","cpu_time_total","self_cpu_time_total","device_time_total",
                "self_device_time_total","cpu_memory_usage","self_cpu_memory_usage",
                "device_memory_usage","self_device_memory_usage")
        meta.update(event_count=len(events),operator_averages=[
            dict(name=ev.key,device_type=str(ev.device_type),
                 **{k:getattr(ev,k) for k in fields if hasattr(ev,k)})
            for ev in self.prof.key_averages()])
        dump(summary_path,meta)
        assert len(events)<=MAX_EVENTS
        rows=[]
        for ev in events:
            row=dict(name=ev.name,device_type=str(ev.device_type))
            for k in (*fields,"id","thread","device_index","is_async","is_legacy"):
                v=getattr(ev,k,None)
                if isinstance(v,(int,float,bool,str)):
                    row[k]=v
            tr=getattr(ev,"time_range",None)
            if tr is not None:
                row["start_us"],row["end_us"]=tr.start,tr.end
            row["kernels"]=[dict(name=k.name,device=k.device,duration_us=k.duration)
                            for k in getattr(ev,"kernels",())]
            rows.append(row)
        cpu=[v for v in rows if device(v)=="CPU"]
        cuda=[v for v in rows if device(v)=="CUDA"]
        named=lambda v:v["name"].startswith("M2c_")
        meta.update(cpu_event_count=len(cpu),cpu_named_count=sum(map(named,cpu)),
                    cuda_event_count=len(cuda),cuda_named_count=sum(map(named,cuda)),
                    cuda_other_count=sum(not named(v) for v in cuda))
        if self.timesteps==self.completed==list(WINDOW) and rows:
            meta["status"]="complete"
        payload=json.dumps(dict(window=meta,events=rows),allow_nan=False,separators=(",",":"))+"\n"
        if len(payload.encode("utf-8"))>MAX_BYTES:
            meta["status"]="incomplete"
            meta["attempted_raw_bytes"]=len(payload.encode("utf-8"))
            dump(summary_path,meta)
            raise AssertionError("Raw profile exceeds original cap")
        raw_path.write_text(payload,encoding="utf-8")
        dump(summary_path,meta)
        return meta

def run(args):
    model,x,w,init=fixture()
    g=torch.Generator(device="cpu").manual_seed(1317)
    before=freeze([x,w,model.ff_weights,model.rec_weights])
    globals_before=freeze(global_state("cuda:0"))
    noise_before=freeze(g.get_state())
    original=core.function(args.reference,"R")
    with torch.no_grad(),rng_scope(noise=g):
        # Same immutable R preconditioning forward for every arm.
        # Discard returned float histories; leave old published masks/threshold.
        prior=invoke(original,model,x,w)
        del prior
        torch.cuda.synchronize()
        old=layer_state([model])
        result=dict(arm=args.arm,protocol=args.protocol,round=args.round,B=B,T=T,H=H,
                    prior=old,inputs=before,init=init)
        if args.protocol=="memory":
            observer=Allocation(args.arm,model)
            fn=core.function(args.reference,args.arm,"memory",observe=observer.observe)
            torch.cuda.reset_peak_memory_stats()
            observer.mark("entry")
            out=invoke(fn,model,x,w)
            observer.mark("returned")
            result["allocation"]=observer.finish()
        elif args.protocol=="lightweight":
            fn=core.function(args.reference,args.arm)
            torch.cuda.synchronize()
            entry=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
            wall=time.perf_counter()
            cpu=time.process_time()
            out=invoke(fn,model,x,w)
            torch.cuda.synchronize()
            wall=time.perf_counter()-wall
            cpu=time.process_time()-cpu
            result["timing"]=dict(wall_seconds=wall,process_cpu_seconds=cpu,
                                  steps_per_second=T/wall,entry=entry,
                                  exit=dict(allocated=torch.cuda.memory_allocated(),
                                            reserved=torch.cuda.memory_reserved()))
        else:
            profile=Profile(args.arm,args.out)
            fn=core.function(args.reference,args.arm,"profile",begin=profile.begin,end=profile.end)
            try:
                out=invoke(fn,model,x,w)
            except BaseException:
                try:
                    profile.close()
                    profile.save()
                except Exception:
                    import traceback
                    traceback.print_exc()
                raise
            finally:
                profile.close()
            result["profile"]=profile.save()
        # Hash only outside all measured intervals.
        assert freeze([x,w,model.ff_weights,model.rec_weights])==before
        assert freeze(global_state("cuda:0"))==globals_before
        assert freeze(g.get_state())==noise_before
        assert nm._DIRECT_HIDDEN_HISTORY.get() is None
        for v in (model.refractory_rec,model.clamp_rec):
            core.layout(v,B,T,H,x.device)
        result["evidence"]=dict(output=freeze(out),records=layer_state([model]),noise=noise_before)
        dump(args.out,result)
    print("PASS captured",args.arm,args.protocol,args.round)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--arm",choices=core.ARMS,required=True)
    p.add_argument("--protocol",choices=("memory","lightweight","profile"),required=True)
    p.add_argument("--round",type=int,choices=(0,1,2),default=0)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    assert a.round in (1,2) if a.protocol=="lightweight" else a.round==0
    run(a)
