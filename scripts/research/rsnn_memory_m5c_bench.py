"""M5c bounded eligibility-only benchmark with actual native forward handoffs."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from scripts.research import rsnn_memory_m5c_core as core
from scripts.research.rsnn_memory_m4b_probe import fixture as previous_fixture
from scripts.research.rsnn_memory_m5a_probe import storage_summary, bounds
from scripts.research.rsnn_memory_m5c_correctness import inputs
from scripts.tests.test_rsnn_memory_m1 import freeze, layer_state
from scripts.tests.test_rsnn_rng_contract import global_state
from utils import neuron_models as nm, snn
from utils.rsnn_rng import rng_scope

B,T,I,H,C=128,3700,24,12,6
WINDOW=range(1024,1056)
MAX_EVENTS=250000
MAX_BYTES=32*1024*1024

def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def fixture(mode):
    p,ds=previous_fixture(mode)
    device=torch.device("cuda:0")
    p.update(allow_autapses=False,delayed_output=None,eprop_delayed_output=None,
             beta_mem=float(np.exp(-p["time_step"]/p["tau_mem"])),
             beta_mem_rec=float(np.exp(-p["time_step"]/p["tau_mem_rec"])),
             train_rec_ff=True,train_rec_rec=True,train_out_ff=True,
             eprop_lr_layer=tuple(float(v) for v in p.get("eprop_lr_layer",(1.,1.,1.))))
    init=torch.Generator(device=device).manual_seed(3071)
    common=dict(batch_size=B,fwd_weight_scale=p["fwd_weight_scale"],alpha=0.,
                weight_variance=p["threshold_noise_std"],eprop=True,linear_decay=False,
                device=device,dtype=torch.float32,ref_per=p["ref_per_timesteps"],
                gamma=p["gamma"],spike_threshold=p["spike_threshold"],soft_reset=False)
    with rng_scope(initialization=init):
        rec=nm.recurrent_layer(nb_inputs=I,nb_neurons=H,beta=p["beta_mem_rec"],
            rec_weight_scale=p["fwd_weight_scale"]*p["weight_scale_factor"],allow_autapses=False,**common)
        out=nm.feedforward_layer(nb_inputs=H,nb_neurons=C,beta=p["beta_mem"],**common)
    layers=[rec,out]
    targets=(rec.ff_weights,rec.rec_weights,out.ff_weights)
    for w in targets:
        w.requires_grad_(True)
    x=ds.tensors[0][:B].to(device)
    y=ds.tensors[1][:B].to(device)
    del ds
    g=torch.Generator(device="cpu").manual_seed(1317)
    weights,expanded=[],[]
    with torch.no_grad(),rng_scope(noise=g):
        prob,recs=snn.run_snn(x,layers,p,_eprop_weight_sink=weights,_eprop_input_sink=expanded)
    assert len(weights)==len(expanded)==1 and nm._DIRECT_HIDDEN_HISTORY.get() is None
    math=weights.pop()
    expanded_input=expanded.pop()
    args=dict(expanded_input_history=expanded_input.permute(1,0,2),
        readout_probability_history=prob.permute(1,0,2),
        one_hot_targets=torch.nn.functional.one_hot(y,C),nominal_threshold=p["spike_threshold"],
        hidden_pre_reset_membrane_history=recs[0].permute(1,0,2),
        hidden_spike_history=recs[1].permute(1,0,2),
        input_math_weights=math[0],recurrent_math_weights=math[1],readout_math_weights=math[2],
        params=p,grad_targets=targets,refractory_mask=rec.refractory_rec.permute(1,0,2),
        clamp_gate=rec.clamp_rec.permute(1,0,2),realized_threshold=rec.threshold_rec)
    assert args["expanded_input_history"].shape==(T,B,I)
    assert args["hidden_spike_history"].shape==(T,B,H)
    assert args["readout_probability_history"].shape==(T,B,C)
    assert all(core.qualified(args,a,False) for a in ("L","G","V"))
    # Drop unused returned readout membrane and forward-only handoff containers.
    # This is isolated eligibility, not the complete native train transaction.
    return args,targets,layers,freeze(init.get_state()),g

def sample(label):
    torch.cuda.synchronize()
    return dict(phase=label,allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())

class Allocation:
    def __init__(self):
        self.samples=[]
        self.storage={}
    def mark(self,label,state=None):
        self.samples.append(sample(label))
        if state is not None:
            self.storage[label]={k:storage_summary(getattr(state,k)) for k in (
                "state_derivative_traces","filtered_eligibility_traces","filtered_hidden_spikes",
                "previous_hidden_spikes","psi_prev","autaptic_math_weights","one_hot_targets_cast")}
    def finish(self):
        phases=[s["phase"] for s in self.samples]
        assert phases==["entry","state_init_entry","state_initialized","loop_complete","finalized","returned"]
        return dict(samples=self.samples,storage=self.storage,intervals=[
            dict(start=a["phase"],end=b["phase"],allocated_peak_bounds=bounds(a,b,"allocated"),
                 reserved_peak_bounds=bounds(a,b,"reserved"))
            for a,b in zip(self.samples,self.samples[1:])])

# Bounded raw-event capture adapted from the accepted M2c Profile helper.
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
        self.scope=torch.profiler.record_function(f"M5c_step_t{t}")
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
        named=lambda v:v["name"].startswith("M5c_")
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


def run(a):
    # Initialize the CUDA RNG/context before comparing global RNG states.
    torch.cuda.get_rng_state(0)
    rng=freeze(global_state("cuda:0"))
    args,targets,layers,init,g=fixture(a.mode)
    noise=freeze(g.get_state())
    before=inputs(args)
    masters=freeze(targets)
    records=layer_state(layers)
    original=core.build(a.reference,"R")
    # Exactly one unmeasured original eligibility call on identical histories
    # per process. No optimizer update. Restore None grads before measurement.
    assert original(**args) is None
    warm=freeze([w.grad for w in targets])
    assert all(bool(torch.isfinite(w.grad).all()) for w in targets)
    for w in targets:
        w.grad=None
    assert inputs(args)==before and freeze(targets)==masters and layer_state(layers)==records
    assert freeze(g.get_state())==noise and freeze(global_state("cuda:0"))==rng
    result=dict(arm=a.arm,mode=a.mode,protocol=a.protocol,round=a.round,
                B=B,T=T,I=I,H=H,C=C,inputs=before,masters=masters,
                records=records,initialization=init,noise=noise,reference_gradients=warm)
    if a.protocol=="memory":
        alloc=Allocation()
        fn=core.build(a.reference,a.arm,memory=alloc.mark)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        alloc.mark("entry")
        assert fn(**args) is None
        alloc.mark("returned")
        assert fn.state_released()
        result["allocation"]=alloc.finish()
        result["state_released"]=True
    elif a.protocol=="lightweight":
        fn=core.build(a.reference,a.arm)
        torch.cuda.synchronize()
        entry=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
        wall=time.perf_counter()
        cpu=time.process_time()
        assert fn(**args) is None
        torch.cuda.synchronize()
        wall=time.perf_counter()-wall
        cpu=time.process_time()-cpu
        result["timing"]=dict(wall_seconds=wall,process_cpu_seconds=cpu,steps_per_second=T/wall,
                              entry=entry,exit=dict(allocated=torch.cuda.memory_allocated(),
                                                    reserved=torch.cuda.memory_reserved()))
    else:
        prof=Profile(a.arm,a.out)
        fn=core.build(a.reference,a.arm,profile=prof)
        try:
            assert fn(**args) is None
        except BaseException:
            try:
                prof.close()
                prof.save()
            except Exception:
                import traceback
                traceback.print_exc()
            raise
        finally:
            prof.close()
        result["profile"]=prof.save()
        assert fn.last["steps"]==T
    # No evidence hashing inside primary timing, or per-step allocation observer.
    result["dispatch"]=dict(fn.last)
    assert fn.last["active"]==a.arm and fn.last["scale_preparations"]==int(a.arm=="V")
    grads=freeze([w.grad for w in targets])
    result["gradients"]=grads
    result["exact"]=grads==warm
    dump(a.out,result)
    assert result["exact"] and all(bool(torch.isfinite(w.grad).all()) for w in targets)
    assert inputs(args)==before and freeze(targets)==masters and layer_state(layers)==records
    assert freeze(g.get_state())==noise and freeze(global_state("cuda:0"))==rng
    assert nm._DIRECT_HIDDEN_HISTORY.get() is None
    print("PASS captured",a.mode,a.arm,a.protocol,a.round,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=core.ARMS,required=True)
    p.add_argument("--mode",choices=core.MODES,required=True)
    p.add_argument("--protocol",choices=("memory","lightweight","profile"),required=True)
    p.add_argument("--round",type=int,choices=(0,1,2),default=0)
    a=p.parse_args()
    assert a.round in (1,2) if a.protocol=="lightweight" else a.round==0
    run(a)
