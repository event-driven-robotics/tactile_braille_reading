"""M5b bounded isolated integrity measurements (no neuron training)."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from unittest.mock import patch
import weakref

import torch

from scripts.research import rsnn_memory_m5b_core as core
from scripts.research.rsnn_memory_m5a_probe import storage_summary, bounds
from scripts.tests.test_rsnn_memory_m1 import freeze

T = 3700
B,H = 128,12
BANK = 8
WINDOW = range(1024,1056)
MAX_EVENTS = 250000
MAX_BYTES = 32*1024*1024


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def bank_fixture():
    # Deterministic distinct ordinary FP32 inputs. No temporal history or RNG
    # consumption in the measured loop. Input values are all finite.
    x = torch.arange(B*H,device="cuda:0",dtype=torch.float32).reshape(B,H)
    return [[((x+3*i+5*k)%29-14)/8 for k in range(4)] for i in range(BANK)]


def cuda_sample(label):
    torch.cuda.synchronize()
    return dict(phase=label,allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


class Allocation:
    def __init__(self,arm):
        self.arm=arm
        self.samples=[]
        self.refs=[]
        self.groups={}
        self.copy_calls=0

    def mark(self,label):
        self.samples.append(cuda_sample(label))

    def observe(self,label,*args):
        self.mark(label)
        if label=="filled":
            raw,syn=args
            for name,group in (("raw",raw),("synaptic",syn)):
                if self.arm=="S":
                    assert type(group) is torch.Tensor
                    assert group.shape==(T,) and group.dtype==torch.bool
                    assert group.device.type=="cuda" and group.is_contiguous()
                    tensors=(group,)
                else:
                    assert type(group) is list and len(group)==T
                    assert all(v.shape==torch.Size([]) and v.dtype==torch.bool
                               and v.device.type=="cuda" for v in group)
                    tensors=group
                self.refs.extend(weakref.ref(v) for v in tensors)
                self.groups[name]=storage_summary(tensors)
            assert len({ref().untyped_storage().data_ptr() for ref in self.refs})==len(self.refs)
            assert self.copy_calls==(2*T if self.arm=="S" else 0)

    def invoke(self,fn,bank):
        orig=torch.Tensor.copy_
        def observed_copy(destination,source,*args,**kw):
            # Python-level explicit scalar writes only; no tensor or view kept.
            assert self.arm=="S" and destination.shape==source.shape==torch.Size([])
            assert destination.dtype==source.dtype==torch.bool
            assert destination.device==source.device
            result=orig(destination,source,*args,**kw)
            self.copy_calls+=1
            return result
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.mark("entry")
        with patch.object(torch.Tensor,"copy_",observed_copy):
            assert fn(bank,T,self.observe) is None
        self.mark("returned")
        assert all(ref() is None for ref in self.refs)
        assert [x["phase"] for x in self.samples]==[
            "entry","filled","raw_accepted","synaptic_accepted","returned"]
        intervals=[dict(start=a["phase"],end=b["phase"],
                        allocated_peak_bounds=bounds(a,b,"allocated"),
                        reserved_peak_bounds=bounds(a,b,"reserved"))
                   for a,b in zip(self.samples,self.samples[1:])]
        return dict(samples=self.samples,intervals=intervals,flag_storage=self.groups,
                    explicit_copy_calls=self.copy_calls,flags_released=True,
                    note="Synchronized diagnostic boundary observations, not primary runtime.")


class Profile:
    def __init__(self,arm,out):
        self.arm=arm
        self.out=out
        self.prof=None
        self.step_scope=None
        self.region=None
        self.timesteps=[]
        self.enter_ns=None
        self.exit_ns=None
        self.closed=False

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
        assert self.prof is not None and not self.closed
        self.timesteps.append(t)
        self.step_scope=torch.profiler.record_function(f"M5b_integrity_step_t{t}")
        self.step_scope.__enter__()
        self.region=torch.profiler.record_function(f"M5b_raw_state_t{t}")
        self.region.__enter__()

    def synaptic(self,t):
        if t not in WINDOW:
            return
        assert self.timesteps[-1]==t
        self.region.__exit__(None,None,None)
        self.region=torch.profiler.record_function(f"M5b_synaptic_t{t}")
        self.region.__enter__()

    def end(self,t):
        if t not in WINDOW:
            return
        assert self.timesteps[-1]==t
        self.close_step()
        if t==WINDOW.stop-1:
            self.close_prof()

    def close_step(self):
        if self.region is not None:
            self.region.__exit__(None,None,None)
            self.region=None
        if self.step_scope is not None:
            self.step_scope.__exit__(None,None,None)
            self.step_scope=None

    def close_prof(self):
        if self.prof is not None and not self.closed:
            self.closed=True
            start=time.perf_counter_ns()
            self.prof.__exit__(None,None,None)
            self.exit_ns=time.perf_counter_ns()-start

    def finish(self):
        # Plain timestep-specific names avoid C++ demangling collisions.
        # Save bounded raw records before validating annotation coverage.
        event_path=self.out.with_name(self.out.stem+"_operators.json")
        summary_path=self.out.with_name(self.out.stem+"_operators_summary.json")
        meta=dict(arm=self.arm,timesteps=self.timesteps,enter_host_ns=self.enter_ns,
                  exit_host_ns=self.exit_ns,raw_event_file=event_path.name,
                  status="limit_or_incomplete")
        write_json(summary_path,meta)
        assert self.prof is not None and self.closed
        events=self.prof.events()
        numeric=("count","cpu_time_total","self_cpu_time_total","device_time_total",
                 "self_device_time_total","cpu_memory_usage","self_cpu_memory_usage",
                 "device_memory_usage","self_device_memory_usage")
        averages=[dict(name=ev.key,device_type=str(ev.device_type),
                       **{k:getattr(ev,k) for k in numeric if hasattr(ev,k)})
                  for ev in self.prof.key_averages()]
        meta.update(event_count=len(events),operator_averages=averages)
        write_json(summary_path,meta)
        assert len(events)<=MAX_EVENTS
        rows=[]
        for ev in events:
            row=dict(name=ev.name,device_type=str(ev.device_type))
            for k in (*numeric,"id","thread","device_index","is_async","is_legacy"):
                v=getattr(ev,k,None)
                if isinstance(v,(int,float,bool,str)):
                    row[k]=v
            tr=getattr(ev,"time_range",None)
            if tr is not None:
                row["start_us"],row["end_us"]=tr.start,tr.end
            row["kernels"]=[dict(name=k.name,device=k.device,duration_us=k.duration)
                            for k in getattr(ev,"kernels",())]
            rows.append(row)
        cpu=[v for v in rows if v["device_type"].upper().split(".")[-1]=="CPU"]
        cuda=[v for v in rows if v["device_type"].upper().split(".")[-1]=="CUDA"]
        named=lambda v:v["name"].startswith("M5b_")
        meta.update(cpu_event_count=len(cpu),cpu_named_region_count=sum(map(named,cpu)),
                    cuda_event_count=len(cuda),cuda_named_region_count=sum(map(named,cuda)),
                    cuda_other_event_count=sum(not named(v) for v in cuda))
        # Capture completeness is not annotation correctness. The independent
        # checker validates the raw rows, including exact per-step coverage.
        if self.timesteps==list(WINDOW) and rows:
            meta["status"]="complete"
        payload=json.dumps(dict(window=meta,events=rows),allow_nan=False,
                           separators=(",",":"))+"\n"
        if len(payload.encode("utf-8"))>MAX_BYTES:
            meta["status"]="limit_or_incomplete"
            meta["attempted_raw_bytes"]=len(payload.encode("utf-8"))
            write_json(summary_path,meta)
            raise AssertionError("Raw event payload exceeds original cap")
        event_path.write_text(payload,encoding="utf-8")
        write_json(summary_path,meta)
        assert meta["status"]=="complete"
        return meta


def timed(fn,bank):
    # Identical short warmup in a separate invocation, with no retained flags.
    torch.cuda.synchronize()
    before=time.perf_counter()
    assert fn(bank,32) is None
    torch.cuda.synchronize()
    warmup=time.perf_counter()-before
    entry=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
    torch.cuda.synchronize()
    wall=time.perf_counter()
    cpu=time.process_time()
    assert fn(bank,T) is None
    torch.cuda.synchronize()
    wall=time.perf_counter()-wall
    cpu=time.process_time()-cpu
    exit=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
    return dict(warmup_steps=32,warmup_wall_seconds=warmup,entry=entry,exit=exit,
                wall_seconds=wall,process_cpu_seconds=cpu,steps_per_second=T/wall,
                note="Local integrity loop only; original final decisions included.")


def run(args):
    # Verify the same exact pinned reference and compile the actual generated
    # fragments before measuring; no source transformation inside the loop.
    core.source(args.reference)
    core.native_code(args.reference,args.arm)
    fn=core.local_function(args.arm,args.protocol)
    bank=bank_fixture()
    assert len(bank)==BANK and all(len(row)==4 for row in bank)
    flat=[v for row in bank for v in row]
    assert all(v.shape==(B,H) and v.dtype==torch.float32 and v.is_contiguous()
               and v.device.type=="cuda" for v in flat)
    before=freeze(bank)
    inputs=storage_summary(flat)
    del flat
    result=dict(arm=args.arm,protocol=args.protocol,round=args.round,
                B=B,H=H,T=T,bank_size=BANK,bank_evidence=before,bank_storage=inputs,
                source_blob=core.BASE_BLOB,final_decisions="both accepted")
    if args.protocol=="memory":
        result["allocation"]=Allocation(args.arm).invoke(fn,bank)
    elif args.protocol=="lightweight":
        result["timing"]=timed(fn,bank)
    else:
        prof=Profile(args.arm,args.out)
        try:
            assert fn(bank,T,prof) is None
        except BaseException:
            # Preserve a bounded partial capture without masking the original
            # failure; the outer runner archives logs and evidence.
            try:
                prof.close_step()
                prof.close_prof()
                prof.finish()
            except Exception:
                import traceback
                traceback.print_exc()
            raise
        finally:
            prof.close_step()
            prof.close_prof()
        result["profile"]=prof.finish()
    assert freeze(bank)==before
    result["bank_unchanged"]=True
    write_json(args.out,result)
    print("PASS",args.protocol,args.arm,args.round,
          json.dumps({k:v for k,v in result.items() if k not in ("bank_evidence","profile")},allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--arm",choices=core.ARMS,required=True)
    p.add_argument("--protocol",choices=("memory","lightweight","profile"),required=True)
    p.add_argument("--round",type=int,choices=(0,1,2),default=0)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    assert (a.round in (1,2)) if a.protocol=="lightweight" else a.round==0
    run(a)
