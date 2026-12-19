"""Actual native two-batch research-only compact spike feasibility measurements."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import weakref
import torch

from scripts.research import rsnn_compact_spike_core as c
from scripts.research import rsnn_memory_m4b_probe as memory_probe
from scripts.research import rsnn_memory_m4b_timing as timing_probe
from scripts.research.rsnn_memory_m5c_bench import Profile,WINDOW,MAX_BYTES,MAX_EVENTS
from scripts.tests.test_rsnn_memory_m1 import freeze
from scripts.tests.test_rsnn_rng_contract import global_state
from utils import neuron_models as nm,train_snn as training

TRAIN_BLOB="77291cea62f5529f720bc767f6ec2428217d67c7"
PROBE_BLOB="1bc1574668e6f8a13a06b61ea3b8401b3ee68731"
B,T,H=128,3700,12

def memory_main(arm):
    # Reuse the full accepted native transaction observer. The only isolated
    # research adapter changes the expected *actual FP writer* count, never
    # the counter itself; compact counts are separately validated.
    raw=Path(memory_probe.__file__).read_bytes()
    assert c.blob(raw)==PROBE_BLOB
    original=raw.decode()
    old="        assert observer.hidden_writes==2*T  # M2a remains active in both arms"
    new="        assert observer.hidden_writes=="+("T" if arm=="C" else "2*T")+"  # actual FP writer calls"
    changed=c.reversible(original,[(old,new)])
    ns=dict(__name__="<compact memory adapter>",__file__=memory_probe.__file__)
    exec(compile(changed,"<compact native memory adapter>","exec"),ns)
    return ns

class Observer:
    def __init__(self,protocol,arm,out):
        self.protocol=protocol; self.arm=arm; self.batch=0
        self.rows=[]; self.compact=None; self.materialized=None
        self.prof=Profile(arm,out) if protocol=="diagnostic" else None
        self.events=[]
        self.byte_counts=[]; self.scan_regions=[]
    def __call__(self,label,model,*args):
        if label=="activation":
            self.batch+=1
            assert args==(self.arm=="C",True)
            self.compact=None; self.materialized=None
            self.byte_counts.append(0); self.scan_regions.append([])
        else:
            assert self.batch in (1,2)
            v=args[0]
            if self.arm=="C" and label=="loop_entry":
                assert v.dtype==torch.uint8 and v.shape==(B,T,H)
                self.compact=weakref.ref(v)
            if self.arm=="C" and label=="materialized":
                assert v.dtype==torch.float32 and self.compact() is not None
                assert v.untyped_storage().data_ptr()!=self.compact().untyped_storage().data_ptr()
                self.materialized=weakref.ref(v)
            if self.arm=="C" and label in ("compact_released","returning"):
                assert self.compact() is None and v is self.materialized()
        row=dict(batch=self.batch,label=label)
        if label!="activation":
            row.update(dtype=str(v.dtype) if isinstance(v,torch.Tensor) else None,
                       logical_bytes=v.numel()*v.element_size() if isinstance(v,torch.Tensor) else None,
                       storage_bytes=v.untyped_storage().nbytes() if isinstance(v,torch.Tensor) else None)
        if self.protocol=="memory":
            torch.cuda.synchronize()
            row.update(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                       peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
        elif self.protocol=="diagnostic":
            event=torch.cuda.Event(enable_timing=True); stamp=time.perf_counter_ns()
            event.record(); self.events.append((self.batch,label,stamp,event))
        self.rows.append(row)
    def byte(self,history,t,value,dtype):
        assert self.protocol=="memory" and self.batch in (1,2)
        assert t==self.byte_counts[-1]
        c.write(history,t,value,dtype)
        self.byte_counts[-1]+=1
    def scan(self,history):
        c.validate(history,lambda start,n:self.scan_regions[-1].append([start,n]))
    def begin(self,t):
        if self.batch==2: self.prof.begin(t)
    def end(self,t):
        if self.batch==2: self.prof.end(t)
    def finish(self):
        assert self.batch==2
        if self.prof is None: return None,[]
        self.prof.close()
        p=self.prof.save()
        assert p["status"]=="complete" and p["timesteps"]==p["completed"]==list(WINDOW)
        torch.cuda.synchronize()
        phase=[dict(batch_start=a[0],batch_end=b[0],start=a[1],end=b[1],
                    host_elapsed_seconds=(b[2]-a[2])/1e9,gpu_stream_elapsed_ms=a[3].elapsed_time(b[3]))
               for a,b in zip(self.events,self.events[1:])]
        return p,phase

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=c.ARMS,required=True)
    p.add_argument("--mode",choices=("bellec","frenkel"),required=True)
    p.add_argument("--protocol",choices=("memory","lightweight","diagnostic"),required=True)
    p.add_argument("--round",type=int,required=True)
    a=p.parse_args()
    assert a.round in (1,2) if a.protocol=="lightweight" else a.round==0
    c.verified(a.reference)
    train=a.reference.with_name("train_snn.py")
    raw=train.read_bytes()
    assert c.blob(raw)==TRAIN_BLOB and raw==Path(training.__file__).read_bytes()
    def verified(path,arm):
        assert path==train and arm=="candidate"
        return raw.decode()
    observer=Observer(a.protocol,a.arm,a.out) if a.protocol!="lightweight" else None
    fn=c.function(a.reference,a.arm,observe=observer,
                  profile=observer if a.protocol=="diagnostic" else None,
                  byte_write=observer.byte if a.protocol=="memory" and a.arm=="C" else None,
                  scan=observer.scan if a.protocol=="memory" and a.arm=="C" else None)
    argv=[sys.argv[0],"--reference",str(train),"--out",str(a.out),"--mode",a.mode,"--arm","candidate"]
    if a.protocol!="memory": argv+=["--protocol",a.protocol]
    torch.manual_seed(7654321)
    before=freeze(global_state("cuda:0"))
    try:
        with patch.object(nm.recurrent_layer,"compute_activity",fn),patch.object(sys,"argv",argv):
            if a.protocol=="memory":
                ns=memory_main(a.arm); ns["verified_source"]=verified; ns["main"]()
            else:
                with patch.object(timing_probe,"verified_source",verified):
                    timing_probe.main()
    except BaseException:
        if observer and observer.prof:
            try: observer.prof.close(); observer.prof.save()
            except Exception:
                import traceback
                traceback.print_exc()
        raise
    after=freeze(global_state("cuda:0"))
    assert before==after and fn.decisions==[(a.arm=="C",True)]*2
    row=json.loads(a.out.read_text())
    assert row["arm"]=="candidate" and row["mode"]==a.mode
    profile,phases=observer.finish() if observer else (None,[])
    row.update(arm=a.arm,protocol=a.protocol,round=a.round,reference_blob=c.BLOB,
               generated_source_sha256=__import__("hashlib").sha256(c.sources(a.reference,a.arm,observer is not None,a.protocol=="diagnostic")[0].encode()).hexdigest(),
               qualification=fn.decisions,hidden_boundaries=observer.rows if observer else [],
               hidden_profile=profile,hidden_phase_timing=phases,
               global_rng_before=before,global_rng_after=after,
               compact_write_counts=observer.byte_counts if a.protocol=="memory" else [],
               scan_regions=observer.scan_regions if a.protocol=="memory" else [])
    a.out.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print("PASS compact native",a.protocol,a.mode,a.arm,a.round,flush=True)
if __name__=="__main__": main()
