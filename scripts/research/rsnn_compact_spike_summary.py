"""Independent saved-evidence identity, science, allocation and timing gates."""
import argparse
import hashlib
import itertools as it
import json
import math
from pathlib import Path
import statistics

MODES=("bellec","frenkel")
ARMS=("R","C")
ORDER=([("memory",m,a,0) for m in MODES for a in (ARMS if m=="bellec" else ARMS[::-1])]
       +[("lightweight",m,a,r) for r in (1,2) for m in MODES for a in (ARMS if (m=="bellec")== (r==1) else ARMS[::-1])]
       +[("diagnostic",m,a,0) for m in MODES for a in (ARMS if m=="frenkel" else ARMS[::-1])])
CAP=262144
BASE_ALLOC=156176896
BASE_RESERVED=169869312
DT=("torch.float32","torch.float64")
DEV=("cpu","cuda:0")
FAULTS=("raw","raw_threshold","raw_reset","syn","both","late","shape","dtype","layout","device","negative_zero","negative","fraction","inf","nan","invalid_raw","invalid_syn","invalid_both","scan","publish_ref","publish_clamp","publish_threshold","materialize")
POSITIONAL=("raw","raw_threshold","raw_reset","syn","shape","dtype","layout","device")
def positions(f):
    return (0,1,2) if f in POSITIONAL else (1,)
def keys():
    return ([("primitive",d,t) for d,t in it.product(DEV,DT)]
        +[("scan",d,n,pos,code) for d,n,pos,code in it.product(DEV,(CAP-1,CAP,CAP+1),(0,1,2),(2,255))]
        +[("clean",t,k,j) for t,k,j in it.product(DT,range(4),range(4))]
        +[("singleton",t,b,n,h) for t,(b,n,h) in it.product(DT,((1,1,1),(1,5,2),(2,1,2),(2,5,1)))]
        +[("oracle",t,k) for t,k in it.product(DT,range(4))]
        +[("fault",t,f,pos) for t,f in it.product(DT,FAULTS) for pos in positions(f)]
        +[("native",t,m,k) for t,m,k in it.product(DT,MODES,(0,1))]
        +[("native_fault",m,f) for m,f in it.product(MODES,("activity","handoff","gradient","preupdate","postupdate"))]
        +[("excluded",d,r) for d,r in it.product(DEV,("debug","extended","bptt_linear","bptt_exponential"))]
        +[("cpu",m) for m in MODES]
        +[("excluded_network",r) for r in ("public","weight_only","input_only","diagnostics")]
        +[("excluded_direct",r) for r in ("public","wrong_scope","strided","subclass","grad","linear","synapse","autocast","inference","forward_ad","function_mode","dispatch_mode")])

def name(p,m,a,r): return f"{p}_{m}_{a}"+(f"_round{r}" if p=="lightweight" else "")
def read(p): return json.loads(p.read_text())
def dump(p,v): p.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n")
def digest(row): return hashlib.sha256(json.dumps(row,sort_keys=True,allow_nan=False).encode()).hexdigest()

def correctness(out):
    rows=[json.loads(line) for line in (out/"correctness.jsonl").read_text().splitlines()]
    expected=keys()
    assert len(rows)==len(expected)==len(set(expected))==210
    assert [tuple(r["key"]) for r in rows]==expected
    for row in rows:
        k=row["key"]; v=row["result"]; group=k[0]
        assert row["sha256"]==digest(v)
        if group=="primitive":
            assert v["codes"]==[0,1]+[2]*9 and len(v["bits"])==11
        elif group=="scan":
            n=k[2]; assert v["coverage"]==[[i,min(CAP,n-i)] for i in range(0,n,CAP)]
        elif group in ("clean","singleton","oracle","fault"):
            r,s=v["R"],v["C"]
            assert r["decisions"]==[[False,True]]*2 and s["decisions"]==[[True,True]]*2
            assert r["draws"]==s["draws"] and r["noise"]==s["noise"]
            assert len(r["forwards"])==len(s["forwards"])==2
            for i,(a,b) in enumerate(zip(r["forwards"],s["forwards"])):
                special=group=="fault" and i==1 and k[2] in ("negative_zero","negative","fraction","inf","nan","scan","materialize")
                for f in ("steps","counters","finite","noise","events","component_flags","draw_attempts"): assert a[f]==b[f]
                if not special:
                    for f in ("output","records","attached"): assert a[f]==b[f]
                    if not (group=="fault" and i==1 and k[2] in ("shape","dtype","layout","device")):
                        assert a["error"]==b["error"]
                f=k[2] if group=="fault" and i==1 else None
                expected_error=None
                if f in ("raw","raw_threshold","raw_reset","both","invalid_raw","invalid_both"):
                    expected_error=["FloatingPointError","Non-finite pre-clamp, threshold difference or reset state"]
                elif f in ("syn","invalid_syn"):
                    expected_error=["FloatingPointError","neuron dynamics: non-finite synaptic history"]
                elif f in ("negative_zero","negative","fraction","inf","nan","scan"):
                    expected_error=["FloatingPointError","Non-binary compact spike observation"]
                elif f=="materialize": expected_error=["RuntimeError","materialization fault"]
                elif f=="late": expected_error=["RuntimeError","late draw"]
                elif f in ("shape","dtype","layout","device"):
                    expected_error=["RuntimeError","Unexpected compact spike observation layout, shape or dtype"]
                elif f and f.startswith("publish_"): expected_error=["RuntimeError",f]
                assert b["error"]==expected_error
                if f in ("negative_zero","negative","fraction","inf","nan","scan","materialize"): assert a["error"] is None
                if f not in ("late","shape","dtype","layout","device"):
                    assert len(b["finite"])==4*len(b["steps"])
                    assert [q[:2] for q in b["finite"]]==[[t,k] for t in range(len(b["steps"])) for k in range(4)]
                if b["error"] is None:
                    assert b["byte"]==b["fp"]==list(range(len(b["steps"])))
                    assert a["fp"]==[t for t in range(len(b["steps"])) for _ in range(2)]
        else:
            assert v["R"]["science"]==v["C"]["science"]
            active=group in ("native","native_fault")
            assert any(q[0] for q in v["C"]["decisions"])==active
            assert not any(q[0] for q in v["R"]["decisions"])
            if group not in ("excluded_direct","excluded_network"):
                assert v["R"]["forward_identity_links"]==v["C"]["forward_identity_links"]==[True]*(2 if group=="native_fault" else 4)
                assert v["R"]["projection_identity_links"]==v["C"]["projection_identity_links"]==v["R"]["forward_identity_links"]
                assert v["R"]["gradient_storage_links"]==v["C"]["gradient_storage_links"]
    dump(out/"correctness_verified.json",dict(cases=len(rows),groups={g:sum(k[0]==g for k in expected) for g in sorted({k[0] for k in expected})}))
    print("PASS exact correctness inventory",len(rows),flush=True)

def bounds(a,b,kind):
    k="peak_"+kind
    assert b[k]>=a[k]>=a[kind]>=0 and b[k]>=b[kind]>=0
    u=b[k]; l=u if u>a[k] else max(a[kind],b[kind])
    return dict(lower=l,upper=u,exact=l==u)

def predicates(calls):
    large=[c for c in calls if c["n"]>1048576]
    assert len(calls)==7 and sorted(c["n"] for c in large)==[2841600,2841600,5683200,5683200]
    assert all(c["regions"]==[[i,min(1048576,c["n"]-i)] for i in range(0,c["n"],1048576)] for c in large)
    assert all(c["regions"]==[[0,c["n"]]] for c in calls if c["n"]<=1048576)

def phases(row,arm):
    common=["activation","loop_entry","loop_complete","raw_entry","raw_accepted","checks_accepted"]
    tail=["refractory_published","clamp_published","threshold_published"]
    labels=common+(["scan_entry","scan_accepted"] if arm=="C" else [])+tail
    labels+=(["release_entry","lists_released","materialize_entry","materialized","compact_released"] if arm=="C" else [])+["returning"]
    assert [(r["batch"],r["label"]) for r in row["hidden_boundaries"]]==[(i,k) for i in (1,2) for k in labels]
    for v in row["hidden_boundaries"]:
        if v["label"]=="activation": continue
        compact=arm=="C" and v["label"] not in ("materialized","compact_released","returning")
        assert v["dtype"]==("torch.uint8" if compact else "torch.float32")
        assert v["logical_bytes"]==v["storage_bytes"]==(5683200 if compact else 22732800)

def memory(row):
    arm=row["arm"]
    assert (row["B"],row["T"],row["I"],row["H"],row["C"])==(128,3700,24,12,6)
    assert len(row["batches"])==2 and row["batches"][1]["prior_alive"]==[False]*4
    for z in row["batches"]:
        assert z["hidden_writes"]==(3700 if arm=="C" else 7400) and z["distinct_storage_bytes"]==68198400
        predicates(z["network_predicates"]); predicates(z["returned_activity"]["predicates"])
        assert len(z["phase_bounds"])==len(z["samples"])-1
        for x,y,p in zip(z["samples"],z["samples"][1:],z["phase_bounds"]):
            assert (p["start"],p["end"])==(x["phase"],y["phase"])
            for kind in ("allocated","reserved"): assert p[kind+"_peak_bounds"]==bounds(x,y,kind)
    t=row["transaction"]
    assert t[0]["phase"]=="train_entry" and t[-1]["phase"]=="train_exit"
    assert len(row["transaction_bounds"])==len(t)-1
    for x,y,p in zip(t,t[1:],row["transaction_bounds"]):
        for kind in ("allocated","reserved"): assert p[kind+"_peak_bounds"]==bounds(x,y,kind)
    assert len(row["input_aliases"])==2 and all(v["same_object"] and v["same_storage"] for v in row["input_aliases"])
    phases(row,arm)
    assert row["compact_write_counts"]==([3700,3700] if arm=="C" else [0,0])
    expected=[[i,min(CAP,5683200-i)] for i in range(0,5683200,CAP)]
    assert row["scan_regions"]==([expected,expected] if arm=="C" else [[],[]])
    b=row["hidden_boundaries"]
    intervals=[]
    for x,y in zip(b,b[1:]):
        if x["batch"]==y["batch"]:
            intervals.append(dict(batch=x["batch"],start=x["label"],end=y["label"],
                                  **{kind:bounds(x,y,kind) for kind in ("allocated","reserved")}))
    return row["measurements"]["train_exit"],intervals

def check(out,p,m,a,r):
    row=read(out/(name(p,m,a,r)+".json"))
    assert (row["protocol"],row["mode"],row["arm"],row["round"])==(p,m,a,r)
    assert row["reference_blob"]=="be5c748572667f05556f48416232e8c7a7354b9c"
    src=out/f"native_{a}_{int(p!='lightweight')}_{int(p=='diagnostic')}.py"
    assert row["generated_source_sha256"]==hashlib.sha256(src.read_bytes()).hexdigest()
    assert row["global_rng_before"]==row["global_rng_after"] and row["qualification"]==[[a=="C",True]]*2
    if p=="memory":
        peak,intervals=memory(row)
        other=out/(name(p,m,"C" if a=="R" else "R",0)+".json")
        if other.exists():
            ref=read(other)
            assert row["scientific"]==ref["scientific"] and row["global_rng_before"]==ref["global_rng_before"]
            for x,y in zip(row["batches"],ref["batches"]):
                for k in ("logical_bytes","distinct_storage_bytes","network_predicates"): assert x[k]==y[k]
                assert x["returned_activity"]["predicates"]==y["returned_activity"]["predicates"]
        dump(out/(name(p,m,a,r)+"_hidden_bounds.json"),intervals)
    else:
        t=row["timing"]
        assert all(math.isfinite(t[k]) and t[k]>0 for k in ("train_wall_seconds","train_cpu_seconds","builder_wall_seconds","samples_per_second"))
        assert len(t["raw_batch_seconds"])==1 and len(t["raw_batch_seconds"][0])==2
        assert all(math.isfinite(v) and v>0 for v in t["raw_batch_seconds"][0])
        ref=read(out/(name("memory",m,"R",0)+".json"))
        assert row["scientific_final"]=={k:v for k,v in ref["scientific"].items() if k not in ("forwards","steps")}
        assert row["global_rng_before"]==ref["global_rng_before"]
        if p=="diagnostic":
            phases(row,a)
            profile=row["hidden_profile"]
            assert profile["status"]=="complete" and profile["timesteps"]==profile["completed"]==list(range(1024,1056))
            raw=out/profile["raw_event_file"]
            assert raw.stat().st_size<=32*1024*1024
            events=read(raw)["events"]
            assert len(events)==profile["event_count"]<=250000
            cpu=[v for v in events if v["device_type"].upper().split(".")[-1]=="CPU"]
            cuda=[v for v in events if v["device_type"].upper().split(".")[-1]=="CUDA"]
            assert [v["name"] for v in sorted(cpu,key=lambda v:v.get("start_us",0)) if v["name"].startswith("M5c_step_t")]==[f"M5c_step_t{i}" for i in range(1024,1056)]
            assert any(not v["name"].startswith("M5c_") for v in cuda)
            assert row["phase_timing"] and row["hidden_phase_timing"]
            assert all(math.isfinite(v[k]) and v[k]>=0 for v in row["hidden_phase_timing"] for k in ("host_elapsed_seconds","gpu_stream_elapsed_ms"))
        else: assert not row["hidden_boundaries"] and not row["hidden_profile"] and not row["phase_timing"]
    print("PASS",name(p,m,a,r),flush=True)
    return row

def allocation(out):
    modes={}
    for m in MODES:
        peaks={a:check(out,"memory",m,a,0)["measurements"]["train_exit"] for a in ARMS}
        assert peaks["R"]["peak_allocated"]==BASE_ALLOC and peaks["R"]["peak_reserved"]==BASE_RESERVED,"reference reproduction blocker"
        r,g=peaks["R"]["peak_allocated"],peaks["C"]["peak_allocated"]
        modes[m]=dict(allocated={a:peaks[a]["peak_allocated"] for a in ARMS},
                      reserved={a:peaks[a]["peak_reserved"] for a in ARMS},
                      reduction_fraction=1-g/r,meets_5pct=100*g<=95*r,no_over_5pct_regression=100*g<=105*r)
    passed=any(v["meets_5pct"] for v in modes.values()) and all(v["no_over_5pct_regression"] for v in modes.values())
    result=dict(modes=modes,practical_memory_screen_pass=passed)
    dump(out/"allocation_gate.json",result)
    print("ALLOCATION GATE",passed,flush=True)
    return passed

def final(out):
    correctness(out)
    passed=allocation(out)
    order=ORDER if passed else ORDER[:4]
    assert (out/"execution_order.txt").read_text().splitlines()==[" ".join(map(str,v)) for v in order]
    assert {p.name for p in out.glob("*.json") if p.name in {name(*v)+".json" for v in ORDER}}=={name(*v)+".json" for v in order}
    result=dict(arms=len(order),practical_memory_screen_pass=passed,runtime_review_required=None,
                disposition="Review; no automatic adoption.")
    if passed:
        rows={name(*v):check(out,*v) for v in order}
        runtime={}
        for m in MODES:
            raw={a:[rows[name("lightweight",m,a,r)]["timing"]["train_wall_seconds"] for r in (1,2)] for a in ARMS}
            paired=[g/r-1 for r,g in zip(raw["R"],raw["C"])]
            runtime[m]=dict(raw_seconds=raw,paired_changes=paired,median_paired_change=statistics.median(paired),
                           ratio_of_medians_change=statistics.median(raw["C"])/statistics.median(raw["R"])-1,
                           review_required=statistics.median(paired)>.05)
        result.update(runtime=runtime,runtime_review_required=any(v["review_required"] for v in runtime.values()))
    dump(out/"summary.json",result)
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--correctness",action="store_true"); p.add_argument("--allocation",action="store_true"); p.add_argument("--final",action="store_true")
    p.add_argument("--protocol"); p.add_argument("--mode"); p.add_argument("--arm"); p.add_argument("--round",type=int,default=0)
    a=p.parse_args()
    if a.correctness: correctness(a.out)
    elif a.allocation: allocation(a.out)
    elif a.final: final(a.out)
    else:
        assert (a.protocol,a.mode,a.arm,a.round) in ORDER
        check(a.out,a.protocol,a.mode,a.arm,a.round)
