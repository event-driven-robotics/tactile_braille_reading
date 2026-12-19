"""Independent saved-evidence checks and local descriptive summary."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

ARMS=("R","F","C")
ORDER=([("memory",a,0) for a in ARMS]+
       [("lightweight",a,1) for a in ARMS]+
       [("lightweight",a,2) for a in reversed(ARMS)]+
       [("profile",a,0) for a in ARMS])
GROUPS=dict(native_clean=24,native_fault=32,boundary=4,late_draw=4,
            natural_fault=4,late_publication=4,eligibility=24,excluded_network=20,excluded_direct=9)
B,T,H=128,3700,12
WINDOW=list(range(1024,1056))
MAX_EVENTS=250000
MAX_BYTES=32*1024*1024
RAW="Non-finite pre-clamp, threshold difference or reset state"
SYN="neuron dynamics: non-finite synaptic history"
PHASES=["entry","loop_entry","loop_complete","raw_entry","raw_accepted",
        "checks_accepted","refractory_published","clamp_published","threshold_published","returned"]

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),
                                     allow_nan=False).encode()).hexdigest()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check_tests(out):
    path=out/"correctness.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows)==len({r["id"] for r in rows})==sum(GROUPS.values())==125
    assert Counter(r["group"] for r in rows)==GROUPS
    for r in rows:
        group=r["group"]
        assert r["id"].startswith(group+":") and r["arms"]==list(ARMS) and r["exact"] is True
        ev=r["reference"]
        assert r["arm_hashes"]=={a:digest(ev) for a in ARMS}
        if group in ("native_clean","native_fault","boundary","late_draw","natural_fault","late_publication"):
            assert len(ev["forwards"])==2 and ev["forwards"][0]["error"] is None
            assert bool(ev["forwards"][1]["error"])==(group in ("native_fault","late_draw","natural_fault","late_publication"))
            for i,f in enumerate(ev["forwards"]):
                if group=="late_draw" and i:
                    assert f["error"]==["RuntimeError","injected late threshold sampling failure"]
                    assert f["flags"] is None and f["marks"]==["loop_entry"]
                    steps=2
                else:
                    raw,syn=f["flags"]
                    assert raw and len(raw)==len(syn) and all(type(v) is bool for v in raw+syn)
                    steps=len(raw)
                    error=RAW if not all(raw) else SYN if not all(syn) else None
                    if group=="late_publication" and i:
                        assert error is None and f["error"]==["RuntimeError","injected threshold publication failure"]
                    else:
                        assert f["error"]==(None if error is None else ["FloatingPointError",error])
                    marks=["loop_entry","loop_complete","raw_entry"]
                    if all(raw):
                        marks.append("raw_accepted")
                        if all(syn):
                            marks+=["checks_accepted","refractory_published","clamp_published","threshold_published"]
                    if group=="late_publication" and i:
                        assert marks.pop()=="threshold_published"
                    assert f["marks"]==marks
                assert [(v[0],v[1]) for v in f["calls"]]==[(t,k) for t in range(steps) for k in range(4)]
                assert all(v[2]==(2 if i==0 else 1)*3 for v in f["calls"])
                events=[]
                for t in range(steps):
                    events += [["step",t],["finite",t,0],["finite",t,1],["finite",t,2],
                               ["write",t],["write",t],["finite",t,3]]
                assert f["events"]==events
                assert len(f["ref_masks"])==len(f["step_values"])==len(f["counter_values"])==steps
                assert len(f["component_flags"])==4*steps
                if f["flags"] is not None:
                    flags=f["component_flags"]
                    assert f["flags"]==[[all(flags[4*t:4*t+3]) for t in range(steps)],flags[3::4]]
                for a in ARMS:
                    obs=r["observations"][a][i]
                    if group=="native_clean":
                        j=int(r["id"].rsplit("/",1)[1])
                        wanted=(a=="F" and j in (0,2,3,5)) or (a=="C" and j in (0,3,4,5))
                    else:
                        wanted=a!="R"
                    assert obs["active"]==wanted
                    n=steps+(1 if group=="late_draw" and i and a=="C" else 0)
                    assert obs["bool_writes"]==(list(range(n)) if wanted else [])
                if group=="boundary":
                    assert steps==1 and f["clamp_masks"]==[[[False,True,True]]*(2 if i==0 else 1)]
                if f["error"] is None:
                    assert len(f["output"])==2 and f["failure_attached"] is None
                else:
                    assert f["failure_attached"]==([False,False,True] if group=="late_publication" and i else [True,True,True])
        elif group=="eligibility":
            assert len(ev)==2
            for i,batch in enumerate(ev):
                assert len(batch["gradients"])==3 and len(batch["traces"])==8
                for a in ARMS:
                    assert r["observations"][a][i]==dict(active=a!="R",bool_writes=list(range(8)) if a!="R" else [])
                assert batch["gradients"][0] is not None and batch["gradients"][2] is not None
                assert (batch["gradients"][1] is None)==r["id"].endswith("/8")
        elif group=="excluded_network":
            assert ev["activation"]==[[False,False]]
        elif group=="excluded_direct":
            route=r["id"].rsplit("/",1)[1]
            assert ev["activation"]==[[False,route in ("cpu_disabled","unsupported_dtype")]]
    print("PASS 125 unique exact three-arm cases and evidence digests")
    return dict(cases=len(rows),groups=GROUPS,arm_evidence_hashes=3*len(rows),sha256=sha(path))

def bounds(a,b,kind):
    p="peak_"+kind
    assert 0<=a[kind]<=a[p]<=b[p] and 0<=b[kind]<=b[p]
    lo=b[p] if b[p]>a[p] else max(a[kind],b[kind])
    return dict(lower=lo,upper=b[p],exact=lo==b[p])

def check_memory(row):
    a=row["allocation"]
    samples=a["samples"]
    assert [s["phase"] for s in samples]==PHASES and len(a["intervals"])==len(PHASES)-1
    for x,y,z in zip(samples,samples[1:],a["intervals"]):
        assert (z["start"],z["end"])==(x["phase"],y["phase"])
        for k in ("allocated","reserved"):
            assert z[k+"_peak_bounds"]==bounds(x,y,k)
    assert a["old_released"] is True and a["step_lists_released"] is True
    assert set(a["previous"])==set(PHASES[1:-1])
    for phase,state in a["previous"].items():
        n={"refractory_published":1,"clamp_published":2,"threshold_published":3}.get(phase,0)
        expected=[False]*n+[True]*(3-n)
        assert state==dict(attached=expected,alive=expected)
    for phase,groups in a["recording_storage"].items():
        assert phase in ("loop_entry","loop_complete")
        assert set(groups)=={"refractory","clamp"}
        for k,name in zip(("F","C"),("refractory","clamp")):
            direct=row["arm"]==k
            n=1 if direct else T if phase=="loop_complete" else 0
            expected={"cuda:0":dict(tensors=n,logical_bytes=B*T*H,
                                      distinct_storage_bytes=B*T*H)} if n else {}
            assert groups[name]==expected
    assert set(a["recording_storage"])=={"loop_entry","loop_complete"}
    return dict(peak_allocated=samples[-1]["peak_allocated"],
                peak_reserved=samples[-1]["peak_reserved"],
                peak_increment=samples[-1]["peak_allocated"]-samples[0]["allocated"],
                entry_allocated=samples[0]["allocated"],returned_allocated=samples[-1]["allocated"],
                intervals=a["intervals"],allocation=a)

def check_timing(row):
    t=row["timing"]
    for k in ("wall_seconds","process_cpu_seconds","steps_per_second"):
        assert type(t[k]) in (int,float) and math.isfinite(t[k]) and t[k]>0
    assert t["steps_per_second"]==T/t["wall_seconds"]
    for k in ("entry","exit"):
        assert 0<=t[k]["allocated"]<=t[k]["reserved"]
    return t

def device(v):
    return v["device_type"].upper().split(".")[-1]

def check_profile(row,out):
    w=row["profile"]
    assert w["arm"]==row["arm"] and w["status"]=="complete"
    assert w["timesteps"]==w["completed"]==WINDOW
    assert w["enter_host_ns"]>=0 and w["exit_host_ns"]>=0
    p=out/w["raw_event_file"]
    assert p.parent==out and p.name==f"profile_{row['arm']}_operators.json"
    assert 0<p.stat().st_size<=MAX_BYTES
    raw=read(p)
    assert raw["window"]==w and 0<len(raw["events"])==w["event_count"]<=MAX_EVENTS
    cpu=[v for v in raw["events"] if device(v)=="CPU"]
    cuda=[v for v in raw["events"] if device(v)=="CUDA"]
    named=lambda v:v["name"].startswith("M2c_")
    scopes=[v for v in cpu if named(v)]
    assert len(cpu)==w["cpu_event_count"] and len(scopes)==w["cpu_named_count"]==32
    assert len(cuda)==w["cuda_event_count"]
    assert sum(map(named,cuda))==w["cuda_named_count"]
    assert sum(not named(v) for v in cuda)==w["cuda_other_count"]>0
    expected=[f"M2c_step_t{t}" for t in WINDOW]
    assert Counter(v["name"] for v in scopes)==Counter(expected)
    by_name={v["name"]:v for v in scopes}
    predicates=[v for v in cpu if v["name"]=="aten::isfinite"]
    assert len(predicates)==128
    def inside(s,v):
        return s["thread"]==v["thread"] and s["start_us"]<=v["start_us"]<=v["end_us"]<=s["end_us"]
    assigned=[]
    previous=None
    for name in expected:
        s=by_name[name]
        if previous is not None:
            assert previous["end_us"]<=s["start_us"]
        previous=s
        ids=[i for i,v in enumerate(predicates) if inside(s,v)]
        assert len(ids)==4
        assigned+=ids
    assert sorted(assigned)==list(range(128))
    counts=Counter()
    for v in w["operator_averages"]:
        if device(v)=="CPU":
            counts[v["name"]]+=v["count"]
    assert counts["aten::isfinite"]==128
    assert {k:v for k,v in counts.items() if k.startswith("M2c_")}==dict.fromkeys(expected,1)
    assert read(out/f"profile_{row['arm']}_operators_summary.json")==w
    return dict(profile=w,raw_event_bytes=p.stat().st_size,raw_event_sha256=sha(p),
                selected_cpu_counts={k:counts.get(k,0) for k in (
                    "aten::isfinite","aten::all","aten::stack","aten::copy_","aten::select",
                    "aten::slice","aten::gt","aten::ge","cudaLaunchKernel","cudaMemcpyAsync",
                    "cudaDeviceSynchronize")})

def arm_name(p,a,r):
    return f"{p}_{a}"+(f"_round{r}" if p=="lightweight" else "")

def check_arm(out,p,a,r):
    row=read(out/(arm_name(p,a,r)+".json"))
    assert (row["protocol"],row["arm"],row["round"],row["B"],row["T"],row["H"])==(p,a,r,B,T,H)
    base=read(out/"memory_R.json")
    for k in ("inputs","init","prior","evidence"):
        assert row[k]==base[k],k
    assert len(row["evidence"]["output"])==2
    for v in row["evidence"]["output"]:
        assert v["shape"]==[B,T,H] and v["stride"]==[T*H,H,1]
        assert v["dtype"]=="torch.float32" and v["device"]=="cuda:0" and v["offset"]==0
    for v in row["evidence"]["records"][0][:2]:
        assert v["shape"]==[B,T,H] and v["stride"]==[T*H,H,1]
        assert v["dtype"]=="torch.bool" and v["device"]=="cuda:0" and v["offset"]==0
    result={"memory":check_memory,"lightweight":check_timing,"profile":lambda v:check_profile(v,out)}[p](row)
    print("PASS",p,a,r,"exact local evidence")
    return result

def final(out):
    tests=check_tests(out)
    expected=[f"{p} {a} {r}" for p,a,r in ORDER]
    assert (out/"execution_order.txt").read_text().splitlines()==expected
    results={arm_name(p,a,r):check_arm(out,p,a,r) for p,a,r in ORDER}
    medians={a:statistics.median(results[f"lightweight_{a}_round{r}"]["wall_seconds"] for r in (1,2))
             for a in ARMS}
    paired={a:[100*(results[f"lightweight_{a}_round{r}"]["wall_seconds"]/
                    results[f"lightweight_R_round{r}"]["wall_seconds"]-1) for r in (1,2)]
            for a in ("F","C")}
    summary=dict(tests=tests,arms=len(ORDER),profile_windows=3,steps_per_window=32,
                 execution_order=expected,results=results,median_local_wall_seconds=medians,
                 paired_local_wall_change_percent=paired,
                 median_local_wall_change_percent={a:100*(medians[a]/medians["R"]-1) for a in ("F","C")},
                 local_peak_reduction_bytes={a:results["memory_R"]["peak_allocated"]-
                    results[f"memory_{a}"]["peak_allocated"] for a in ("F","C")},
                 disposition="Review required; local hidden-forward evidence only; no automatic adoption or whole-training screen.")
    (out/"m2c_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("PASS all twelve accepted performance arms; stop at M2c evidence review")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tests-only",action="store_true")
    p.add_argument("--final",action="store_true")
    p.add_argument("--protocol",choices=("memory","lightweight","profile"))
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--round",type=int,default=0)
    a=p.parse_args()
    if a.tests_only:
        check_tests(a.out)
    elif a.final:
        final(a.out)
    else:
        assert (a.protocol,a.arm,a.round) in ORDER
        check_arm(a.out,a.protocol,a.arm,a.round)
