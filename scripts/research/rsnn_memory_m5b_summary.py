"""Independent M5b evidence validation; no automatic candidate selection."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

ARMS=("R","S","A")
BASE_BLOB="be5c748572667f05556f48416232e8c7a7354b9c"
GROUP_COUNTS=dict(truth=128,single=148,multi=32,empty=16,native_clean=24,
                  native_fault=32,excluded_network=20,excluded_direct=9)
ORDER=([("memory",a,0) for a in ARMS]+
       [("lightweight",a,1) for a in ARMS]+
       [("lightweight",a,2) for a in reversed(ARMS)]+
       [("profile",a,0) for a in ARMS])
T=3700
WINDOW=list(range(1024,1056))
MAX_EVENTS=250000
MAX_BYTES=32*1024*1024
RAW_ERROR="Non-finite pre-clamp, threshold difference or reset state"
SYN_ERROR="neuron dynamics: non-finite synaptic history"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()


def expected_decisions(raw,syn):
    assert len(raw)==len(syn) and raw and all(type(v) is bool for v in raw+syn)
    if not all(raw):
        return ["FloatingPointError",RAW_ERROR],["filled"]
    if not all(syn):
        return ["FloatingPointError",SYN_ERROR],["filled","raw_accepted"]
    return None,["filled","raw_accepted","synaptic_accepted"]


def check_tests(out):
    rows=[json.loads(line) for line in (out/"correctness.jsonl").read_text().splitlines()]
    assert len(rows)==len({r["id"] for r in rows})==409
    assert Counter(r["group"] for r in rows)==GROUP_COUNTS
    for row in rows:
        group=row["group"]
        assert row["id"].startswith(group+":") and row["arms"]==list(ARMS) and row["exact"] is True
        ev=row["evidence"]
        ref=ev["reference"]
        assert ev["arm_hashes"]=={a:digest(ref) for a in ARMS}
        if group in ("truth","single","multi","empty"):
            raw=ref["flags"]["raw"]
            syn=ref["flags"]["synaptic"]
            err,marks=expected_decisions(raw,syn)
            assert ref["exception"]==err and ref["decisions"]==marks
            steps=len(raw)
            assert steps==(1 if group in ("truth","empty") else 7)
            assert [(v[0],v[1]) for v in ref["calls"]]==[(t,k) for t in range(steps) for k in range(4)]
            if group=="truth":
                bits=int(row["id"].rsplit("/",1)[1])
                assert 0<=bits<16
                assert raw==[not bool(bits&7)] and syn==[not bool(bits&8)]
            if group=="single":
                j=int(row["id"].rsplit("/",1)[1])
                assert 0<=j<37
                er=[True]*7
                es=[True]*7
                if j:
                    t=(0,3,6)[(j-1)//12]
                    k=((j-1)%12)//3
                    (er if k<3 else es)[t]=False
                assert raw==er and syn==es
            if group=="empty":
                k=int(row["id"].rsplit("/",1)[1])
                assert raw==syn==[True]
                assert [v[2] for v in ref["calls"]]==[0 if i==k else 6 for i in range(4)]
        elif group in ("native_clean","native_fault"):
            fwd=ref["forwards"]
            assert len(fwd)==2 and fwd[0]["error"] is None
            if group=="native_fault":
                assert fwd[1]["error"] is not None
            else:
                assert fwd[1]["error"] is None
            for index,step in enumerate(fwd):
                raw,syn=step["flags"]
                err,_=expected_decisions(raw,syn)
                assert step["error"]==err
                marks=["raw_entry"]
                if all(raw):
                    marks.append("raw_accepted")
                    if all(syn):
                        marks += ["checks_accepted","refractory_published","clamp_published","threshold_published"]
                assert step["marks"]==marks
                steps=len(raw)
                assert [(v[0],v[1]) for v in step["calls"]]==[(t,k) for t in range(steps) for k in range(4)]
                assert all(v[2]==(2 if index==0 else 1)*3 for v in step["calls"])
                events=[]
                for t in range(steps):
                    events += [["step",t],["finite",t,0],["finite",t,1],["finite",t,2],
                               ["write",t],["write",t],["finite",t,3]]
                assert step["events"]==events
            assert len(ref["publication"])==(3 if group=="native_fault" else 6)
    print("PASS 409 unique three-arm exact cases and independent evidence checks")
    return dict(cases=len(rows),arm_comparisons=len(rows)*3,groups=GROUP_COUNTS,
                correctness_sha256=hashlib.sha256((out/"correctness.jsonl").read_bytes()).hexdigest())


def finite(x):
    return type(x) in (float,int) and math.isfinite(x)


def bounds(a,b,kind):
    peak="peak_"+kind
    assert 0<=a[kind]<=a[peak]<=b[peak] and 0<=b[kind]<=b[peak]
    hi=b[peak]
    lo=hi if hi>a[peak] else max(a[kind],b[kind])
    return dict(lower=lo,upper=hi,exact=lo==hi)


def check_memory(row):
    arm=row["arm"]
    a=row["allocation"]
    samples=a["samples"]
    assert [s["phase"] for s in samples]==["entry","filled","raw_accepted","synaptic_accepted","returned"]
    assert len(a["intervals"])==4
    for s,t,i in zip(samples,samples[1:],a["intervals"]):
        assert (i["start"],i["end"])==(s["phase"],t["phase"])
        for k in ("allocated","reserved"):
            assert i[k+"_peak_bounds"]==bounds(s,t,k)
    assert a["flags_released"] is True
    assert a["explicit_copy_calls"]==(2*T if arm=="S" else 0)
    assert set(a["flag_storage"])=={"raw","synaptic"}
    for v in a["flag_storage"].values():
        assert v=={"cuda:0":dict(tensors=1 if arm=="S" else T,
                                logical_bytes=T,distinct_storage_bytes=T)}
    entry,filled,_,_,exit=samples
    return dict(entry_allocated=entry["allocated"],filled_allocated=filled["allocated"],
                filled_allocated_increment=filled["allocated"]-entry["allocated"],
                whole_peak_allocated=exit["peak_allocated"],
                whole_peak_reserved=exit["peak_reserved"],
                peak_allocated_increment=exit["peak_allocated"]-entry["allocated"],
                peak_reserved_increment=exit["peak_reserved"]-entry["reserved"],
                returned_allocated=exit["allocated"],evidence=a)


def check_timing(row):
    t=row["timing"]
    assert t["warmup_steps"]==32
    for k in ("warmup_wall_seconds","wall_seconds","process_cpu_seconds","steps_per_second"):
        assert finite(t[k]) and t[k]>0
    assert t["steps_per_second"]==T/t["wall_seconds"]
    for k in ("entry","exit"):
        assert 0<=t[k]["allocated"]<=t[k]["reserved"]
    return t


def check_profile(row,out):
    w=row["profile"]
    assert w["arm"]==row["arm"] and w["timesteps"]==WINDOW and w["status"]=="complete"
    assert w["enter_host_ns"]>=0 and w["exit_host_ns"]>=0
    path=out/w["raw_event_file"]
    assert path.parent==out and path.name==f"profile_{row['arm']}_operators.json"
    assert path.stat().st_size<=MAX_BYTES
    raw=read(path)
    assert raw["window"]==w
    events=raw["events"]
    assert 0<len(events)==w["event_count"]<=MAX_EVENTS
    def device(v):
        return v["device_type"].upper().split(".")[-1]
    cpu=[v for v in events if device(v)=="CPU"]
    cuda=[v for v in events if device(v)=="CUDA"]
    named=lambda v:v["name"].startswith("M5b_")
    scopes=[v for v in cpu if named(v)]
    assert len(cpu)==w["cpu_event_count"]
    assert len(scopes)==w["cpu_named_region_count"]==96
    assert len(cuda)==w["cuda_event_count"]
    assert sum(map(named,cuda))==w["cuda_named_region_count"]
    assert sum(not named(v) for v in cuda)==w["cuda_other_event_count"]>0
    expected={f"M5b_{kind}_t{t}" for t in WINDOW
              for kind in ("integrity_step","raw_state","synaptic")}
    assert Counter(v["name"] for v in scopes)==Counter(expected), "Missing/duplicate CPU scope"
    by_name={v["name"]:v for v in scopes}
    predicates=[v for v in cpu if v["name"]=="aten::isfinite"]
    assert len(predicates)==128
    def inside(outer,inner):
        return (outer["thread"]==inner["thread"] and
                outer["start_us"]<=inner["start_us"]<=inner["end_us"]<=outer["end_us"])
    previous=None
    assigned=[]
    for t in WINDOW:
        step,raw_state,syn=(by_name[f"M5b_{kind}_t{t}"]
                            for kind in ("integrity_step","raw_state","synaptic"))
        assert inside(step,raw_state) and inside(step,syn)
        assert raw_state["end_us"]<=syn["start_us"]
        if previous is not None:
            assert previous["end_us"]<=step["start_us"]
        previous=step
        r=[i for i,v in enumerate(predicates) if inside(raw_state,v)]
        s=[i for i,v in enumerate(predicates) if inside(syn,v)]
        assert len(r)==3 and len(s)==1
        assigned.extend(r+s)
    assert sorted(assigned)==list(range(128))
    counts=Counter()
    for v in w["operator_averages"]:
        if device(v)=="CPU":
            counts[v["name"]]+=v["count"]
    assert counts["aten::isfinite"]==128
    assert {k:v for k,v in counts.items() if k.startswith("M5b_")}==dict.fromkeys(expected,1)
    assert read(out/f"profile_{row['arm']}_operators_summary.json")==w
    return dict(profile=w,raw_event_bytes=path.stat().st_size,
                raw_event_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                selected_counts={k:counts.get(k,0) for k in (
                    "aten::isfinite","aten::all","aten::stack","aten::logical_and",
                    "aten::copy_","cudaLaunchKernel","cudaDeviceSynchronize")})


def arm_name(protocol,arm,round):
    return f"{protocol}_{arm}"+(f"_round{round}" if protocol=="lightweight" else "")


def check_arm(out,protocol,arm,round):
    row=read(out/(arm_name(protocol,arm,round)+".json"))
    assert (row["protocol"],row["arm"],row["round"])==(protocol,arm,round)
    assert row["source_blob"]==BASE_BLOB
    assert (row["B"],row["H"],row["T"],row["bank_size"])==(128,12,T,8)
    assert row["bank_unchanged"] is True and row["final_decisions"]=="both accepted"
    assert row["bank_storage"]=={"cuda:0":dict(tensors=32,logical_bytes=196608,distinct_storage_bytes=196608)}
    bank=row["bank_evidence"]
    assert len(bank)==8 and all(len(v)==4 for v in bank)
    for v in (t for group in bank for t in group):
        assert v["dtype"]=="torch.float32" and v["device"]=="cuda:0"
        assert v["shape"]==[128,12] and v["stride"]==[12,1] and v["offset"]==0
        assert len(v["sha256"])==64
    assert bank==read(out/"memory_R.json")["bank_evidence"]
    fn={"memory":check_memory,"lightweight":check_timing,"profile":lambda r:check_profile(r,out)}[protocol]
    result=fn(row)
    print("PASS",protocol,arm,round,"local integrity evidence")
    return result


def final(out):
    tests=check_tests(out)
    expected=[" ".join((p,a,str(r))) for p,a,r in ORDER]
    assert (out/"execution_order.txt").read_text().splitlines()==expected
    results={arm_name(p,a,r):check_arm(out,p,a,r) for p,a,r in ORDER}
    medians={a:statistics.median(results[f"lightweight_{a}_round{r}"]["wall_seconds"] for r in (1,2))
             for a in ARMS}
    paired={a:[100*(results[f"lightweight_{a}_round{r}"]["wall_seconds"]/
                    results[f"lightweight_R_round{r}"]["wall_seconds"]-1) for r in (1,2)]
            for a in ("S","A")}
    summary=dict(tests=tests,arms=len(ORDER),profile_windows=3,steps_per_window=32,
                 execution_order=expected,results=results,median_local_wall_seconds=medians,
                 paired_local_wall_change_percent=paired,
                 median_local_wall_change_percent={a:100*(medians[a]/medians["R"]-1) for a in ("S","A")},
                 disposition="Research evidence review required; no production adoption, whole-training effect, statistical speedup or practical-screen decision.")
    (out/"m5b_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    for a in ARMS:
        m=results[f"memory_{a}"]
        print(a,"filled increment",m["filled_allocated_increment"],"peak increment",m["peak_allocated_increment"],
              "local median wall",medians[a])
    print("PASS twelve isolated performance arms, three bounded windows; stop at feasibility review")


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
