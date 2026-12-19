"""Independent saved-record checks and descriptive native M5c.2 performance review."""
import argparse
import json
import math
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET

MODES=("bellec","frenkel")
ARMS=("R","G")
FOCUSED=400
FULL=3005+FOCUSED
ORDER=([("memory",m,a,0) for m in MODES for a in (ARMS if m=="bellec" else ARMS[::-1])]+
       [("lightweight",m,a,r) for r in (1,2,3) for m in MODES
        for a in (ARMS if (m=="bellec")==(r%2==1) else ARMS[::-1])]+
       [("diagnostic",m,a,0) for m in MODES for a in (ARMS if m=="frenkel" else ARMS[::-1])])
PHASES=("batch_received","transfer_entry","transfer_complete","batch_check_entry","batch_finite_entry",
        "batch_finite_accepted","batch_check_accepted","zero_grad_complete","forward_entry",
        "forward_exit_before_evidence","forward_evidence_complete","returned_activity_entry",
        "returned_activity_accepted","returned_scope_exit","history_unpack_complete","score_entry","score_complete",
        "eligibility_entry","eligibility_complete","handoff_cleanup_complete","loss_complete","monitoring_complete",
        "pre_update_entry","pre_update_accepted","optimizer_evidence_entry","optimizer_step_entry",
        "optimizer_step_complete","optimizer_evidence_complete","optimizer_wrapper_complete",
        "masters_accepted","optimizer_state_accepted","m1_cleanup_entry","m1_cleanup_complete")

def name(p,m,a,r):
    return f"{p}_{m}_{a}"+(f"_round{r}" if p=="lightweight" else "")

def read(path):
    return json.loads(path.read_text())

def junit(path,expected):
    cases=ET.parse(path).getroot().findall(".//testcase")
    keys={(v.attrib["classname"],v.attrib["name"]) for v in cases}
    bad=[v.attrib["name"] for v in cases if any(v.find(k) is not None for k in ("error","failure","skipped"))]
    assert len(cases)==len(keys)==expected and not bad,(len(cases),expected,bad)
    print("PASS",expected,"unique passing tests; zero failures, errors or skips",flush=True)

def bounds(a,b,kind):
    k="peak_"+kind
    assert b[k]>=a[k]>=a[kind]>=0 and b[k]>=b[kind]>=0
    upper=b[k]; lower=upper if upper>a[k] else max(a[kind],b[kind])
    return dict(lower=lower,upper=upper,exact=lower==upper)

def predicates(calls):
    large=[c for c in calls if c["n"]>1048576]
    assert len(calls)==7
    assert sorted(c["n"] for c in large)==[2841600,2841600,5683200,5683200]
    assert all(c["regions"]==[[i,min(1048576,c["n"]-i)] for i in range(0,c["n"],1048576)] for c in large)
    assert all(c["regions"]==[[0,c["n"]]] for c in calls if c["n"]<=1048576)

def memory(row):
    assert (row["B"],row["T"],row["I"],row["H"],row["C"])==(128,3700,24,12,6)
    assert row["qualification_decisions"]==([True,True] if row["arm"]=="G" else [])
    assert len(row["batches"])==2 and row["batches"][1]["prior_alive"]==[False]*4
    for z in row["batches"]:
        assert z["hidden_writes"]==7400 and z["distinct_storage_bytes"]==68198400
        predicates(z["network_predicates"])
        predicates(z["returned_activity"]["predicates"])
        for x,y,p in zip(z["samples"],z["samples"][1:],z["phase_bounds"]):
            assert (p["start"],p["end"])==(x["phase"],y["phase"])
            for kind in ("allocated","reserved"):
                assert p[kind+"_peak_bounds"]==bounds(x,y,kind)
        assert len(z["phase_bounds"])==len(z["samples"])-1
        check=z["returned_activity"]
        for kind in ("allocated","reserved"):
            assert check[kind+"_peak_bounds"]==bounds(check["entry"],check["exit"],kind)
    t=row["transaction"]
    assert [(v["batch"],v["phase"]) for v in t]==[(0,"train_entry")]+[(i,k) for i in (1,2) for k in PHASES]+[(2,"train_exit")]
    assert len(row["transaction_bounds"])==len(t)-1
    for x,y,z in zip(t,t[1:],row["transaction_bounds"]):
        assert (z["batch_start"],z["batch_end"],z["start"],z["end"])==(x["batch"],y["batch"],x["phase"],y["phase"])
        for kind in ("allocated","reserved"):
            assert z[kind+"_peak_bounds"]==bounds(x,y,kind)
    assert len(row["input_aliases"])==2
    assert all(v["same_object"] and v["same_storage"] and v["logical_bytes"]==45465600 for v in row["input_aliases"])
    for x in t:
        if x["phase"] in ("eligibility_entry","eligibility_complete","history_unpack_complete"):
            assert x["last_forward_alive"]==[True,True,True,False] and x["input_alive"]
        if x["phase"]=="handoff_cleanup_complete":
            assert x["last_forward_alive"]==[False,False,True,False] and not x["input_alive"]
        if x["phase"]=="m1_cleanup_complete":
            assert x["last_forward_alive"]==[False]*4 and not x["input_alive"]
    return row["measurements"]["train_exit"]

def timing(row):
    t=row["timing"]
    for k in ("train_wall_seconds","train_cpu_seconds","builder_wall_seconds","samples_per_second"):
        assert math.isfinite(t[k]) and t[k]>0
    assert t["samples_per_second"]==256/t["train_wall_seconds"]
    assert len(t["raw_batch_seconds"])==1 and len(t["raw_batch_seconds"][0])==2
    assert all(math.isfinite(v) and v>0 for v in t["raw_batch_seconds"][0])
    assert t["raw_native_metrics"]["timing_batch_count"]==[2]
    phase=row["phase_timing"]
    if row["protocol"]=="diagnostic":
        assert phase and (phase[0]["batch_start"],phase[0]["start"])==(0,"train_entry")
        assert (phase[-1]["batch_end"],phase[-1]["end"])==(2,"train_exit")
        labels={(v["batch_start"],v["start"]) for v in phase}
        for i in (1,2):
            for k in ("batch_received","transfer_entry","batch_finite_entry","forward_entry","network_activity_entry",
                      "returned_activity_entry","score_entry","eligibility_entry","eligibility_complete",
                      "loss_complete","monitoring_complete","optimizer_step_entry","m1_cleanup_complete"):
                assert (i,k) in labels
        assert all(math.isfinite(v[k]) and v[k]>=0 for v in phase
                   for k in ("host_elapsed_seconds","gpu_stream_elapsed_ms"))
        assert all((x["batch_end"],x["end"])==(y["batch_start"],y["start"]) for x,y in zip(phase,phase[1:]))
    else:
        assert not phase
    return t

def check(out,p,m,a,r):
    row=read(out/(name(p,m,a,r)+".json"))
    assert (row["protocol"],row["mode"],row["arm"],row["round"])==(p,m,a,r)
    blobs=read(out/"source_blobs.json")
    assert row["source_blob"]==blobs[a]
    assert row["global_rng_before"]==row["global_rng_after"]
    if p=="memory":
        memory(row)
        other=out/(name(p,m,"G" if a=="R" else "R",0)+".json")
        if other.exists():
            ref=read(other)
            assert row["scientific"]==ref["scientific"]
            assert row["global_rng_before"]==ref["global_rng_before"]
            for x,y in zip(row["batches"],ref["batches"]):
                for k in ("logical_bytes","distinct_storage_bytes","hidden_writes","network_predicates"):
                    assert x[k]==y[k]
                assert x["returned_activity"]["predicates"]==y["returned_activity"]["predicates"]
    else:
        timing(row)
        ref=read(out/(name("memory",m,"R",0)+".json"))
        assert row["scientific_final"]=={k:v for k,v in ref["scientific"].items() if k not in ("forwards","steps")}
        assert row["global_rng_before"]==ref["global_rng_before"]
    print("PASS saved native evidence",p,m,a,r,flush=True)
    return row

def final(out):
    junit(out/"focused.xml",FOCUSED)
    junit(out/"full_regression.xml",FULL)
    assert (out/"execution_order.txt").read_text().splitlines()==[" ".join(map(str,v)) for v in ORDER]
    results={name(*v):check(out,*v) for v in ORDER}
    modes={}
    for m in MODES:
        peaks={a:memory(results[name("memory",m,a,0)]) for a in ARMS}
        allocated=1-peaks["G"]["peak_allocated"]/peaks["R"]["peak_allocated"]
        raw={a:[results[name("lightweight",m,a,r)]["timing"]["train_wall_seconds"] for r in (1,2,3)] for a in ARMS}
        paired=[g/r-1 for r,g in zip(raw["R"],raw["G"])]
        medians={a:statistics.median(v) for a,v in raw.items()}
        ranges={a:(max(v)-min(v))/medians[a] for a,v in raw.items()}
        modes[m]=dict(peak_allocated={a:v["peak_allocated"] for a,v in peaks.items()},
                      peak_reserved={a:v["peak_reserved"] for a,v in peaks.items()},
                      allocated_reduction_fraction=allocated,
                      raw_wall_seconds=raw,paired_runtime_change_fraction=paired,
                      median_paired_runtime_change_fraction=statistics.median(paired),
                      ratio_of_medians_change_fraction=medians["G"]/medians["R"]-1,
                      median_wall_seconds=medians,relative_range=ranges,
                      faster_pairs=sum(x<0 for x in paired),
                      runtime_review_required=statistics.median(paired)>.05)
    screen=any(v["allocated_reduction_fraction"]>=.05 for v in modes.values()) and all(v["allocated_reduction_fraction"]>=-.05 for v in modes.values())
    result=dict(modes=modes,practical_memory_screen_pass=screen,
                runtime_review_required=any(v["runtime_review_required"] for v in modes.values()),
                arms=len(ORDER),focused=FOCUSED,full=FULL,
                disposition="Review required; no automatic adoption or retention exception.")
    (out/"m5c2_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--junit",choices=("focused","full_regression"))
    p.add_argument("--final",action="store_true")
    p.add_argument("--protocol",choices=("memory","lightweight","diagnostic"))
    p.add_argument("--mode",choices=MODES)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--round",type=int,default=0)
    a=p.parse_args()
    if a.junit:
        junit(a.out/(a.junit+".xml"),FOCUSED if a.junit=="focused" else FULL)
    elif a.final:
        final(a.out)
    else:
        assert (a.protocol,a.mode,a.arm,a.round) in ORDER
        check(a.out,a.protocol,a.mode,a.arm,a.round)
