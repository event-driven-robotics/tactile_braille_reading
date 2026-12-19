"""Independent M5c archive checks, using standard library only."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

ARMS=("R","L","G","V")
MODES=("bellec","frenkel")
DEVICES=("cpu","cuda:0")
DTYPES=("float32","float64")
EQUATIONS=("bo,or->br","br,bi->ri","br,bj->rj","br,bri->ri","br,brj->rj","bo,br->or")
FAULTS=("threshold","autapses","missing_gate","gamma_invalid","late_step","all_frozen","custom_params")
GROUPS=dict(contraction=192,replay=256,native=24,failure=60,nonfinite=8)
B,T,I,H,C=128,3700,24,12,6
WINDOW=list(range(1024,1056))
PHASES=("entry","state_init_entry","state_initialized","loop_complete","finalized","returned")
MAX_EVENTS=250000
MAX_BYTES=32*1024*1024
ORDER=([("memory",m,a,0) for m in MODES for a in ARMS]+
       [("lightweight",m,a,r) for m in MODES for r in (1,2)
        for a in (ARMS if r==1 else tuple(reversed(ARMS)))]+
       [("profile",m,a,0) for m in MODES for a in ARMS])

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def expected_ids():
    out=[f"contraction:{d}/{dt}/{s}/{layout}/{eq}"
         for d,dt,s,layout,eq in itertools.product(DEVICES,DTYPES,range(4),("contiguous","strided"),EQUATIONS)]
    for d,dt,m in itertools.product(DEVICES,DTYPES,MODES):
        prefix=f"{d}/{dt}/{m}"
        out += [f"replay:{prefix}/{j}/{mask}" for j,mask in itertools.product(range(4),range(8))]
        out += [f"native:{prefix}/{bits}" for bits in (None,1,8)]
        out += [f"failure:{prefix}/{k}" for k in FAULTS+(("cpu_disabled",) if d=="cpu" else ())]
        out += [f"nonfinite:{prefix}"]
    return out

def check_oracle(obs,dtype,mode,config,wanted):
    assert obs["oracle_pass"]==wanted
    pairs=obs["oracle_pairs"]
    n=(4*(6+(2 if mode=="bellec" else 0)+(1 if config in (2,3) else 0))+3) if wanted else 0
    assert len(pairs)==n
    rtol,atol=(3e-5,3e-6) if dtype=="float32" else (1e-10,1e-12)
    for pair in pairs:
        actual,expected=pair["actual"],pair["expected"]
        assert len(actual)==len(expected)==math.prod(pair["shape"])
        for a,b in zip(actual,expected):
            assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=atol+rtol*abs(b)

def check_obs(obs,arm,active,steps,hidden,scale,*,oracle=False,dtype="float32",mode="frenkel",config=0):
    assert obs["active"]==active and obs["steps"]==steps
    assert obs["scale_preparations"]==scale
    assert len(obs["trace_versions"])==steps
    want=[(1 if active=="G" else 0) if enabled else None for enabled in hidden]
    assert all(v==want for v in obs["trace_versions"])
    check_oracle(obs,dtype,mode,config,oracle)

def check_tests(out):
    path=out/"correctness.jsonl"
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows)==len({r["id"] for r in rows})==540
    assert [r["id"] for r in rows]==expected_ids()
    assert Counter(r["group"] for r in rows)==GROUPS
    for r in rows:
        group=r["group"]
        arms=("R","L") if group=="contraction" else ARMS
        assert r["id"].startswith(group+":") and r["arms"]==list(arms) and r["exact"] is True
        ev=r["reference"]
        assert r["arm_hashes"]=={a:digest(ev) for a in arms}
        obs=r["observations"]
        fields=r["id"].split(":",1)[1].split("/")
        device,dtype=fields[:2]
        if group=="contraction":
            assert ev["device"]==device and ev["dtype"]=="torch."+dtype
            assert set(obs["strides"])=={"R","L"} and len(obs["operands"])==2
            B0,H0,I0,C0=((1,1,1,1),(2,3,5,4),(7,4,3,2),(128,12,24,6))[int(fields[2])]
            dims=dict(b=B0,r=H0,i=I0,j=H0,o=C0)
            assert ev["shape"]==[dims[k] for k in fields[4].split("->")[1]]
            continue
        mode=fields[2]
        assert set(obs)==set(ARMS)
        if group=="replay":
            j,mask=map(int,fields[3:])
            flags=tuple(bool(mask&(1<<i)) for i in range(3))
            steps=4 if mask else 0
            assert ev["error"] is None and len(ev["steps"])==steps
            assert [v is not None for v in ev["gradients"]]==list(flags)
            assert ev["grad_identity"]==list(flags)
            for a in ARMS:
                active="R" if a=="G" and j in (0,2) else a
                check_obs(obs[a],a,active,steps,flags[:2],int(a=="V" and any(flags[:2])),
                          oracle=mask==7,dtype=dtype,mode=mode,config=j)
                if mask==7:
                    assert obs[a]["oracle_pairs"]==obs["R"]["oracle_pairs"]
        elif group=="native":
            assert len(ev)==2 and all(len(obs[a])==2 for a in ARMS)
            for i,batch in enumerate(ev):
                g=batch["eligibility"]
                assert g["error"] is None and len(g["steps"])==8
                flags=(True,fields[3]!="8",True)
                assert [v is not None for v in g["gradients"]]==list(flags)
                for a in ARMS:
                    check_obs(obs[a][i],a,a,8,flags[:2],int(a=="V"))
        elif group=="failure":
            kind=fields[3]
            reject=kind in ("threshold","autapses","missing_gate","late_step") or (kind=="gamma_invalid" and mode=="frenkel")
            steps=3 if kind=="late_step" else 0 if reject or kind=="all_frozen" else 4
            assert bool(ev["error"])==reject and len(ev["steps"])==steps
            if kind=="late_step":
                assert ev["error"]==["RuntimeError","injected late eligibility step failure"]
            elif reject:
                assert ev["error"][0]=="ValueError"
            if kind in ("threshold","missing_gate"):
                assert ev["gradients"][0] is None and ev["gradients"][2] is not None
            if kind=="all_frozen":
                assert ev["gradients"]==[None,None,None]
            for a in ARMS:
                active="R" if kind in ("custom_params","cpu_disabled") or (a=="G" and kind=="missing_gate") or (a=="V" and kind=="gamma_invalid") else a
                check_obs(obs[a],a,active,steps,(True,True),int(active=="V" and steps>0))
        else:
            assert group=="nonfinite" and ev["error"] is None and len(ev["steps"])==4
            counts,totals=ev["finite_gradient_counts"],ev["gradient_element_counts"]
            assert len(counts)==len(totals)==3 and all(0<=a<=b for a,b in zip(counts,totals))
            assert any(a<b for a,b in zip(counts,totals))
            for a in ARMS:
                check_obs(obs[a],a,a,4,(True,True),int(a=="V"))
    hashes=sum(len(r["arm_hashes"]) for r in rows)
    assert hashes==1776
    print("PASS 540 unique exact cases, 1776 arm hashes and unchanged oracle tolerances",flush=True)
    return dict(cases=len(rows),groups=GROUPS,arm_evidence_hashes=hashes,sha256=sha(path))

def bounds(a,b,kind):
    p="peak_"+kind
    assert 0<=a[kind]<=a[p]<=b[p] and 0<=b[kind]<=b[p]
    lo=b[p] if b[p]>a[p] else max(a[kind],b[kind])
    return dict(lower=lo,upper=b[p],exact=lo==b[p])

def storage(n,logical,distinct=None):
    return {"cuda:0":dict(tensors=n,logical_bytes=logical,
                           distinct_storage_bytes=logical if distinct is None else distinct)} if n else {}

def check_memory(row):
    a=row["allocation"]
    samples=a["samples"]
    assert row["state_released"] is True
    assert [v["phase"] for v in samples]==list(PHASES) and len(a["intervals"])==len(PHASES)-1
    for x,y,z in zip(samples,samples[1:],a["intervals"]):
        assert (z["start"],z["end"])==(x["phase"],y["phase"])
        for k in ("allocated","reserved"):
            assert z[k+"_peak_bounds"]==bounds(x,y,k)
    assert set(a["storage"])=={"state_initialized","loop_complete","finalized"}
    for phase,g in a["storage"].items():
        assert g==dict(state_derivative_traces=storage(2,B*H*(I+H)*4),
                       filtered_eligibility_traces=storage(2,B*H*(I+H)*4) if row["mode"]=="bellec" else {},
                       filtered_hidden_spikes=storage(1,B*H*4),
                       previous_hidden_spikes=storage(1,B*H*4,B*H*4 if phase=="state_initialized" else B*T*H*4),
                       psi_prev={},autaptic_math_weights={},one_hot_targets_cast=storage(1,B*C*4))
    return dict(entry_allocated=samples[0]["allocated"],returned_allocated=samples[-1]["allocated"],
                peak_allocated=samples[-1]["peak_allocated"],peak_reserved=samples[-1]["peak_reserved"],
                peak_increment=samples[-1]["peak_allocated"]-samples[0]["allocated"],allocation=a)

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

def arm_name(p,m,a,r):
    return f"{p}_{m}_{a}"+(f"_round{r}" if p=="lightweight" else "")

def check_profile(row,out):
    w=row["profile"]
    assert w["arm"]==row["arm"] and w["status"]=="complete"
    assert w["timesteps"]==w["completed"]==WINDOW
    assert w["enter_host_ns"]>=0 and w["exit_host_ns"]>=0
    stem=arm_name("profile",row["mode"],row["arm"],0)
    p=out/w["raw_event_file"]
    assert p.parent==out and p.name==stem+"_operators.json" and 0<p.stat().st_size<=MAX_BYTES
    raw=read(p)
    assert raw["window"]==w and 0<len(raw["events"])==w["event_count"]<=MAX_EVENTS
    cpu=[v for v in raw["events"] if device(v)=="CPU"]
    cuda=[v for v in raw["events"] if device(v)=="CUDA"]
    named=lambda v:v["name"].startswith("M5c_")
    scopes=[v for v in cpu if named(v)]
    assert len(cpu)==w["cpu_event_count"] and len(scopes)==w["cpu_named_count"]==32
    assert len(cuda)==w["cuda_event_count"]
    assert sum(map(named,cuda))==w["cuda_named_count"]
    assert sum(not named(v) for v in cuda)==w["cuda_other_count"]>0
    expected=[f"M5c_step_t{t}" for t in WINDOW]
    assert Counter(v["name"] for v in scopes)==Counter(expected)
    by_name={v["name"]:v for v in scopes}
    def inside(s,v):
        return s["thread"]==v["thread"] and s["start_us"]<=v["start_us"]<=v["end_us"]<=s["end_us"]
    previous=None
    for name in expected:
        s=by_name[name]
        if previous is not None:
            assert previous["end_us"]<=s["start_us"]
        previous=s
    counts=Counter(v["name"] for v in cpu)
    for operator,n in (("aten::einsum",0 if row["arm"]=="L" else 4),("aten::bmm",4)):
        ev=[v for v in cpu if v["name"]==operator]
        assert len(ev)==32*n
        assigned=[]
        for name in expected:
            ids=[i for i,v in enumerate(ev) if inside(by_name[name],v)]
            assert len(ids)==n
            assigned+=ids
        assert sorted(assigned)==list(range(len(ev)))
    if row["arm"]=="G":
        assert counts["aten::mul_"]>=64
    averages=Counter()
    for v in w["operator_averages"]:
        if device(v)=="CPU":
            averages[v["name"]]+=v["count"]
    for k in (*expected,"aten::einsum","aten::bmm"):
        assert averages[k]==counts[k]
    assert read(out/(stem+"_operators_summary.json"))==w
    return dict(profile=w,raw_event_bytes=p.stat().st_size,raw_event_sha256=sha(p),
                selected_cpu_counts={k:counts[k] for k in (
                    "aten::einsum","aten::bmm","aten::mul","aten::mul_","aten::add","aten::add_",
                    "aten::unsqueeze","aten::permute","aten::transpose","aten::reshape","aten::view",
                    "aten::select","aten::copy_","aten::clone","aten::contiguous",
                    "cudaLaunchKernel","cudaMemcpyAsync","cudaDeviceSynchronize")})

def check_arm(out,p,m,a,r):
    row=read(out/(arm_name(p,m,a,r)+".json"))
    assert (row["protocol"],row["mode"],row["arm"],row["round"],row["B"],row["T"],row["I"],row["H"],row["C"])==(p,m,a,r,B,T,I,H,C)
    base=read(out/f"memory_{m}_R.json")
    for k in ("inputs","masters","records","initialization","noise","reference_gradients","gradients"):
        assert row[k]==base[k],k
    assert row["exact"] is True and row["gradients"]==row["reference_gradients"]
    assert row["dispatch"]==dict(active=a,scale_preparations=int(a=="V"),steps=T if p=="profile" else 0)
    for v,shape in zip(row["gradients"],([H,I],[H,H],[C,H])):
        assert v["shape"]==shape and v["device"]=="cuda:0" and v["dtype"]=="torch.float32"
    result={"memory":check_memory,"lightweight":check_timing,"profile":lambda v:check_profile(v,out)}[p](row)
    print("PASS",p,m,a,r,"exact isolated evidence",flush=True)
    return result

def final(out):
    tests=check_tests(out)
    expected=[f"{p} {m} {a} {r}" for p,m,a,r in ORDER]
    assert (out/"execution_order.txt").read_text().splitlines()==expected
    results={arm_name(p,m,a,r):check_arm(out,p,m,a,r) for p,m,a,r in ORDER}
    comparisons={}
    for m in MODES:
        medians={a:statistics.median(results[f"lightweight_{m}_{a}_round{r}"]["wall_seconds"] for r in (1,2)) for a in ARMS}
        paired={a:[100*(results[f"lightweight_{m}_{a}_round{r}"]["wall_seconds"]/
                    results[f"lightweight_{m}_R_round{r}"]["wall_seconds"]-1) for r in (1,2)] for a in ARMS[1:]}
        comparisons[m]=dict(median_local_wall_seconds=medians,paired_local_wall_change_percent=paired,
            median_local_wall_change_percent={a:100*(medians[a]/medians["R"]-1) for a in ARMS[1:]},
            local_peak_reduction_bytes={a:results[f"memory_{m}_R"]["peak_allocated"]-
                results[f"memory_{m}_{a}"]["peak_allocated"] for a in ARMS[1:]})
    summary=dict(tests=tests,arms=len(ORDER),profile_windows=8,steps_per_window=32,
                 execution_order=expected,results=results,comparisons=comparisons,
                 disposition="Review required; local eligibility evidence only; no automatic adoption or whole-training screen.")
    (out/"m5c_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("PASS all 32 bounded performance arms; stop at M5c evidence review",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tests-only",action="store_true")
    p.add_argument("--final",action="store_true")
    p.add_argument("--protocol",choices=("memory","lightweight","profile"))
    p.add_argument("--mode",choices=MODES)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--round",type=int,default=0)
    a=p.parse_args()
    if a.tests_only:
        check_tests(a.out)
    elif a.final:
        final(a.out)
    else:
        assert (a.protocol,a.mode,a.arm,a.round) in ORDER
        check_arm(a.out,a.protocol,a.mode,a.arm,a.round)
