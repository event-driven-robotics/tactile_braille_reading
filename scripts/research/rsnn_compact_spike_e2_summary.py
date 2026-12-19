"""Independent evidence checker for E2; no CUDA or training imports."""
import argparse
import collections
import hashlib
import itertools as it
import json
from pathlib import Path
import statistics
import tempfile
from scripts.research import rsnn_compact_spike_summary as legacy

MODES=("bellec","frenkel")
ARMS=("R","C","E2")
ORDER=([("memory",m,a,0) for m in MODES for a in (ARMS if m=="bellec" else ARMS[::-1])]
       +[("lightweight",m,a,r) for r in (1,2) for m in MODES for a in (ARMS if (m=="bellec")== (r==1) else ARMS[::-1])]
       +[("diagnostic",m,a,0) for m in MODES for a in (ARMS if m=="frenkel" else ARMS[::-1])])
name,read,dump,digest=(legacy.name,legacy.read,legacy.dump,legacy.digest)
DT=("torch.float32","torch.float64")
DEV=("cpu","cuda:0")
SHAPES=((1,1,1),(1,5,12),(2,1,3),(2,5,1),(3,7,5),(128,3700,12),(1,3,32))
C_ALLOC=146659840
C_RESERVED=182452224

def primitive_keys():
    return [(d,dt,b,t,h,i) for d,dt,(b,t,h) in it.product(DEV,DT,SHAPES) for i in sorted({0,t//2,t-1})]

def classification(dt,v):
    return 0 if v==0 else 1 if v==(0x3f800000 if dt=="torch.float32" else 0x3ff0000000000000) else 2

def primitive(out):
    rows=[json.loads(line) for line in (out/"primitive.jsonl").read_text().splitlines()]
    assert len(rows)==len(primitive_keys())==68
    assert [tuple(r["key"]) for r in rows]==primitive_keys()
    profiles=[]
    for index,row in enumerate(rows):
        d,dt,b,t,h,i=row["key"]
        # Independently specify the raw pattern sequence used by the fixture.
        sign=1<<31 if dt=="torch.float32" else 1<<63
        one=0x3f800000 if dt=="torch.float32" else 0x3ff0000000000000
        exp=0x7f800000 if dt=="torch.float32" else 0x7ff0000000000000
        frac=0x7fffff if dt=="torch.float32" else 0xfffffffffffff
        unsigned=[0,one,sign,sign|one,one-1,one+1,1,sign|1,frac,sign|frac,
                  exp-1,sign|(exp-1),exp,sign|exp,exp|1,sign|exp|1,exp|frac,sign|exp|frac,
                  exp|(frac//2+1),sign|exp|(frac//2+1)]
        bits=[v if v<sign else v-2*sign for v in unsigned]
        assert row["source_bits"]==[bits[(i+j)%len(bits)] for j in range(b*h)]
        expected=[classification(dt,v) for v in row["source_bits"]]
        assert len(expected)==b*h and row["actual"]==row["expected"]==expected
        assert row["source_bits"]==row["source_bits_after"] and row["source_version"]==row["source_version_after"]
        assert row["source_immutable"] and row["guard_slices"] and row["outer_return_identity"]
        dst,base,src=[row[k] for k in ("destination_metadata","base_metadata","source_metadata")]
        assert dst==row["destination_metadata_after"] and base==row["base_metadata_after"] and src==row["source_metadata_after"]
        assert src["shape"]==[b,h] and src["stride"]==[h,1] and src["offset"]==0
        assert dst["shape"]==[b,h] and dst["stride"]==[t*h,1] and dst["offset"]==i*h
        assert base["shape"]==[b,t,h] and base["stride"]==[t*h,h,1] and base["offset"]==0
        assert dst["storage"]==base["storage"] and dst["data"]==base["data"]+i*h
        assert dst["dtype"]==base["dtype"]=="torch.uint8" and src["dtype"]==dt
        assert dst["device"]==base["device"]==src["device"]==d
        assert dst["bytes"]==base["bytes"]==b*t*h and src["storage"]!=base["storage"]
        buf=bytearray(b"\xff"*(b*t*h))
        for j in range(b):
            start=(j*t+i)*h
            buf[start:start+h]=bytes(expected[j*h:(j+1)*h])
        assert hashlib.sha256(buf).hexdigest()==row["history_sha256"]
        sweep=row["singleton_patterns"]
        if (b,t,h)==(1,1,1):
            assert [v for v,_ in sweep]==bits and len(sweep)==20
            assert collections.Counter(code for _,code in sweep)=={0:1,1:1,2:18}
            assert all(classification(dt,v)==code for v,code in sweep)
        else: assert not sweep
        if d.startswith("cuda"):
            alloc=row["outer_allocation"]
            assert len(alloc)==3 and len(set(alloc))==1 and alloc[0]>0
        else: assert row["outer_allocation"] is None
        require=d.startswith("cuda") and (b,t,h) in ((1,1,1),(3,7,5),(128,3700,12)) and i==t//2
        if require:
            p=row["profile"]; assert p["file"]==f"outer_{index}.json"
            f=out/p["file"]; assert f.stat().st_size<=2*1024*1024
            assert hashlib.sha256(f.read_bytes()).hexdigest()==p["sha256"]
            events=read(f); assert len(events)==p["events"]<=4096
            cpu=[v for v in events if v["device"].upper().split(".")[-1]=="CPU"]
            names=[v["name"] for v in cpu]
            assert names.count("aten::where")==1 and names.count("cudaLaunchKernel")==1
            assert any(v["device"].upper().split(".")[-1]=="CUDA" for v in events)
            outer=next(v for v in cpu if v["name"]=="aten::where")
            assert "device_memory_usage" in outer and "self_device_memory_usage" in outer
            assert not any(n in ("aten::copy_","aten::_to_copy","aten::clone","aten::contiguous","aten::empty","aten::empty_like","aten::empty_strided","aten::resize_") or "memcpy" in n.lower() for n in names)
            assert all(v.get("device_memory_usage",0)<=0 and v.get("self_device_memory_usage",0)<=0 for v in events)
            profiles.append(p["file"])
        else: assert row["profile"] is None
    assert len(profiles)==6
    rng=read(out/"primitive_rng.json"); assert rng["before"]==rng["after"]
    dump(out/"primitive_verified.json",dict(cases=len(rows),cuda_outer_allocation_cases=34,
        raw_outer_profiles=profiles,pass_gate=True,
        limitation="No additional PyTorch tracked outer allocation or profiled copy/extra launch in tested geometry; not a claim about untracked driver workspace."))
    print("PASS 68 primitive cases, 34 CUDA allocation checks, six outer profiles",flush=True)

def correctness_keys():
    return legacy.keys()+[("write_partial",dt,p) for dt in DT for p in (0,1,2)]

def correctness(out):
    rows=[json.loads(line) for line in (out/"correctness.jsonl").read_text().splitlines()]
    expected=correctness_keys()
    assert len(rows)==len(expected)==len(set(expected))==216
    assert [tuple(r["key"]) for r in rows]==expected
    control=[]
    for row in rows:
        k,v=row["key"],row["result"]
        assert digest(v)==row["sha256"]
        if k[0]=="write_partial":
            assert v["C"]==v["E2"]
            a=v["E2"]; assert a["decisions"]==[[True,True]]*2
            z=a["forwards"][1]
            assert z["error"]==["RuntimeError","private partial write"]
            assert z["attached"]==[True]*3 and not z["regions"]
            assert len(z["byte"])==len(z["steps"])-1 and len(z["finite"])==4*len(z["byte"])+3
            assert z["marks"]==["loop_entry"]
        elif k[0] in ("primitive","scan"):
            control.append(row)
        else:
            assert v["C"]==v["E2"]
            r={a:v[a] for a in ("R","C")}
            control.append(dict(key=k,result=r,sha256=digest(r)))
    # Execute the immutable accepted R/C evidence checker against a derived
    # projection; retain the derived projection and checker result in flat archive.
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        f=p/"correctness.jsonl"
        f.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in control))
        legacy.correctness(p)
        (out/"rc_correctness_projection.jsonl").write_bytes(f.read_bytes())
        (out/"rc_correctness_verified.json").write_bytes((p/"correctness_verified.json").read_bytes())
    dump(out/"correctness_verified.json",dict(cases=len(rows),historical_cases=len(control),
        incremental_partial_write_cases=6,compact_rows_exact=True,pass_gate=True))
    print("PASS 210 historical cases and six controlled partial writes",flush=True)

def e2_check(out,p,m,r):
    row=read(out/(name(p,m,"E2",r)+".json"))
    assert (row["protocol"],row["mode"],row["arm"],row["round"])==(p,m,"E2",r)
    assert row["reference_blob"]=="be5c748572667f05556f48416232e8c7a7354b9c"
    src=out/f"native_E2_{int(p!='lightweight')}_{int(p=='diagnostic')}.py"
    assert row["generated_source_sha256"]==hashlib.sha256(src.read_bytes()).hexdigest()
    assert row["global_rng_before"]==row["global_rng_after"] and row["qualification"]==[[True,True]]*2
    if p=="memory":
        peak,intervals=legacy.memory(dict(row,arm="C"))
        dump(out/(name(p,m,"E2",r)+"_hidden_bounds.json"),intervals)
        for arm in ("R","C"):
            f=out/(name(p,m,arm,r)+".json")
            if not f.exists(): continue
            ref=read(f)
            assert row["scientific"]==ref["scientific"] and row["global_rng_before"]==ref["global_rng_before"]
            for x,y in zip(row["batches"],ref["batches"]):
                for k in ("logical_bytes","distinct_storage_bytes","network_predicates"): assert x[k]==y[k]
                assert x["returned_activity"]["predicates"]==y["returned_activity"]["predicates"]
    else:
        import math
        t=row["timing"]
        assert all(math.isfinite(t[k]) and t[k]>0 for k in ("train_wall_seconds","train_cpu_seconds","builder_wall_seconds","samples_per_second"))
        assert len(t["raw_batch_seconds"])==1 and len(t["raw_batch_seconds"][0])==2
        assert all(math.isfinite(v) and v>0 for v in t["raw_batch_seconds"][0])
        for arm in ("R","C"):
            ref=read(out/(name("memory",m,arm,0)+".json"))
            assert row["scientific_final"]=={k:v for k,v in ref["scientific"].items() if k not in ("forwards","steps")}
            assert row["global_rng_before"]==ref["global_rng_before"]
        if p=="diagnostic":
            legacy.phases(row,"C")
            profile=row["hidden_profile"]
            assert profile["arm"]=="E2" and profile["status"]=="complete"
            assert profile["timesteps"]==profile["completed"]==list(range(1024,1056))
            raw=out/profile["raw_event_file"]; assert raw.stat().st_size<=32*1024*1024
            events=read(raw)["events"]; assert len(events)==profile["event_count"]<=250000
            cpu=[v for v in events if v["device_type"].upper().split(".")[-1]=="CPU"]
            cuda=[v for v in events if v["device_type"].upper().split(".")[-1]=="CUDA"]
            assert [v["name"] for v in sorted(cpu,key=lambda v:v.get("start_us",0)) if v["name"].startswith("M5c_step_t")]==[f"M5c_step_t{i}" for i in range(1024,1056)]
            assert any(not v["name"].startswith("M5c_") for v in cuda)
            assert row["phase_timing"] and row["hidden_phase_timing"]
            assert all(math.isfinite(v[k]) and v[k]>=0 for v in row["hidden_phase_timing"] for k in ("host_elapsed_seconds","gpu_stream_elapsed_ms"))
        else: assert not row["hidden_boundaries"] and not row["hidden_profile"] and not row["phase_timing"]
    print("PASS",name(p,m,"E2",r),flush=True)
    return row

def check(out,p,m,a,r):
    return e2_check(out,p,m,r) if a=="E2" else legacy.check(out,p,m,a,r)

def allocation(out):
    modes={}
    for m in MODES:
        rows={a:check(out,"memory",m,a,0) for a in ARMS}
        assert rows["R"]["scientific"]==rows["C"]["scientific"]==rows["E2"]["scientific"]
        peaks={a:rows[a]["measurements"]["train_exit"] for a in ARMS}
        assert (peaks["R"]["peak_allocated"],peaks["R"]["peak_reserved"])==(legacy.BASE_ALLOC,legacy.BASE_RESERVED),"R reproduction blocker"
        assert (peaks["C"]["peak_allocated"],peaks["C"]["peak_reserved"])==(C_ALLOC,C_RESERVED),"C reproduction blocker"
        r,c,e=[peaks[a]["peak_allocated"] for a in ARMS]
        modes[m]=dict(allocated={a:peaks[a]["peak_allocated"] for a in ARMS},reserved={a:peaks[a]["peak_reserved"] for a in ARMS},
                      reduction_vs_R=1-e/r,change_vs_C=e/c-1,meets_5pct=100*e<=95*r,no_over_5pct_regression=100*e<=105*r)
    passed=any(v["meets_5pct"] for v in modes.values()) and all(v["no_over_5pct_regression"] for v in modes.values())
    dump(out/"allocation_gate.json",dict(modes=modes,practical_memory_screen_pass=passed))
    print("ALLOCATION GATE",passed,flush=True)
    return passed

def counts(out,row):
    profile=row["hidden_profile"]
    events=read(out/profile["raw_event_file"])["events"]
    cpu=collections.Counter(v["name"] for v in events if v["device_type"].upper().split(".")[-1]=="CPU")
    return {k:cpu[k] for k in ("cudaLaunchKernel","aten::where","aten::eq","aten::full","aten::masked_fill_","aten::copy_","aten::isfinite")}

def final(out):
    primitive(out); correctness(out)
    passed=allocation(out)
    order=ORDER if passed else ORDER[:6]
    assert (out/"execution_order.txt").read_text().splitlines()==[" ".join(map(str,v)) for v in order]
    assert {p.name for p in out.glob("*.json") if p.name in {name(*v)+".json" for v in ORDER}}=={name(*v)+".json" for v in order}
    result=dict(arms=len(order),practical_memory_screen_pass=passed,runtime_review_required=None,
                disposition="Review; no automatic adoption.")
    if passed:
        rows={name(*v):check(out,*v) for v in order}
        runtime={}; profiles={}
        for m in MODES:
            raw={a:[rows[name("lightweight",m,a,r)]["timing"]["train_wall_seconds"] for r in (1,2)] for a in ARMS}
            pairs={}
            for a,b in (("C","R"),("E2","R"),("E2","C")):
                paired=[x/y-1 for x,y in zip(raw[a],raw[b])]
                pairs[a+"_vs_"+b]=dict(paired_changes=paired,median_paired_change=statistics.median(paired),
                    ratio_of_medians_change=statistics.median(raw[a])/statistics.median(raw[b])-1,
                    faster_pairs=sum(v<0 for v in paired))
            runtime[m]=dict(raw_seconds=raw,comparisons=pairs,
                            review_required=pairs["E2_vs_R"]["median_paired_change"]>.05)
            counts_by={a:counts(out,rows[name("diagnostic",m,a,0)]) for a in ARMS}
            assert len({v["aten::isfinite"] for v in counts_by.values()})==1
            # Actual nested selection route and no extra explicit copy at native
            # geometry; do not require a hypothesized kernel-launch reduction.
            assert counts_by["E2"]["aten::where"]-counts_by["C"]["aten::where"]==64
            assert counts_by["E2"]["aten::copy_"]-counts_by["C"]["aten::copy_"]==-32
            profiles[m]=dict(counts=counts_by,incremental_E2_minus_C={k:counts_by["E2"][k]-counts_by["C"][k] for k in counts_by["C"]},
                             launches_reduced=counts_by["E2"]["cudaLaunchKernel"]<counts_by["C"]["cudaLaunchKernel"])
        result.update(runtime=runtime,runtime_review_required=any(v["review_required"] for v in runtime.values()),
                      profiles=profiles)
    dump(out/"summary.json",result); print(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--primitive",action="store_true"); p.add_argument("--correctness",action="store_true")
    p.add_argument("--allocation",action="store_true"); p.add_argument("--final",action="store_true")
    p.add_argument("--protocol"); p.add_argument("--mode"); p.add_argument("--arm"); p.add_argument("--round",type=int,default=0)
    a=p.parse_args()
    if a.primitive: primitive(a.out)
    elif a.correctness: correctness(a.out)
    elif a.allocation: allocation(a.out)
    elif a.final: final(a.out)
    else:
        assert (a.protocol,a.mode,a.arm,a.round) in ORDER
        check(a.out,a.protocol,a.mode,a.arm,a.round)
