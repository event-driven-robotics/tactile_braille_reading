"""E2 exact domain and outer-output qualification (separate pre-native gate)."""
import argparse
import hashlib
import itertools as it
import json
from pathlib import Path
import warnings
import torch
from scripts.research import rsnn_compact_spike_e2_core as e
from scripts.tests.test_rsnn_memory_m1 import freeze
from scripts.tests.test_rsnn_rng_contract import global_state

SHAPES=((1,1,1),(1,5,12),(2,1,3),(2,5,1),(3,7,5),(128,3700,12),(1,3,32))
DT=("torch.float32","torch.float64")
DEV=("cpu","cuda:0")
CAP_EVENTS=4096
CAP_BYTES=2*1024*1024

def keys():
    return [(d,dt,b,t,h,i) for d,dt,(b,t,h) in it.product(DEV,DT,SHAPES)
            for i in sorted({0,t//2,t-1})]

def patterns(dt):
    if dt==torch.float32:
        width=32; sign=1<<31; one=0x3f800000; exp=0x7f800000; frac=0x7fffff
    else:
        width=64; sign=1<<63; one=0x3ff0000000000000; exp=0x7ff0000000000000; frac=0xfffffffffffff
    bits=[0,one,sign,sign|one,one-1,one+1,1,sign|1,frac,sign|frac,
          exp-1,sign|(exp-1),exp,sign|exp,exp|1,sign|exp|1,exp|frac,sign|exp|frac,
          exp|(frac//2+1),sign|exp|(frac//2+1)]
    signed=[x if x<sign else x-(1<<width) for x in bits]
    return signed,[0,1]+[2]*(len(bits)-2)

def metadata(t):
    return dict(shape=list(t.shape),stride=list(t.stride()),offset=t.storage_offset(),
                dtype=str(t.dtype),device=str(t.device),storage=t.untyped_storage().data_ptr(),
                data=t.data_ptr(),bytes=t.untyped_storage().nbytes())

def profile_outer(dst,z,inner,zero,path):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                               profile_memory=True,record_shapes=True,with_stack=False) as p:
        with torch.profiler.record_function("E2_outer_only"):
            result=e.select(dst,z,inner,zero)
            torch.cuda.synchronize()
    assert result is dst
    rows=[]
    for ev in p.events():
        row=dict(name=ev.name,device=str(ev.device_type))
        for k in ("cpu_memory_usage","self_cpu_memory_usage","device_memory_usage","self_device_memory_usage","count","input_shapes"):
            v=getattr(ev,k,None)
            if isinstance(v,(int,list)): row[k]=v
        rows.append(row)
    data=json.dumps(rows,allow_nan=False,separators=(",",":"))+"\n"
    assert len(rows)<=CAP_EVENTS and len(data.encode())<=CAP_BYTES
    path.write_text(data)
    cpu=[v for v in rows if v["device"].upper().split(".")[-1]=="CPU"]
    names=[v["name"] for v in cpu]
    # One outer selection and one launch. No copy, explicit allocation or
    # positive device memory events. This is measured allocator/operator
    # evidence, not proof about registers or private driver workspace.
    assert names.count("aten::where")==1 and names.count("cudaLaunchKernel")==1
    assert any(v["device"].upper().split(".")[-1]=="CUDA" for v in rows)
    outer=next(v for v in cpu if v["name"]=="aten::where")
    assert "device_memory_usage" in outer and "self_device_memory_usage" in outer
    assert not any(n in ("aten::copy_","aten::_to_copy","aten::clone","aten::contiguous","aten::empty","aten::empty_like","aten::empty_strided","aten::resize_") or "memcpy" in n.lower() for n in names)
    assert all(v.get("device_memory_usage",0)<=0 and v.get("self_device_memory_usage",0)<=0 for v in rows)
    return dict(file=path.name,events=len(rows),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def case(key,out,index):
    device,dt,b,t,h,i=key
    dtype=next(v for v in e.DTYPES if str(v)==dt)
    bitvalues,expected_codes=patterns(dtype)
    # A deterministic cycle of all raw patterns. The wide geometry covers all;
    # small geometries vary by position and are supplemented by singleton sweep.
    n=b*h; start=i%len(bitvalues)
    values=[bitvalues[(start+j)%len(bitvalues)] for j in range(n)]
    expected=[expected_codes[(start+j)%len(bitvalues)] for j in range(n)]
    integer=torch.int32 if dtype==torch.float32 else torch.int64
    raw=torch.tensor(values,dtype=integer,device=device).reshape(b,h)
    value=raw.view(dtype)
    history=torch.full((b,t,h),255,dtype=torch.uint8,device=device)
    local=e.constants(history)
    assert all(v.shape==torch.Size([]) and v.dtype==torch.uint8 and v.device==history.device for v in local)
    assert [int(v) for v in local]==[0,1,2]
    base=metadata(history); dst=history[:,i,:]; before=metadata(dst); source=metadata(value)
    assert before["stride"]==[t*h,1] and before["offset"]==i*h
    assert len({v.untyped_storage().data_ptr() for v in (*local,raw,history)})==5
    source_version=value._version; raw_before=raw.clone()
    c_expected=e.codes(value)
    z,inner=e.masks_and_inner(value,local)
    assert z.dtype==torch.bool and inner.dtype==torch.uint8 and z.shape==inner.shape==value.shape
    assert len({v.untyped_storage().data_ptr() for v in (z,inner,raw,history,*local)})==7
    alloc=None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if device.startswith("cuda"):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            a=torch.cuda.memory_allocated()
        result=e.select(dst,z,inner,local[0])
        if device.startswith("cuda"):
            torch.cuda.synchronize()
            alloc=[a,torch.cuda.memory_allocated(),torch.cuda.max_memory_allocated()]
            assert len(set(alloc))==1,alloc
    assert not caught and result is dst
    assert metadata(history)==base and metadata(dst)==before and metadata(value)==source
    assert value._version==source_version and torch.equal(raw,raw_before)
    assert dst.reshape(-1).tolist()==expected and torch.equal(dst,c_expected)
    expected_history=torch.full_like(history,255)
    expected_history[:,i,:].copy_(torch.tensor(expected,dtype=torch.uint8,device=device).reshape(b,h))
    assert torch.equal(history,expected_history)
    profile=None
    if device.startswith("cuda") and (b,t,h) in ((1,1,1),(3,7,5),(128,3700,12)) and i==t//2:
        profile=profile_outer(dst,z,inner,local[0],out/f"outer_{index}.json")
        assert metadata(history)==base and metadata(dst)==before and torch.equal(history,expected_history)
    # Actual writer, not merely the factored outer primitive.
    history.fill_(255); e.write(history,i,value,dtype,local)
    assert torch.equal(history,expected_history) and metadata(history)==base
    assert torch.equal(raw,raw_before) and value._version==source_version
    actual=dst.reshape(-1).tolist()
    history_sha256=hashlib.sha256(history.cpu().numpy().tobytes()).hexdigest()
    singleton=[]
    # Every singleton bit pattern, including signed zero and NaN payloads.
    if (b,t,h)==(1,1,1):
        for bits,code in zip(bitvalues,expected_codes):
            v=torch.tensor([[bits]],dtype=integer,device=device).view(dtype)
            e.write(history,0,v,dtype,local)
            assert history.item()==code
            singleton.append([bits,int(history.item())])
    return dict(key=list(key),source_bits=values,expected=expected,actual=actual,
                source_immutable=True,guard_slices=True,destination_metadata=before,base_metadata=base,
                source_metadata=source,source_metadata_after=metadata(value),
                destination_metadata_after=metadata(dst),base_metadata_after=metadata(history),
                source_version=source_version,source_version_after=value._version,
                source_bits_after=raw.reshape(-1).tolist(),history_sha256=history_sha256,
                outer_return_identity=True,outer_allocation=alloc,profile=profile,
                singleton_patterns=singleton)

def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True); a=p.parse_args()
    torch.manual_seed(7654321)
    before=freeze(global_state("cuda:0"))
    with torch.no_grad(),(a.out/"primitive.jsonl").open("x") as f:
        for i,k in enumerate(keys()):
            row=case(k,a.out,i)
            f.write(json.dumps(row,allow_nan=False)+"\n"); f.flush()
    assert freeze(global_state("cuda:0"))==before
    (a.out/"primitive_rng.json").write_text(json.dumps(dict(before=before,after=freeze(global_state("cuda:0"))))+"\n")
if __name__=="__main__": main()
