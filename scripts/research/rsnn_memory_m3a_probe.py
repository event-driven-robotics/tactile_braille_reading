"""M3a research-only exactness and isolated allocation probe. No training."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

BASE_BLOB = "113c2b1566501abab919f841c3e8a606e26c3ba6"
SIZES = (262144, 1048576)
ORIGINAL = "torch.isfinite(t).all()"
REPLACEMENT = "_bounded_flag(t)"
STAGE = "network activity"


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def emit(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")


def eligible(t, k):
    return (type(t) is torch.Tensor and t.device.type in ("cpu", "cuda")
            and t.layout == torch.strided and t.dtype in (torch.float32, torch.float64)
            and t.numel() > k and t.is_contiguous()
            and not t.is_conj() and not t.is_neg())


def bounded_flag(t, k, events):
    # The outer pinned function already detaches and disables autograd.
    assert not torch.is_grad_enabled()
    event = dict(device=str(t.device), dtype=str(t.dtype), shape=list(t.shape),
                 elements=t.numel(), route="whole", regions=[])
    events.append(event)
    if not eligible(t, k):
        event["regions"].append([0, t.numel()])
        return torch.isfinite(t).all()
    event["route"] = "bounded"
    flat = t.view(-1)
    assert flat.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
    assert flat.storage_offset() == t.storage_offset()
    flag = torch.ones((), dtype=torch.bool, device=t.device)
    for start in range(0, flat.numel(), k):
        chunk = flat[start:start+k]
        event["regions"].append([chunk.storage_offset()-t.storage_offset(), chunk.numel()])
        current = torch.isfinite(chunk).all()
        flag.logical_and_(current)
    return flag


def functions(path, k, events):
    data = path.read_bytes()
    assert git_blob(data) == BASE_BLOB, "wrong immutable reference"
    source = data.decode("utf-8")
    assert source.count(ORIGINAL) == 1
    modified = source.replace(ORIGINAL, REPLACEMENT, 1)
    assert modified.count(REPLACEMENT) == 1
    assert modified.replace(REPLACEMENT, ORIGINAL, 1) == source
    a = {"__name__": "_m3a_reference"}
    b = {"__name__": "_m3a_candidate",
         "_bounded_flag": lambda t: bounded_flag(t, k, events)}
    exec(compile(source, str(path), "exec"), a)
    exec(compile(modified, str(path), "exec"), b)
    return a["finite_tensors"], b["finite_tensors"]


def outcome(fn, named):
    try:
        fn(named, STAGE)
        return dict(type="accepted", message="")
    except Exception as e:
        return dict(type=type(e).__name__, message=str(e))


def failure(*names):
    return dict(type="FloatingPointError", message=STAGE+": non-finite "+", ".join(names))


def check_regions(event, k):
    n = event["elements"]
    if event["route"] == "whole":
        assert event["regions"] == [[0, n]]
    else:
        expected = [[i, min(k,n-i)] for i in range(0,n,k)]
        assert event["regions"] == expected
        assert sum(size for _,size in expected) == n
        assert all(0 < size <= k for _,size in expected)


def meta(t):
    if not isinstance(t, torch.Tensor):
        return None
    return (str(t.dtype),str(t.device),tuple(t.shape),str(t.layout),t._version,
            t.requires_grad)


def run_case(out, key, k, reference, candidate, events, named, expected,
             routes, visited=None, allowed_reference_types=None):
    before = [meta(t) for _,t in named]
    events.clear()
    a = outcome(reference, named)
    b = outcome(candidate, named)
    assert [meta(t) for _,t in named] == before, "source changed"
    row = dict(case=key, chunk_elements=k, reference=a, candidate=b,
               expected=expected, events=list(events))
    try:
        assert a == b, "exception/result differs"
        if expected is not None:
            assert a == expected, "independent expected result differs"
        else:
            assert allowed_reference_types is not None and a["type"] in allowed_reference_types
        assert [e["route"] for e in events] == routes, "dispatch or group coverage differs"
        if visited is not None:
            assert [(e["device"],e["elements"]) for e in events] == visited
        for e in events:
            check_regions(e,k)
    except AssertionError:
        emit(out,dict(row,exact=False))
        raise
    emit(out,dict(row,exact=True))


def exactness(args):
    out=args.out/"exactness.jsonl"
    assert not out.exists()
    ok=dict(type="accepted",message="")
    totals={}
    for k in SIZES:
        events=[]
        reference,candidate=functions(args.reference,k,events)
        count=0
        def case(key,named,expected,routes,visited=None,allowed=None):
            nonlocal count
            run_case(out,key,k,reference,candidate,events,named,expected,routes,visited,allowed)
            count+=1
        for device in ("cpu","cuda:0"):
            for dtype in (torch.float32,torch.float64):
                prefix=f"{device}/{dtype}"
                for n in (0,1,k-1,k,k+1,2*k+17):
                    x=torch.ones(n,device=device,dtype=dtype)
                    case(f"{prefix}/clean/{n}",[("x",x)],ok,
                         ["bounded" if n>k else "whole"])
                    del x
                # Independent expected outcomes: first, both sides of a
                # boundary, first tail element, final element. All 3 specials.
                n=2*k+17
                for pos in (0,k-1,k,2*k,n-1):
                    for label,value in (("nan",float("nan")),("posinf",float("inf")),
                                        ("neginf",-float("inf"))):
                        x=torch.ones(n,device=device,dtype=dtype)
                        x[pos]=value
                        case(f"{prefix}/{label}/{pos}",[("x",x)],failure("x"),["bounded"])
                        del x
                x=torch.ones(k+1,device=device,dtype=dtype)
                y=torch.ones(k+3,device=device,dtype=dtype)
                x[0]=float("nan"); x[-1]=-float("inf"); y[k]=float("inf")
                case(f"{prefix}/all_failing_names",[("first",x),("ok",y.new_zeros(1)),
                     ("second",y),("first",x)],failure("first","second","first"),
                     ["bounded","whole","bounded","bounded"])
                del x,y
                # Storage-offset view; surrounding bad values must not be scanned.
                backing=torch.ones(k+5,device=device,dtype=dtype)
                backing[0]=float("nan"); backing[-1]=float("inf")
                x=backing[2:-2].requires_grad_()
                assert x.numel()==k+1 and x.storage_offset()==2
                with torch.enable_grad():
                    case(f"{prefix}/offset_grad",[("x",x)],ok,["bounded"])
                    assert torch.is_grad_enabled()
                del x,backing
                x=torch.ones((2,k//2+2),device=device,dtype=dtype)
                x[1,-1]=-float("inf")
                case(f"{prefix}/rank2_tail",[("x",x)],failure("x"),["bounded"])
                del x
            # Deliberately unsupported layouts/dtypes, with independent
            # outcomes where the existing predicate is defined.
            x=torch.ones((k//2+2,2),device=device).t()
            x[0,0]=float("nan")
            case(f"{device}/transpose",[("x",x)],failure("x"),["whole"])
            del x
            x=torch.ones(2*k+4,device=device)[::2]
            x[-1]=float("inf")
            case(f"{device}/stride2",[("x",x)],failure("x"),["whole"])
            del x
            x=torch.tensor(-float("inf"),device=device).expand(k+1)
            case(f"{device}/expanded",[("x",x)],failure("x"),["whole"])
            del x
            x=torch.ones((2,3,2,k//12+1),device=device).contiguous(memory_format=torch.channels_last)
            x[0,0,0,0]=float("nan")
            assert not x.is_contiguous()
            case(f"{device}/channels_last",[("x",x)],failure("x"),["whole"])
            del x
            for dtype in (torch.float16,torch.bfloat16,torch.complex64):
                x=torch.ones(k+1,device=device,dtype=dtype)
                x[-1]=complex(1,float("nan")) if dtype==torch.complex64 else float("inf")
                case(f"{device}/{dtype}/fallback",[("x",x)],failure("x"),["whole"])
                del x
            for dtype in (torch.bool,torch.int64):
                x=torch.ones(k+1,device=device,dtype=dtype)
                case(f"{device}/{dtype}/fallback",[("x",x)],ok,["whole"])
                del x
            x=torch.tensor(float("nan"),device=device)
            case(f"{device}/scalar",[("x",x)],failure("x"),["whole"])
            del x
            class PlainSubclass(torch.Tensor):
                pass
            x=torch.ones(k+1,device=device).as_subclass(PlainSubclass)
            assert type(x.detach()) is PlainSubclass
            case(f"{device}/subclass",[("x",x)],ok,["whole"])
            del x
        # Sparse support is intentionally not expanded; preserve whatever
        # supported behavior the original predicate has on this environment.
        sparse=torch.sparse_coo_tensor([[0]],[1.],(k+1,))
        case("cpu/sparse", [("x",sparse)],None,["whole"],
             None,["accepted","NotImplementedError","RuntimeError"])
        del sparse
        # Mixed groups: group order is first device occurrence, tensor name
        # order is original insertion within the group. No early per-chunk exit.
        c=torch.ones(k+1,device="cpu")
        g=torch.ones(k+2,device="cuda:0")
        c_bad=c.clone(); c_bad[0]=float("nan")
        g_bad=g.clone(); g_bad[-1]=float("inf")
        case("mixed/clean",[("c",c),("g",g),("c2",c)],ok,["bounded"]*3,
             [("cpu",k+1),("cpu",k+1),("cuda:0",k+2)])
        case("mixed/cpu_first",[("c",c_bad),("g",g_bad),("c2",c_bad)],
             failure("c","c2"),["bounded"]*2,[("cpu",k+1)]*2)
        case("mixed/cuda_first",[("g",g_bad),("c",c_bad),("g2",g_bad)],
             failure("g","g2"),["bounded"]*2,[("cuda:0",k+2)]*2)
        case("mixed/second_group_fails",[("g",g),("c",c_bad),("g2",g)],
             failure("c"),["bounded"]*3,[("cuda:0",k+2),("cuda:0",k+2),("cpu",k+1)])
        case("mixed/missing_precedence",[("g",g_bad),("c",c_bad),("missing",None)],
             dict(type="TypeError",message=STAGE+": missing tensor missing"),[])
        case("empty_collection",[],ok,[])
        del c,g,c_bad,g_bad
        # 24 per device/dtype + 11 excluded per device + sparse + mixed/empty.
        assert count==125, count
        totals[str(k)]=count
    result=dict(exact=True,counts=totals,total=sum(totals.values()),
                reference_blob=BASE_BLOB,production_changes=False)
    (args.out/"exactness_summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


def memory(args):
    """One clean synthetic group, no model, RNG, training or optimizer."""
    dtype=getattr(torch,args.dtype)
    device="cuda:0"
    B,T,H,C=128,3700,12,6
    named=[("readout",torch.zeros((B,T,C),device=device,dtype=dtype)),
           ("history 0",torch.zeros((B,T,H),device=device,dtype=dtype)),
           ("history 1",torch.zeros((B,T,H),device=device,dtype=dtype)),
           ("history 2",torch.zeros((B,T,C),device=device,dtype=dtype)),
           ("layer 0 threshold_rec",torch.ones(T,device=device,dtype=dtype)),
           ("layer 0 ref_per_tensor",torch.zeros((B,H),device=device,dtype=torch.int32))]
    events=[]
    k=int(args.arm) if args.arm!="whole" else SIZES[0]
    reference,candidate=functions(args.reference,k,events)
    fn=reference if args.arm=="whole" else candidate
    def snapshot():
        torch.cuda.synchronize(device)
        return dict(allocated=torch.cuda.memory_allocated(device),
                    reserved=torch.cuda.memory_reserved(device),
                    peak_allocated=torch.cuda.max_memory_allocated(device),
                    peak_reserved=torch.cuda.max_memory_reserved(device))
    before=[meta(v) for _,v in named]
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    entry=snapshot()
    result=outcome(fn,named)
    after=snapshot()
    assert result==dict(type="accepted",message="")
    assert before==[meta(v) for _,v in named]
    expected_regions=[]
    for _,v in named:
        n=v.numel()
        bounded=args.arm!="whole" and v.dtype in (torch.float32,torch.float64) and n>k
        expected_regions.append([[i,min(k,n-i)] for i in range(0,n,k)] if bounded else [[0,n]])
    if args.arm!="whole":
        assert len(events)==len(named)
        for e,regions in zip(events,expected_regions):
            check_regions(e,k)
            assert e["regions"]==regions
    else:
        assert not events
    row=dict(arm=args.arm,dtype=args.dtype,shape=dict(B=B,T=T,H=H,C=C),
             entry=entry,exit=after,outcome=result,reference_blob=BASE_BLOB,
             logical_input_bytes=sum(v.numel()*v.element_size() for _,v in named),
             distinct_input_storage_bytes=sum({v.untyped_storage().data_ptr():
                 v.untyped_storage().nbytes() for _,v in named}.values()),
             max_logical_boolean_bytes=max(n for regions in expected_regions for _,n in regions),
             predicate_calls=sum(map(len,expected_regions)),regions=expected_regions,
             candidate_events=events,
             extra_peak_allocated=after["peak_allocated"]-entry["allocated"],
             extra_peak_reserved=after["peak_reserved"]-entry["reserved"],
             note="fresh-process isolated check; synchronized boundaries; no timing claim")
    args.out.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in row.items() if k not in ("regions","candidate_events")},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--phase",choices=("exactness","memory"),required=True)
    p.add_argument("--dtype",choices=("float32","float64"))
    p.add_argument("--arm",choices=("whole","262144","1048576"))
    args=p.parse_args()
    assert torch.cuda.is_available()
    if args.phase=="exactness":
        exactness(args)
    else:
        assert args.dtype and args.arm
        memory(args)


if __name__=="__main__":
    main()
