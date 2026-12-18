"""S3a.2: bounded chunked readout projection feasibility, no training.

Reuse the immutable S3ab fixture and exact comparison helpers. Never modify
production execution. Full-sequence controls are not evidence of chunking.
"""
import argparse
import json
from pathlib import Path
import sys

import torch

from scripts.research import rsnn_streaming_s3ab_probe as prior
from utils import snn
from utils.rsnn_integrity import probability_softmax

CHUNKS = (8, 32, 64)
LAYOUTS = ("emitted_stack", "history_slice")
# Prior first divergent index, reference bits, candidate bits, differing count.
FAILED = {
    ("cpu", torch.float64, "full_float"): ((47,63,5),"c0038a85ae19bf46","c0038a85ae19bf45",1),
    ("cpu", torch.float64, "full_q8"): ((30,46,0),"bfb0204081020410","bfb0204081020408",31),
    ("cpu", torch.float64, "wide_float"): ((0,0,1),"c0004d17c40fdfc8","c0004d17c40fdfc9",5027),
    ("cpu", torch.float64, "long_q8"): ((47,3618,1),"3fe56ad5ab56ad5a","3fe56ad5ab56ad5b",2004),
    ("cpu", torch.float64, "synthetic_cancellation"): ((3,6,1),"3ff0000000000000","3fefffffffffffff",4),
    ("cuda:0", torch.float32, "wide_float"): ((0,0,1),"c02b1374","c02b1373",8704),
    ("cuda:0", torch.float32, "synthetic_cancellation"): ((0,0,3),"3f7fffff","3f800000",52),
}
DEVICES = ("cpu", "cuda:0")
DTYPES = (torch.float32, torch.float64)


def case_id(key):
    device,dtype,name = key
    return f"{device}/{dtype}/{name}"


def fixture(key, extended_length=None):
    device,dtype,name = key
    if name == "synthetic_cancellation":
        z,steps,w,d,m,states,p = prior.cancellation_fixture(device,dtype)
        if extended_length is not None:
            # Cycle the same eight prescribed binary patterns. This is a new
            # explicit stress case, not a reproduction of the original T=8.
            z = torch.stack([z[:,t%8,:] for t in range(extended_length)],dim=1)
            steps = [z[:,t,:].contiguous() for t in range(extended_length)]
            d = prior.readout_reference(z,w)
            m,states = prior.accepted_membrane(d)
            p = probability_softmax(m)
        info = dict(source="synthetic cancellation (contiguous analogue, not emitted neurons)",
                    extended_length=extended_length,spike_history=prior.meta(z),weights=prior.meta(w))
    else:
        config = next(c for c in prior.CASES if c[0]==name)
        info,z,steps,w,d,m,states,p = prior.actual_forward(config,device,dtype)
    return info,z,steps,w,d,m,p


def reproduce_failure(key,z,steps,w,d):
    # Reuse the actual rejected P1 step implementation. One arm is sufficient
    # to establish reproduction of the known failure signature.
    projected = torch.stack([prior.project_step(s,w,"P1_2d") for s in steps],dim=1)
    result = prior.compare(d,projected)
    index,ref_bits,candidate_bits,count = FAILED[key]
    first = result["first"]
    expected = dict(index=list(index),reference_bits=ref_bits,candidate_bits=candidate_bits,
                    bit_differences=count)
    matched = (first is not None and
               first["index"]==expected["index"] and
               first["reference_bits"]==ref_bits and
               first["candidate_bits"]==candidate_bits and
               result["bit_differences"]==count)
    return dict(case=case_id(key),arm="P1_2d",layout="emitted",
                expected=expected,observed=result,reproduced=matched)


def project_chunked(z,steps,w,K,layout):
    B,T,H = z.shape
    state = torch.zeros((B,w.shape[0]),dtype=w.dtype,device=w.device)
    projections,membranes,chunk_inputs,chunk_outputs = [],[],[],[]
    bounds = []
    for start in range(0,T,K):
        end = min(start+K,T)
        if layout == "emitted_stack":
            chunk = torch.stack(steps[start:end],dim=1)
        elif layout == "history_slice":
            chunk = z[:,start:end,:]
        else:
            raise ValueError(layout)
        # Exact accepted einsum expression; only the time extent changes.
        d = prior.readout_reference(chunk,w)
        chunk_inputs.append(chunk)
        chunk_outputs.append(d)
        projections.append(d)
        bounds.append((start,end))
        # Advance through actual chunk output slices, before concatenation.
        # Preserve state across chunk boundaries, no altered operation order.
        for t in range(end-start):
            state = snn._step_eprop_readout(state,d[:,t,:],prior.BETA_OUT,prior.BIAS)
            membranes.append(state)
    return (torch.cat(projections,dim=1),torch.stack(membranes,dim=1),
            bounds,prior.layout_inventory(chunk_inputs),prior.layout_inventory(chunk_outputs))


def evaluate(cid,z,steps,w,d,m,p,K,layout,phase):
    got,mem,bounds,inputs,outputs = project_chunked(z,steps,w,K,layout)
    T = z.shape[1]
    result = prior.compare(d,got)
    membrane = prior.compare(m,mem)
    probability = probability_softmax(mem)  # S3b remains isolated.
    probs = prior.compare(p,probability)
    start,end = bounds[-1]
    tail = prior.compare(d[:,start:end,:],got[:,start:end,:])
    # Locate divergent chunks via a single host conversion, not per-chunk sync.
    a,b = prior.npval(d),prior.npval(got)
    ai,bi = a.view("u"+str(a.itemsize)),b.view("u"+str(b.itemsize))
    by_time = (ai!=bi).sum(axis=(0,2))
    bad_chunks = [dict(start=s,end=e,bit_differences=int(by_time[s:e].sum()))
                  for s,e in bounds if by_time[s:e].any()]
    del a,b,ai,bi,by_time
    effects = prior.downstream(p,probability,z,w)
    row = dict(case=cid,phase=phase,K=K,layout=layout,T=T,
               chunks=len(bounds),genuine_chunking=len(bounds)>1,
               final_chunk_length=end-start,final_partial=(end-start<K and len(bounds)>1),
               projection=result,readout_membrane=membrane,full_softmax=probs,
               final_chunk_projection=tail,divergent_chunks=bad_chunks,
               input_chunk_layouts=inputs,projection_chunk_layouts=outputs,
               weight_layout=prior.meta(w),downstream=effects)
    if result["first"]:
        batch,t,c = result["first"]["index"]
        row["first_projection_operands"] = dict(spikes=prior.npval(z[batch,t]).tolist(),
                                                 weights=prior.npval(w[c]).tolist())
    row["exact"] = (result["exact"] and membrane["exact"] and probs["exact"] and
                    tail["exact"] and all(v["exact"] for v in effects.values()))
    return row


def compact(row):
    return {k:row[k] for k in ("case","phase","K","layout","T","chunks",
                             "genuine_chunking","final_chunk_length","final_partial","exact")}


def summarize(rows):
    result = {}
    for K in sorted({r["K"] for r in rows}):
        rr = [r for r in rows if r["K"]==K]
        genuine = [r for r in rr if r["genuine_chunking"]]
        controls = [r for r in rr if not r["genuine_chunking"]]
        partial = [r for r in genuine if r["final_partial"]]
        result[str(K)] = dict(comparisons=len(rr),exact=sum(r["exact"] for r in rr),
                              genuine=len(genuine),genuine_exact=sum(r["exact"] for r in genuine),
                              controls=len(controls),controls_exact=sum(r["exact"] for r in controls),
                              final_partial=len(partial),final_partial_exact=sum(r["exact"] for r in partial),
                              divergent=[{k:r[k] for k in ("case","layout","genuine_chunking")}
                                         for r in rr if not r["exact"]])
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    prior.require(torch.cuda.is_available(),"qualified CPU/CUDA comparison required")
    environment = dict(torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),matmul_precision=torch.get_float32_matmul_precision(),
        allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        default_dtype=str(torch.get_default_dtype()),threads=torch.get_num_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled())
    (args.out/"kernel_environment.json").write_text(json.dumps(environment,indent=2)+"\n")
    # Match the previous evidence, rather than silently changing kernel policy.
    prior.require(environment == dict(torch="2.13.0+cu130",cuda="13.0",
        gpu="NVIDIA GeForce RTX 3070",matmul_precision="highest",allow_tf32=False,
        default_dtype="torch.float32",threads=8,deterministic=False),
        f"kernel environment differs from S3ab evidence: {environment}")
    initial,expanded,reproductions = [],[],[]
    with (args.out/"cases.jsonl").open("x") as cf, \
         (args.out/"reproduction.jsonl").open("x") as rf, \
         (args.out/"chunked.jsonl").open("x") as pf:
        def run_case(key,Ks,phase,extended_length=None):
            cid = case_id(key)
            if extended_length is not None:
                cid += f"_T{extended_length}"
            print("CASE",phase,cid,flush=True)
            info,z,steps,w,d,m,p = fixture(key,extended_length)
            prior.emit(cf,dict(case=cid,phase=phase,**info))
            if phase=="initial":
                reproduction = reproduce_failure(key,z,steps,w,d)
                prior.emit(rf,reproduction)
                reproductions.append(reproduction["reproduced"])
            rows = initial if phase=="initial" else expanded
            for K in Ks:
                for layout in LAYOUTS:
                    row = evaluate(cid,z,steps,w,d,m,p,K,layout,phase)
                    prior.emit(pf,row)
                    rows.append(compact(row))

        # Fixed first phase: seven known failures, three K, two layouts.
        for key in FAILED:
            run_case(key,CHUNKS,"initial")
        prior.require(len(initial)==42 and len(reproductions)==7,"incomplete initial matrix")
        stats = summarize(initial)
        # Five actual previously divergent cases must genuinely chunk on
        # both layouts. K=64 only splits the long sequence: not sufficient.
        promising = [K for K in (8,32) if all(reproductions)
                     and stats[str(K)]["genuine"]==10
                     and stats[str(K)]["exact"]==14
                     and stats[str(K)]["final_partial"]==2
                     and stats[str(K)]["final_partial_exact"]==2]
        selected = min(promising) if promising else None
        if selected is not None:
            print("CONDITIONAL EXPANSION",selected,flush=True)
            # At most one size: smallest qualifying K for boundedness.
            # Remaining 25 previously exact projection cases, plus four
            # extended cancellation stress cases with a genuine one-step tail.
            for device in DEVICES:
                for dtype in DTYPES:
                    for name in [c[0] for c in prior.CASES]+["synthetic_cancellation"]:
                        key=(device,dtype,name)
                        if key not in FAILED:
                            run_case(key,(selected,),"expansion")
                    run_case((device,dtype,"synthetic_cancellation"),(selected,),
                             "expansion",extended_length=2*selected+1)
            prior.require(len(expanded)==58,"incomplete conditional expansion")
        else:
            print("STOP: no sufficiently supported exact chunk size",flush=True)
    prior.require(len({(r["case"],r["K"],r["layout"]) for r in initial+expanded})
                  ==len(initial)+len(expanded),"duplicate comparison")
    eligible = selected is not None and all(r["exact"] for r in expanded)
    summary = dict(initial_comparisons=len(initial),reproductions=sum(reproductions),
                   initial=stats,promising_sizes=promising,selected_for_expansion=selected,
                   expanded_comparisons=len(expanded),expanded=summarize(expanded),
                   exact_candidate_for_review=eligible,
                   disposition="review required; no production adoption or numerical tolerance")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
    # 2 = complete but no exact candidate; 3 = previous failure signatures
    # changed (comparison provenance requires review), not a new acceptance.
    return 3 if not all(reproductions) else (0 if eligible else 2)


if __name__=="__main__":
    sys.exit(main())
