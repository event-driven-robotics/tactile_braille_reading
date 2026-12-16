#!/usr/bin/env python3
"""P5.0: phase memory attribution on immutable R1; no production edits."""
import argparse
import csv
import inspect
import json
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import rsnn_p4_reference_probe as p4

P4_CHECKOUT = "aa4cbb11cb7cfc467fd8dd9bcf717bde40286c4c"
NEW_FILES = {
    "scripts/research/rsnn_p5_memory_probe.py",
    "scripts/research/run_rsnn_p5_memory_validation.sh",
}
MODES = ("bellec", "frenkel")
MIB = 2**20


def identity():
    # Keep the accepted P4 harness itself unchanged, as well as model code.
    old = set(p4.HARNESS)
    if p4.git("diff", "--name-only", P4_CHECKOUT, "HEAD", "--", *sorted(old)):
        raise RuntimeError("Accepted P4 harness differs from measured revision")
    try:
        p4.HARNESS = old | NEW_FILES
        return p4.source_identity()
    finally:
        p4.HARNESS = old


def tensor_record(t):
    if t is None:
        return None
    return dict(shape=list(t.shape), dtype=str(t.dtype), device=str(t.device),
                logical_bytes=t.numel()*t.element_size(),
                storage_bytes=t.untyped_storage().nbytes())


def tensor_inventory(tensors):
    """Report logical sizes and deduplicate aliased backing storages."""
    records, seen = {}, {}
    for name, tensor in tensors.items():
        records[name] = tensor_record(tensor)
        if tensor is not None:
            storage = tensor.untyped_storage()
            key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
            if key not in seen:
                seen[key] = storage.nbytes()
    return dict(tensors=records,
                logical_bytes=sum(r["logical_bytes"] for r in records.values() if r is not None),
                unique_storage_bytes=sum(seen.values()))


def allocator(device):
    torch = p4.torch
    return dict(allocated=torch.cuda.memory_allocated(device),
                reserved=torch.cuda.memory_reserved(device),
                peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device))


def measure_phase(name, fn, device, destination, *args, **kwargs):
    """Disjoint reset scopes. No nested reset and no snapshots inside peak."""
    torch = p4.torch
    p4.sync(device)
    torch.cuda.reset_peak_memory_stats(device)
    row = dict(entry=allocator(device), status="RUNNING")
    destination[name] = row
    try:
        result = fn(*args, **kwargs)
        p4.sync(device)
        row["exit"] = allocator(device)
        row["peak_minus_entry_allocated"] = row["exit"]["peak_allocated"]-row["entry"]["allocated"]
        row["peak_minus_entry_reserved"] = row["exit"]["peak_reserved"]-row["entry"]["reserved"]
        if min(row["peak_minus_entry_allocated"], row["peak_minus_entry_reserved"]) < 0:
            raise AssertionError("Allocator peak reset or inconsistent counter")
        row["status"] = "COMPLETE"
        return result
    except BaseException:
        row["status"] = "FAILED"
        # Preserve whatever allocator statistics remain readable on failure.
        try:
            row["failure_allocator"] = allocator(device)
        except Exception:
            pass
        raise


def trace_initialization(fn, device, destination, *args, **kwargs):
    """Observe actual new_zeros allocations in the pinned gradient function.

    Restrict observation to the exact source lines allocating eligibility
    states. Do not materialize frame locals (which could prolong tensor
    lifetimes), retain tensors, trace the timestep loop, or alter operations.
    """
    implementation=inspect.unwrap(fn)  # R1 grads_batch is @torch.no_grad().
    lines,first=inspect.getsourcelines(implementation)
    anchors={
        "pre": "pre[i] = x.new_zeros(",
        "filtered": "filtered[i] = x.new_zeros(",
        "bar_z": "bar_z = x.new_zeros(",
        "z_prev": "z_prev = x.new_zeros(",
        "psi_prev": "psi_prev = x.new_zeros(",
    }
    by_line={}
    for name,prefix in anchors.items():
        hits=[first+i for i,line in enumerate(lines) if line.strip().startswith(prefix)]
        if len(hits)!=1:
            raise RuntimeError("Pinned allocation anchor not unique: "+name)
        by_line[hits[0]]=name

    bound=inspect.signature(fn).bind(*args,**kwargs)
    bound.apply_defaults()
    b=bound.arguments
    T,B,I=b["x"].shape
    H=b["z"].shape[-1]
    params=b["params"]
    targets=b["grad_targets"] if b["grad_targets"] is not None else (b["w_in"],b["w_rec"],b["w_out"])
    active=[bool(t.requires_grad) for t in targets]
    active_hidden=[i for i in range(2) if active[i]]
    expected_calls={"pre":len(active_hidden),
                    "filtered":len(active_hidden) if params["eprop_mode"]=="bellec" else 0,
                    "bar_z":int(active[2]),"z_prev":1,
                    "psi_prev":int(params.get("allow_autapses",False) and bool(active_hidden))}
    records={f"{kind}_{i}":None for kind in ("pre","filtered") for i in range(2)}
    records.update({k:None for k in ("bar_z","z_prev","psi_prev")})
    counts=dict.fromkeys(anchors,0)
    original=p4.torch.Tensor.new_zeros

    def observe(tensor,*a,**kw):
        result=original(tensor,*a,**kw)
        caller=sys._getframe(1)
        if caller.f_code is implementation.__code__:
            name=by_line.get(caller.f_lineno)
            if name is None:
                raise AssertionError("Unexpected new_zeros in pinned grads_batch")
            if counts[name]>=expected_calls[name]:
                raise AssertionError("Unexpected repeated trace initialization: "+name)
            key=(f"{name}_{active_hidden[counts[name]]}" if name in ("pre","filtered") else name)
            records[key]=tensor_record(result)
            counts[name]+=1
            if counts==expected_calls:
                destination["allocator_after_last_observed_zero_allocation"]=allocator(device)
        return result

    with patch.object(p4.torch.Tensor,"new_zeros",observe):
        result=fn(*args,**kwargs)
    if counts!=expected_calls:
        raise AssertionError("Missing actual eligibility allocations: "+str(counts))
    destination.update(
        active=active, factorized=bool(params.get("soft_reset",False) and
                   b["clamp_gate"] is None and not params.get("allow_autapses",False)),
        mode=params["eprop_mode"],B=B,H=H,I=I,T=T, allocation_counts=counts,
        inventory=dict(tensors=records,
                       logical_bytes=sum(r["logical_bytes"] for r in records.values() if r is not None)))
    return result


def verify_trace_sizes(trace, c):
    B,H,I = trace["B"],trace["H"],trace["I"]
    if (B,H,I,trace["T"])!=(c["batch"],c["hidden"],24,c["steps"]):
        raise AssertionError("Unexpected actual eligibility dimensions")
    if trace["active"]!=c["flags"] or trace["mode"]!=c["mode"]:
        raise AssertionError("Unexpected trainability or learning mode")
    factorized=c["soft"] and c["lower"] is None and not c["autapses"]
    if trace["factorized"]!=factorized:
        raise AssertionError("Unexpected eligibility variant")
    records=trace["inventory"]["tensors"]
    for i,width in enumerate((I,H)):
        for name,shape in ((f"pre_{i}",[B,width] if factorized else [B,H,width]),
                           (f"filtered_{i}",[B,H,width] if c["mode"]=="bellec" else None)):
            r=records[name]
            if shape is None:
                if r is not None:
                    raise AssertionError("Unexpected filtered state in Frenkel")
            elif r is None or r["shape"]!=shape or r["dtype"]!="torch.float32" or r["logical_bytes"]!=4*p4.math.prod(shape):
                raise AssertionError("Unexpected actual trace allocation: "+name)
    trace["presynaptic_bytes"]=sum(records[f"pre_{i}"]["logical_bytes"] for i in range(2))
    trace["filtered_bytes"]=sum(records[f"filtered_{i}"]["logical_bytes"]
                                for i in range(2) if records[f"filtered_{i}"] is not None)
    trace["hidden_eligibility_bytes"]=trace["presynaptic_bytes"]+trace["filtered_bytes"]


def diagnostic(c, device, data, row):
    """Actual native train(), with only disjoint phase peak instrumentation."""
    training=p4.training
    forward_original=training.run_snn
    manual_original=training.grads_batch
    forward_signature=inspect.signature(forward_original)
    manual_signature=inspect.signature(manual_original)
    phases, trace = {}, {}
    row.update(phases=phases, actual_eligibility=trace)

    def forward(*args, **kwargs):
        if "forward" in phases:
            raise AssertionError("Expected one native forward per batch")
        bound=forward_signature.bind(*args,**kwargs)
        bound.apply_defaults()
        inputs,layers=bound.arguments["inputs"],bound.arguments["layers"]
        out,recs=measure_phase("forward",forward_original,device,phases,*args,**kwargs)
        tensors={"input":inputs,"readout_activity":out}
        tensors.update(dict(zip(("hidden_membrane","hidden_spikes","readout_membrane",
                                 "hidden_synapse","readout_synapse"),recs)))
        for name,layer in zip(("hidden","readout"),layers):
            for attr in ("threshold_rec","refractory_rec","clamp_rec"):
                tensors[name+"_"+attr]=getattr(layer,attr,None)
        row["forward_inventory"]=tensor_inventory(tensors)
        # Snapshot hashes only after recording the phase peak.
        row["forward_hashes"]={k:p4.snap(t) for k,t in tensors.items()}
        return out,recs

    def manual(*args, **kwargs):
        if "manual_gradient" in phases:
            raise AssertionError("Expected one manual gradient per batch")
        bound=manual_signature.bind(*args,**kwargs)
        bound.apply_defaults()
        b=bound.arguments
        names=("x","yo","yt","v","z","w_in","w_rec","w_out",
               "refractory_mask","clamp_gate","realized_threshold")
        row["manual_entry_inventory"]=tensor_inventory({k:b[k] for k in names})
        result=measure_phase("manual_gradient",trace_initialization,device,phases,
                             manual_original,device,trace,*args,**kwargs)
        verify_trace_sizes(trace,c)
        targets=b["grad_targets"] if b["grad_targets"] is not None else (b["w_in"],b["w_rec"],b["w_out"])
        row["gradient_hashes"]=[p4.snap(t.grad) for t in targets]
        return result

    # capture=False avoids P4's overlapping diagnostic hooks and large value
    # snapshots. The production paths and all integrity checks are untouched.
    with patch.object(training,"run_snn",forward), patch.object(training,"grads_batch",manual):
        result=p4.train_arm(c,device,data,capture=False)
    if set(phases)!={"forward","manual_gradient"}:
        raise AssertionError("Incomplete disjoint phase measurement")
    # The last reset invalidates a diagnostic full-run peak. Keep it explicitly
    # labeled; use ONLY the separate clean control for a whole-run peak.
    result["post_last_reset_memory"]=result.pop("memory_after")
    return result


def case_rows():
    real=p4.cases_w2()
    return {f"w2_h12_{m}":real[m] for m in MODES} | {
        f"synthetic_h50_{m}":p4.case(m,batch=128,samples=128,steps=64,hidden=50,
                                  epochs=1,workers=0,extended=False) for m in MODES}


def compare_cases(report):
    comparisons={}
    for prefix in ("w2_h12","synthetic_h50"):
        b=report["cases"][prefix+"_bellec"]
        f=report["cases"][prefix+"_frenkel"]
        p4.require_exact(b["input_sha256"],f["input_sha256"])
        p4.require_exact(b["labels_sha256"],f["labels_sha256"])
        p4.require_exact(b["clean"]["scientific"]["initial"],f["clean"]["scientific"]["initial"])
        # Both algorithms share forward equations before the single update.
        p4.require_exact(b["forward_hashes"],f["forward_hashes"])
        expected=4*b["config"]["batch"]*b["config"]["hidden"]*(24+b["config"]["hidden"])
        actual=b["actual_eligibility"]["hidden_eligibility_bytes"]-f["actual_eligibility"]["hidden_eligibility_bytes"]
        if actual!=expected:
            raise AssertionError("Observed persistent-state difference contradicts formula")
        comparisons[prefix]=dict(
            expected_extra_bellec_bytes=expected, observed_extra_bellec_bytes=actual,
            shared_initial_forward_exact=True,
            bellec_minus_frenkel_whole_peak_bytes=b["clean"]["memory_after"]["peak_allocated"]-f["clean"]["memory_after"]["peak_allocated"],
            bellec_minus_frenkel_forward_peak_bytes=b["phases"]["forward"]["exit"]["peak_allocated"]-f["phases"]["forward"]["exit"]["peak_allocated"],
            bellec_minus_frenkel_gradient_peak_bytes=b["phases"]["manual_gradient"]["exit"]["peak_allocated"]-f["phases"]["manual_gradient"]["exit"]["peak_allocated"],
            bellec_minus_frenkel_gradient_increment_bytes=b["phases"]["manual_gradient"]["peak_minus_entry_allocated"]-f["phases"]["manual_gradient"]["peak_minus_entry_allocated"])
    return comparisons


def run(args):
    source=identity()
    p4.load_modules()
    p4.configure()
    torch=p4.torch
    if not torch.cuda.is_available():
        raise RuntimeError("P5.0 requires CUDA; no automatic CPU fallback")
    device=torch.device("cuda:0")
    torch.cuda.set_device(device)
    report=dict(status="RUNNING",reference=source,environment=p4.environment(),
                device=str(device),cases={},workload_manifest=case_rows())
    p4.save(args.output,report)
    try:
        real,report["data"]=p4.real_batch(args.trusted_encoded)
        synthetic=p4.synthetic(report["workload_manifest"]["synthetic_h50_bellec"])
        p4.save(args.output,report)
        for key,c in report["workload_manifest"].items():
            print(key,flush=True)
            data=real if key.startswith("w2_") else synthetic
            row=dict(status="RUNNING",config=c,input_sha256=p4.sha(data[0]),labels_sha256=p4.sha(data[1]))
            report["cases"][key]=row
            p4.save(args.output,report)
            print("  clean whole-run control",flush=True)
            row["clean"]=p4.train_arm(c,device,data,capture=False)
            p4.save(args.output,report)
            print("  disjoint phase diagnostic",flush=True)
            try:
                row["diagnostic"]=diagnostic(c,device,data,row)
                p4.require_exact(row["clean"]["scientific"],row["diagnostic"]["scientific"])
                row["exact_final_replay"]=True
                row["status"]="COMPLETE"
            finally:
                p4.save(args.output,report)
        report["comparisons"]=compare_cases(report)
        report["reference_end"]=identity()
        report["environment_end"]=p4.environment()
        p4.require_exact(source,report["reference_end"])
        p4.require_exact({k:v for k,v in report["environment"].items() if k!="gpu_status"},
                         {k:v for k,v in report["environment_end"].items() if k!="gpu_status"})
        report["status"]="COMPLETE"
    except BaseException:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output,report)


def generate_report(folder):
    folder=Path(folder)
    path=folder/"memory.json"
    lines=["# P5.0 — R1 phase memory attribution","",
           "Frozen R1: "+p4.PIN,
           "No optimization, no R1 change, no speedup claim.",""]
    if not path.exists():
        lines.append("No measurement JSON produced. Consult console/preflight logs.")
    else:
        d=json.loads(path.read_text())
        lines += ["Status: "+d["status"],"",
                  "| Case | Whole peak allocated MiB | Forward peak MiB | Gradient entry MiB | Gradient peak MiB | Gradient peak − entry MiB | Hidden eligibility MiB | Exact final replay |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        rows=[]
        for key,r in d["cases"].items():
            if r["status"]!="COMPLETE":
                lines.append(f"| {key} | — | — | — | — | — | — | incomplete |")
                continue
            fw,gr=r["phases"]["forward"],r["phases"]["manual_gradient"]
            tr=r["actual_eligibility"]
            row=dict(case=key,whole_peak_allocated=r["clean"]["memory_after"]["peak_allocated"],
                     whole_peak_reserved=r["clean"]["memory_after"]["peak_reserved"],
                     forward_entry=fw["entry"]["allocated"],forward_exit=fw["exit"]["allocated"],
                     forward_peak=fw["exit"]["peak_allocated"],forward_peak_reserved=fw["exit"]["peak_reserved"],
                     gradient_entry=gr["entry"]["allocated"],gradient_exit=gr["exit"]["allocated"],
                     gradient_peak=gr["exit"]["peak_allocated"],gradient_peak_reserved=gr["exit"]["peak_reserved"],
                     gradient_peak_minus_entry=gr["peak_minus_entry_allocated"],
                     presynaptic_bytes=tr["presynaptic_bytes"],filtered_bytes=tr["filtered_bytes"],
                     hidden_eligibility_bytes=tr["hidden_eligibility_bytes"],exact_final_replay=r["exact_final_replay"])
            rows.append(row)
            columns=("whole_peak_allocated","forward_peak","gradient_entry","gradient_peak",
                     "gradient_peak_minus_entry","hidden_eligibility_bytes")
            lines.append("| "+key+" | "+" | ".join(f"{row[k]/MIB:.3f}" for k in columns)+" | yes |")
        if rows:
            with (folder/"summary.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        lines += ["","## Paired memory differences (Bellec minus Frenkel)",""]
        for key,r in d.get("comparisons",{}).items():
            lines.append("### "+key)
            for name,value in r.items():
                lines.append(f"- {name}: {value}"+(f" ({value/MIB:.3f} MiB)" if name.endswith("_bytes") else ""))
        if "error" in d:
            lines += ["","## Failure","","    "+d["error"].replace("\n","\n    ")]
    lines += ["","## Interpretation limits","",
              "One clean control and one instrumented diagnostic per case; not repeated timing or a speed comparison.",
              "The clean arm alone supplies whole-training peaks; diagnostic phase resets are disjoint.",
              "Phase peak minus entry is additional peak live allocation, not cumulative allocation traffic.",
              "Reserved bytes reflect allocator caching; tensor inventories are not additive peak decompositions.",
              "Actual eligibility zero allocations are observed at their pinned initialization lines; no per-step profiling.",
              "Exact final scientific replay checks instrumentation against clean R1; intermediate hashes are recorded only in the diagnostic.",
              "H50/T64 synthetic contrast isolates trace scaling, not realistic throughput or H450 memory.",
              "No held-out evaluation, P5a implementation, or expansion without review."]
    (folder/"report.md").write_text("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-encoded",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    if args.report is not None:
        generate_report(args.report)
        return
    if args.output is None or args.trusted_encoded is None:
        parser.error("--output and --trusted-encoded required")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    run(args)


if __name__=="__main__":
    main()
