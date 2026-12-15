#!/usr/bin/env python3
"""P2e: zero-based feature/projection/address roundtrip and optional trusted provenance.
No production edits. Synthetic network/export only; real-file inspection is optional
and restricted to declared train/validation records and aggregate schema/ID evidence.
"""
import argparse
import hashlib
import json
import pickle
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from rsnn_noise_probe import L0, DT, git, safe, make_layer, sha
from rsnn_data_probe import LETTERS, payload, params, candidate, write
from utils.data_loader import load_and_extract
from utils.snn import expand_input_copies, run_snn
from scripts.create_circuit_level_spk_file import neuron_id_map, write_circuit_spike_file, infer_timing_header_values

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

@torch.no_grad()
def feature_cases(folder):
    rows=[(1.,0,0),(2.,1,0),(3.,2,0),(4.,0,1),(5.,1,1),(6.,2,1)]
    results=[]
    for enc,base in (("mechanoreceptor",0),("mechanoreceptor",1),("sigma-delta",0)):
        path=folder/"mapping.pkl"; write(path,payload(enc,rows,base))
        for selection in (None,[2,0],[0],[2]):
            p=params(enc,8,1,selection)
            train,_,_,_=load_and_extract(p,str(path),LETTERS)
            x=train.tensors[0][:1]
            ref=candidate(rows,enc,8,1,selection,"floor")
            expected=torch.zeros_like(x)
            for t,j in ref["coords"]: expected[0,t,j]=1
            for copies in (1,2,3):
                actual=expand_input_copies(x,copies)
                independent=torch.cat([expected]*copies,dim=2)
                n=actual.shape[2]
                # Distinct exact positive binary-fraction weight per feature.
                weights=torch.arange(1,n+1,dtype=DT).reshape(1,n)/32.
                rec=make_layer(torch.device("cpu"),"rec",None,b=1,n=1,i=n,beta=0.,theta=100.)
                ff=make_layer(torch.device("cpu"),"ff",None,b=1,n=1,i=1,beta=0.,theta=100.)
                rec.ff_weights.copy_(weights); rec.rec_weights.zero_(); ff.ff_weights.zero_()
                _,recs=run_snn(x,[rec,ff],dict(nb_input_copies=copies,data_steps=8,
                    lower_bound=None,quantize_weights=None,eprop=False))
                observed=recs[0][0,:,0]
                expected_projection=(independent*weights).sum(dim=-1)[0]
                actual_projection=(actual*weights).sum(dim=-1)[0]
                results.append(dict(encoding=enc,source_base=base,selected=selection,copies=copies,
                    observed_coords=torch.nonzero(x[0]).tolist(),expected_coords=ref["coords"],
                    expanded_coords=torch.nonzero(actual[0]).tolist(),
                    expected_expanded_coords=torch.nonzero(independent[0]).tolist(),
                    input_mapping_exact=torch.equal(x,expected),
                    copies_preserve_actual=torch.equal(actual,torch.cat([x]*copies,dim=2)),
                    projection_matches_actual=torch.equal(observed,actual_projection),
                    projection_matches_physical_oracle=torch.equal(observed,expected_projection),
                    observed_voltage=observed.tolist(),expected_voltage=expected_projection.tolist(),
                    feature_weights=weights.tolist()))
    return results

def address_cases(folder):
    results=[]
    for sizes in ([3,2],[6,12]):
        maps=neuron_id_map(sizes)
        expected=[{j:sum(sizes[:k])+size-1-j for j in range(size)} for k,size in enumerate(sizes)]
        all_addresses=[v for m in maps for v in m.values()]
        case=dict(sizes=sizes,maps=maps,matches_explicit_reversal=maps==expected,
                  contiguous_unique=sorted(all_addresses)==list(range(sum(sizes))),
                  clock_address_overlap=7 in all_addresses,layers=[])
        for k,size in enumerate(sizes):
            z=np.eye(size,dtype=float)[None,:,:]
            timing=infer_timing_header_values({"time_step":.001},size)
            path=folder/f"layer{k}.txt"
            write_circuit_spike_file(z,maps[k],0,path,"synthetic","synthetic",timing)
            lines=path.read_text().splitlines()
            start=next(i for i,s in enumerate(lines) if s.startswith("TIME"))+1
            events=[(float(t),float(dt),int(a)) for t,dt,a in (s.split() for s in lines[start:])]
            # Writer emits clock first, then one spike for this one-hot fixture.
            clock=events[::2]; spikes=events[1::2]
            reverse={v:j for j,v in maps[k].items()}
            decoded=[reverse[a] for _,_,a in spikes]
            case["layers"].append(dict(layer=k,decoded_local_ids=decoded,
                roundtrip_exact=decoded==list(range(size)),clock_ids=[a for _,_,a in clock],
                spike_addresses=[a for _,_,a in spikes],
                spike_times_correct=all(abs(t-i*.001)<1e-12 for i,(t,_,_) in enumerate(spikes)),
                duplicate_clock_spike_rows=sum(c==s for c,s in zip(clock,spikes))))
        results.append(case)
    return results

def provenance(path,letters,seed):
    # Only explicitly trusted local files. Pickle can execute code: never use unknown uploads.
    with path.open("rb") as f: obj=pickle.load(f)
    if isinstance(obj,list): obj=pd.DataFrame(obj)
    if not isinstance(obj,(dict,pd.DataFrame)): raise ValueError("Unsupported root schema")
    keys=list(obj.keys())
    labels=list(obj["letter"])
    filtered=np.array([i for i,l in enumerate(labels) if l in letters],dtype=int)
    y=[letters.index(labels[i]) for i in filtered]
    train,rem,_,yr=train_test_split(filtered,y,test_size=.30,shuffle=True,stratify=y,random_state=seed)
    val,_,_,_=train_test_split(rem,yr,test_size=1/3,shuffle=True,stratify=yr,random_state=seed)
    # No held-out event/feature inspection and no indices or events exported.
    result=dict(file_name=path.name,file_bytes=path.stat().st_size,sha256=digest(path),
                keys=keys,letters=letters,split_seed=seed,filtered_count=len(filtered),
                train_count=len(train),validation_count=len(val),
                scope="declared 70/20/10 stratified split, inspect train and validation only; not verified historical membership",
                streams={})
    streams=next((k for k in (("fa_spikes","sa_spikes"),("ON_spikes","OFF_spikes"),("spikes",))
                  if set(k).issubset(keys)),None)
    if streams is None:
        result["schema_note"]="Nested events use implicit list positions; explicit row IDs not present or schema unknown"
        return result
    for key in ("taxel_data",*streams):
        if len(obj[key])!=len(labels): raise ValueError("Unequal per-trial lengths; split identity not reliable")
    take=lambda key,i: obj[key].iloc[i] if isinstance(obj,pd.DataFrame) else obj[key][i]
    for key in streams:
        counts={}; invalid=0; invalid0=0; invalid1=0; empty_shapes={}; widths=set(); malformed=0
        for i in np.concatenate((train,val)):
            n=np.asarray(take("taxel_data",int(i))).shape[1]; widths.add(n)
            a=np.asarray(take(key,int(i)))
            if a.size==0:
                shape=str(list(a.shape)); empty_shapes[shape]=empty_shapes.get(shape,0)+1; continue
            if a.ndim!=2 or a.shape[1]!=2: malformed+=1; continue
            for value in a[:,1]:
                v=float(value)
                if not np.isfinite(v) or v!=int(v): invalid+=1; continue
                j=int(v); counts[str(j)]=counts.get(str(j),0)+1
                invalid0+=int(not 0<=j<n); invalid1+=int(not 1<=j<=n)
        total=sum(counts.values())
        verdict=("no_integral_events" if not total else
                 "zero_based_only" if invalid0==0 and invalid1>0 else
                 "one_based_only" if invalid1==0 and invalid0>0 else
                 "ambiguous" if invalid0==invalid1==0 else "inconsistent_or_invalid")
        result["streams"][key]=dict(id_counts=counts,taxel_widths=sorted(widths),
            fractional_or_nonfinite_ids=invalid,invalid_if_zero_based=invalid0,invalid_if_one_based=invalid1,
            empty_shapes=empty_shapes,malformed_trials=malformed,base_range_evidence=verdict)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--trusted-file",type=Path,help="Explicit opt-in: only known trusted local encoded pickle")
    p.add_argument("--letters",nargs="+",default=list("GHIJKL"))
    p.add_argument("--split-seed",type=int,default=42)
    a=p.parse_args()
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           *[":(exclude)scripts/research/"+s for s in ("rsnn_legacy_probe.py","rsnn_noise_probe.py",
              "rsnn_noise_replay.py","rsnn_dynamics_probe.py","rsnn_eprop_probe.py",
              "rsnn_eprop_paper_probe.py","rsnn_eprop_train_probe.py","rsnn_eprop_copy_rng_probe.py",
              "rsnn_data_probe.py","rsnn_index_probe.py")]):
        p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    if len(set(a.letters))!=len(a.letters): p.error("Duplicate letters")
    torch.set_num_threads(2); torch.set_default_dtype(DT); torch.manual_seed(42)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
        harness_sha256=digest(Path(__file__)),python=sys.version,torch=str(torch.__version__),
        numpy=np.__version__,pandas=pd.__version__,cases={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(a.output)
    def case(name,fn):
        print(name,flush=True)
        try: report["cases"][name]=fn()
        except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
        save()
    with tempfile.TemporaryDirectory(prefix="rsnn_p2e_index_",dir=a.output.parent) as tmp:
        case("feature_projection",lambda:feature_cases(Path(tmp)))
        case("address_roundtrip",lambda:address_cases(Path(tmp)))
    if a.trusted_file:
        case("trusted_provenance",lambda:provenance(a.trusted_file,a.letters,a.split_seed))
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
