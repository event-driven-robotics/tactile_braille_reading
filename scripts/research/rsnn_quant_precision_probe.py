#!/usr/bin/env python3
"""P2f.1: independent quantization, active-connectivity and precision probes."""
import argparse
import hashlib
import json
import math
import platform
import sys
import tempfile
import time
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from rsnn_noise_probe import L0, git, safe, make_layer, sync, sha
from utils.neuron_models import quantize_weight, normalize_quantization_bits
from utils.snn import run_snn, compute_winning_neuron
from utils.train_snn import save_weights
from utils.weight_telemetry import WeightTelemetry
from utils.classification_metrics import expected_correctness
from scripts.create_circuit_level_spk_file import load_selected_final_weights, write_weights_debug_table

DTYPES=(torch.float16,torch.float32,torch.float64)
BITS=(None,1,2,3,4,8,11,12,16,24,25,32,53,54,64)

def values(t):
    return t.detach().cpu().tolist()

def comparison(a,b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if a.shape!=b.shape: raise ValueError(f"{a.shape} != {b.shape}")
    finite=np.isfinite(a)&np.isfinite(b)
    return dict(exact=bool(np.array_equal(a,b)),unequal=int(np.count_nonzero(a!=b)),
                max_abs=float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else None,
                nonfinite_a=int(np.count_nonzero(~np.isfinite(a))),
                nonfinite_b=int(np.count_nonzero(~np.isfinite(b))))

def rational(w,bits):
    if bits is None: return float(w)
    if bits==1: return 1. if w>=0 else -1.
    m=(1<<(bits-1))-1
    v=Fraction.from_float(float(max(-1.,min(1.,w))))
    return float(Fraction(round(v*m),m))

def working(w,bits):
    if bits is None or bits==1: return rational(w,bits)
    m=float((1<<(bits-1))-1)
    return round(max(-1.,min(1.,float(w)))*m)/m

def quant_case(device,dtype,bits):
    boundary=torch.tensor([-2.,-1.,-.5,-0.,0.,.5,1.,2.],dtype=dtype)
    near=torch.tensor([-.5,0.,.5],dtype=dtype)
    # Construct adjacent representable values on CPU; identical inputs on devices.
    x=torch.cat((boundary,torch.nextafter(near,torch.full_like(near,-math.inf)),
                 torch.nextafter(near,torch.full_like(near,math.inf)),
                 torch.linspace(-1.,1.,8193,dtype=torch.float64).to(dtype))).to(device)
    x.requires_grad_(True)
    y=quantize_weight(x,bits)
    upstream=torch.arange(x.numel(),device=device,dtype=torch.int64).remainder(9).to(dtype)-4
    y.backward(upstream)
    stored=values(x)
    exact=torch.tensor([rational(w,bits) for w in stored],dtype=dtype)
    work=torch.tensor([working(w,bits) for w in stored],dtype=dtype)
    observed=y.detach().cpu()
    bad=torch.tensor([float("nan"),float("inf"),-float("inf")],device=device,dtype=dtype)
    nonfinite=quantize_weight(bad,bits)
    diffs=torch.nonzero(observed!=exact,as_tuple=False).flatten().tolist()
    return dict(dtype=str(dtype),bits=bits,nominal_levels=None if bits is None else 2 if bits==1 else (1<<bits)-1,
                sweep_size=8193,distinct_stored_inputs=int(torch.unique(x.detach()).numel()),
                distinct_observed_outputs=int(torch.unique(observed).numel()),
                rational_compare=comparison(values(observed),values(exact)),
                working_fp64_compare=comparison(values(observed),values(work)),
                rational_difference_examples=[dict(index=i,input=stored[i],observed=float(observed[i]),expected=float(exact[i])) for i in diffs[:16]],
                boundary_input=stored[:14],boundary_output=values(observed[:14]),
                boundary_rational=values(exact[:14]),ste_exact=torch.equal(x.grad,upstream),
                identity=y is x,finite=bool(torch.isfinite(y).all()),
                nonfinite_input_output=values(nonfinite),nonfinite_mapped_finite=torch.isfinite(nonfinite).tolist(),
                input_sha256=sha(x),output_sha256=sha(y))

def scalar_forward(x,w,bits):
    q=[np.array([[rational(v,bits) for v in row] for row in a],dtype=np.float64) for a in w]
    np.fill_diagonal(q[1],0.)
    h=np.zeros(2); z=np.zeros(2); out=np.zeros(2)
    hv=[]; hz=[]; ov=[]; oz=[]
    for xt in x[0]:
        v=.5*h+q[0]@xt+q[1]@z
        z=(v>.5).astype(float); h=v*(1-z)
        u=.5*out+q[2]@z
        s=(u>.5).astype(float); out=u*(1-s)
        hv.append(v.tolist()); hz.append(z.tolist()); ov.append(u.tolist()); oz.append(s.tolist())
    return dict(hidden_voltage=[hv],hidden_spikes=[hz],output_voltage=[ov],output_spikes=[oz],active_recurrent=q[1].tolist())

def connectivity_case(device,bits,folder):
    x=torch.tensor([[[1.,0.],[0.,0.],[0.,1.],[0.,0.]]],device=device,dtype=torch.float64)
    a=np.array([[.9,-.3],[-.2,.9]])
    r=np.array([[-.75,-.7],[.7,.75]])
    o=np.array([[.8,-.4],[-.4,.8]])
    cases=[]; monitor=None
    for change in (False,True):
        rr=r.copy()
        if change: np.fill_diagonal(rr,-np.diag(rr))
        layers=[make_layer(device,"rec",None,b=1,n=2,i=2,beta=.5,theta=.5),
                make_layer(device,"ff",None,b=1,n=2,i=2,beta=.5,theta=.5)]
        weights=[layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]
        with torch.no_grad():
            for dst,src in zip(weights,(a,rr,o)): dst.copy_(torch.tensor(src,device=device,dtype=torch.float64))
        for dst in weights: dst.requires_grad_(True)
        p=dict(nb_input_copies=1,data_steps=4,lower_bound=None,quantize_weights=bits,eprop=False)
        out,recs=run_snn(x,layers,p)
        # Fixed unequal linear coefficients exercise voltage and surrogate-spike paths.
        loss=(out*torch.arange(1,9,device=device,dtype=torch.float64).reshape(1,4,2)).sum()+.125*recs[0].sum()+.25*recs[1].sum()
        loss.backward()
        actual=dict(hidden_voltage=values(recs[0]),hidden_spikes=values(recs[1]),
                    output_voltage=values(recs[2]),output_spikes=values(out))
        ref=scalar_forward(values(x),(a,rr,o),bits)
        master=save_weights(layers)
        codebook=save_weights(layers,quantize_weights=bits)
        active=np.array(codebook["rec_rec_weights"],copy=True); np.fill_diagonal(active,0.)
        if not change: monitor=WeightTelemetry(layers,bits)
        telemetry=monitor.measure(layers)
        path=folder/"best_model_weights_synthetic.npz"
        np.savez(path,**codebook)
        loaded_path,loaded=load_selected_final_weights(folder,"synthetic")
        table=folder/"weights.txt"
        write_weights_debug_table(loaded,loaded_path,table)
        diag_rows=[s for s in table.read_text().splitlines() if s.startswith("rec_rec_weights\t0\t0\t") or s.startswith("rec_rec_weights\t1\t1\t")]
        cases.append(dict(diagonal_changed=change,observed=actual,oracle=ref,
                          oracle_comparison={k:comparison(v,ref[k]) for k,v in actual.items()},
                          gradients=[values(w.grad) for w in weights],recurrent_gradient_diagonal=values(weights[1].grad.diag()),
                          master={k:v.tolist() for k,v in master.items()},codebook={k:v.tolist() for k,v in codebook.items()},
                          active_recurrent=active.tolist(),telemetry=telemetry,
                          npz_roundtrip_exact=all(np.array_equal(loaded[k],v) for k,v in codebook.items()),
                          exporter_diagonal_rows=diag_rows))
    return dict(bits=bits,cases=cases,diagonal_only_comparison=dict(
        traces={k:comparison(cases[0]["observed"][k],cases[1]["observed"][k]) for k in cases[0]["observed"]},
        gradients=[comparison(a,b) for a,b in zip(cases[0]["gradients"],cases[1]["gradients"])],
        active_recurrent=comparison(cases[0]["active_recurrent"],cases[1]["active_recurrent"]),
        exported_recurrent=comparison(cases[0]["codebook"]["rec_rec_weights"],cases[1]["codebook"]["rec_rec_weights"])))

def reductions(device,dtype):
    counts=[(2048,2049),(2049,2050),(3699,3700),(3,4)]
    x=torch.zeros((len(counts),3700,2),device=device,dtype=dtype)
    for i,(a,b) in enumerate(counts): x[i,:a,0]=1; x[i,:b,1]=1
    summed,pred=compute_winning_neuron(x,{"random_tie_breaking":False})
    expected=expected_correctness(summed,torch.ones(len(counts),device=device,dtype=torch.long))
    wide=x.sum(1,dtype=torch.float64)
    logits=torch.tensor([[-2.,.125,1.],[5.,-4.,.25],[0.,0.,0.]],device=device,dtype=dtype)
    probs=torch.softmax(logits,dim=-1)
    ref=torch.softmax(logits.to(torch.float64),dim=-1)
    seq=probs[None,:,:].expand(3700,-1,-1)
    sums=seq.sum(0)
    return dict(dtype=str(dtype),true_counts=counts,native_counts=values(summed),wide_counts=values(wide),
                native_sum_dtype=str(summed.dtype),predictions=values(pred),expected_correctness=values(expected),
                exact_integer_counts=values(wide)==[list(v) for v in counts],
                logits=values(logits),probabilities=values(probs),reference_probabilities=values(ref),
                probability_compare=comparison(values(probs),values(ref)),
                summed_probabilities=values(sums),wide_sum_of_stored_probabilities=values(seq.sum(0,dtype=torch.float64)),
                float64_reference_sum=values(ref*3700),sum_compare=comparison(values(sums),values(ref*3700)))

def adamax_case(device,dtype):
    w=torch.tensor([.25,-.25,.25,-.25,.25,-.25],device=device,dtype=dtype,requires_grad=True)
    opt=torch.optim.Adamax([w],lr=.01,betas=(.9,.995))
    init=np.array(values(w),dtype=np.float64)
    ref=init.copy(); m=np.zeros_like(ref); u=np.zeros_like(ref)
    eps=opt.defaults["eps"]; rows=[]
    for step,gs in enumerate(([0.,1e-8,-1e-7,1e-5,-.01,1.],[0.,0.,1e-7,-1e-5,.01,-1.]),1):
        w.grad=torch.tensor(gs,device=device,dtype=dtype)
        g=np.array(values(w.grad),dtype=np.float64)
        m=.9*m+.1*g; u=np.maximum(.995*u,np.abs(g)+eps)
        ref-=.01*m/((1-.9**step)*u)
        sync(device); start=time.perf_counter(); opt.step(); sync(device)
        state=opt.state[w]
        rows.append(dict(step=step,gradient=values(w.grad),master=values(w),reference_master=ref.tolist(),
                         master_compare=comparison(values(w),ref.tolist()),exp_avg=values(state["exp_avg"]),
                         exp_inf=values(state["exp_inf"]),reference_exp_avg=m.tolist(),reference_exp_inf=u.tolist(),
                         finite=bool(torch.isfinite(w).all() and torch.isfinite(state["exp_avg"]).all() and torch.isfinite(state["exp_inf"]).all()),
                         elapsed_seconds=time.perf_counter()-start))
    return dict(dtype=str(dtype),epsilon=eps,initial=init.tolist(),rows=rows)

def normalize_cases():
    rows=[]
    for value in (None,False,True,"None","off","true","8",1,64,0,-1,65,1.5,"bad"):
        try: rows.append(dict(input=value,output=normalize_quantization_bits(value)))
        except Exception as e: rows.append(dict(input=value,error=type(e).__name__,message=str(e)))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu"); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.threads<1: p.error("positive threads required")
    if git("diff",L0,"--","utils","scripts","requirements.txt","pyproject.toml",
           *[":(exclude)scripts/research/"+s for s in ("rsnn_legacy_probe.py","rsnn_noise_probe.py",
              "rsnn_noise_replay.py","rsnn_dynamics_probe.py","rsnn_eprop_probe.py","rsnn_eprop_paper_probe.py",
              "rsnn_eprop_train_probe.py","rsnn_eprop_copy_rng_probe.py","rsnn_data_probe.py",
              "rsnn_index_probe.py","rsnn_data_impact_probe.py","rsnn_quant_precision_probe.py")]):
        p.error("Production differs from L0")
    if git("status","--porcelain"): p.error("Use a clean checkout")
    device=torch.device(a.device)
    if device.type not in ("cpu","cuda") or (device.type=="cuda" and not torch.cuda.is_available()):
        p.error("Unavailable device; no fallback")
    torch.set_num_threads(a.threads); torch.set_default_dtype(torch.float64); torch.manual_seed(42)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f: f.write('{"status":"RUNNING"}\n')
    report=dict(status="RUNNING",schema_version=1,legacy=L0,head=git("rev-parse","HEAD"),
                harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                imported_harness_sha256=hashlib.sha256((Path(__file__).parent/"rsnn_noise_probe.py").read_bytes()).hexdigest(),
                args={**vars(a),"output":str(a.output)},python=sys.version,torch=str(torch.__version__),
                numpy=np.__version__,platform=platform.platform(),cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32,cases={},errors=[])
    def save():
        tmp=a.output.with_suffix(a.output.suffix+".tmp")
        tmp.write_text(json.dumps(safe(report),allow_nan=False,indent=2)+"\n")
        tmp.replace(a.output)
    def case(name,fn):
        print(name,flush=True)
        try: report["cases"][name]=fn()
        except Exception: report["errors"].append(dict(case=name,traceback=traceback.format_exc()))
        save()
    case("normalization",normalize_cases)
    for dtype in DTYPES:
        for bits in BITS:
            case(f"quant_{dtype}_{bits}",lambda:quant_case(device,dtype,bits))
        case(f"reductions_{dtype}",lambda:reductions(device,dtype))
        case(f"adamax_{dtype}",lambda:adamax_case(device,dtype))
    with tempfile.TemporaryDirectory(prefix="rsnn_p2f_",dir=a.output.parent) as tmp:
        for bits in (None,1,3,8):
            case(f"connectivity_{bits}",lambda:connectivity_case(device,bits,Path(tmp)))
    report["status"]="ERROR" if report["errors"] else "COMPLETE"; save()
    return int(bool(report["errors"]))

if __name__=="__main__":
    raise SystemExit(main())
