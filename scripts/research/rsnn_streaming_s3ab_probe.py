"""S3a/S3b isolated exact-first feasibility probe; no optimizer or training.

Only synthetic fixtures, actual accepted S2 forward and alternative numerical
kernel shapes. A discrepancy is evidence, not an accepted tolerance.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from utils import neuron_models as nm, snn
from utils.classification_metrics import classification_window, expected_correctness
from utils.rsnn_integrity import probability_softmax, temporal_sum
from utils.rsnn_rng import rng_scope

# name, active batch, capacity, T, H, C, bits; fixed for all device/dtype pairs.
CASES = (
    ("tiny", 2, 2, 8, 2, 3, None),
    ("native_binary", 4, 4, 8, 3, 3, 1),
    ("full_float", 128, 128, 64, 12, 6, None),
    ("full_q8", 128, 128, 64, 12, 6, 8),
    ("partial_q8", 17, 128, 64, 12, 6, 8),
    ("wide_float", 128, 128, 64, 50, 6, None),
    ("long_q8", 128, 128, 3700, 12, 6, 8),
)
BETA_OUT = .9375
BIAS = .125
PROJECTION_ARMS = ("P1_2d", "P2_singleton")
LAYOUTS = ("emitted", "history_slice")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def meta(t):
    return dict(shape=list(t.shape), stride=list(t.stride()),
                offset=t.storage_offset(), contiguous=t.is_contiguous(),
                dtype=str(t.dtype), device=str(t.device))


def npval(t):
    return t.detach().cpu().contiguous().numpy()


def safe_scalar(v):
    v = v.item()
    return v if not isinstance(v, float) or np.isfinite(v) else str(v)


def compare(ref, got):
    """Bitwise comparison, including signed zero; no tolerance, no rounding."""
    require(ref.shape == got.shape and ref.dtype == got.dtype and ref.device == got.device,
            "comparison shape/dtype/device mismatch")
    a, b = npval(ref), npval(got)
    ai, bi = a.view(np.dtype("u" + str(a.itemsize))), b.view(np.dtype("u" + str(b.itemsize)))
    mask = ai != bi
    count = int(np.count_nonzero(mask))
    finite = np.isfinite(a) & np.isfinite(b)
    good = bool(finite.all())
    result = dict(exact=count == 0 and good, bit_differences=count,
                  elements=a.size, value_differences=int(np.count_nonzero(a != b)),
                  nonfinite_reference=int(np.count_nonzero(~np.isfinite(a))),
                  nonfinite_candidate=int(np.count_nonzero(~np.isfinite(b))),
                  reference=meta(ref), candidate=meta(got), first=None)
    if a.size:
        # Diagnostic only, calculated in host FP64; never an acceptance threshold.
        result["max_abs_difference"] = float(np.max(np.abs(
            a[finite].astype(np.float64) - b[finite].astype(np.float64)))) if finite.any() else None
    if count:
        idx = tuple(int(i) for i in np.unravel_index(int(mask.argmax()), a.shape))
        digits = 2*a.itemsize
        result["first"] = dict(index=list(idx), reference_value=safe_scalar(a[idx]),
                               candidate_value=safe_scalar(b[idx]),
                               reference_bits=format(int(ai[idx]), f"0{digits}x"),
                               candidate_bits=format(int(bi[idx]), f"0{digits}x"))
    return result


def same(ref, got, label):
    result = compare(ref, got)
    require(result["exact"], f"invalid reference/fixture {label}: {result}")
    return result


def layout_inventory(steps):
    # Compress the regular offsets of strided slices rather than recording
    # T nearly identical metadata dictionaries in every evidence row.
    layouts = {}
    for step in steps:
        layout = meta(step)
        offset = layout.pop("offset")
        key = json.dumps(layout, sort_keys=True)
        entry = layouts.setdefault(key, dict(layout=layout,count=0,
            first_offset=offset,last_offset=offset,min_offset=offset,max_offset=offset,
            offset_increment=None,regular_offsets=True))
        if entry["count"]:
            increment = offset-entry["last_offset"]
            if entry["count"]==1:
                entry["offset_increment"]=increment
            elif entry["offset_increment"]!=increment:
                entry["regular_offsets"]=False
        entry["count"] += 1
        entry["last_offset"]=offset
        entry["min_offset"]=min(entry["min_offset"],offset)
        entry["max_offset"]=max(entry["max_offset"],offset)
    return list(layouts.values())


def readout_reference(spikes, weights):
    # Literal accepted S2 contraction, not a second candidate implementation.
    return torch.einsum("abc,cd->abd", (spikes, weights.t()))


def project_step(z, weights, arm):
    if arm == "P1_2d":
        return torch.einsum("ab,bc->ac", (z, weights.t()))
    if arm == "P2_singleton":
        return torch.einsum("abc,cd->abd", (z.unsqueeze(1), weights.t())).squeeze(1)
    raise ValueError(arm)


def accepted_membrane(projection):
    state = torch.zeros((projection.shape[0], projection.shape[2]),
                        dtype=projection.dtype, device=projection.device)
    states = []
    for t in range(projection.shape[1]):
        state = snn._step_eprop_readout(state, projection[:,t,:], BETA_OUT, BIAS)
        states.append(state)
    return torch.stack(states, dim=1), states


def projection_arm(steps, weights, arm):
    state = torch.zeros((steps[0].shape[0], weights.shape[0]),
                        dtype=weights.dtype, device=weights.device)
    projected, states = [], []
    for z in steps:
        d = project_step(z, weights, arm)
        projected.append(d)
        # Observe the actual candidate projection layout before stacking.
        state = snn._step_eprop_readout(state, d, BETA_OUT, BIAS)
        states.append(state)
    return torch.stack(projected, dim=1), torch.stack(states, dim=1), layout_inventory(projected)


def downstream(ref, got, spikes=None, weights=None):
    """Keep accepted score reduction and loss; diagnose, not train."""
    B,T,C = ref.shape
    y = torch.arange(B, device=ref.device, dtype=torch.long) % C
    one_hot = F.one_hot(y, num_classes=C).to(ref.dtype)
    result = {}
    for label,K in (("full",None), ("last_three",min(3,T))):
        p,q = classification_window(ref,K),classification_window(got,K)
        scores,other = temporal_sum(p),temporal_sum(q)
        err,other_err = p-one_hot[:,None,:],q-one_hot[:,None,:]
        d = dict(scores=compare(scores,other),
                 winners=compare(scores==scores.amax(1,keepdim=True),
                                 other==other.amax(1,keepdim=True)),
                 expected_correctness=compare(expected_correctness(scores,y),
                                              expected_correctness(other,y)),
                 monitoring_loss=compare(F.nll_loss(F.log_softmax(scores,dim=1),y),
                                         F.nll_loss(F.log_softmax(other,dim=1),y)),
                 class_error=compare(err,other_err))
        # One actual affected (or first supervised) step, not a full gradient run.
        # Class error and feedback have the native [B,C] and [B,H] layout.
        if spikes is not None and weights is not None:
            start = 0 if K is None else T-K
            first = d["class_error"]["first"]
            t = start + (first["index"][1] if first else 0)
            a = ref[:,t,:].to(ref.dtype)-one_hot
            b = got[:,t,:].to(ref.dtype)-one_hot
            d["diagnostic_timestep"] = t
            d["hidden_learning_signal"] = compare(
                torch.einsum("bo,or->br",a,weights),
                torch.einsum("bo,or->br",b,weights))
            # Only compute this trace if probabilities differ at this step;
            # otherwise the contribution has identical inputs by construction.
            if first is not None:
                R = spikes.new_zeros((B,spikes.shape[2]))
                for u in range(t+1):
                    R = BETA_OUT * R + spikes[:,u,:]
                d["readout_contribution_unit_multiplier"] = compare(
                    torch.einsum("bo,br->or",a,R),torch.einsum("bo,br->or",b,R))
        d["exact"] = all(v["exact"] for v in d.values()
                         if isinstance(v,dict) and "exact" in v)
        result[label] = d
    return result


def projection_case(case_id, spikes, emitted, weights, ref_projection, ref_membrane, ref_probability):
    for layout,steps in (("emitted",emitted),
                         ("history_slice",[spikes[:,t,:] for t in range(spikes.shape[1])])):
        for arm in PROJECTION_ARMS:
            d,m,layouts = projection_arm(steps,weights,arm)
            p = probability_softmax(m)  # Deliberately keep full-history softmax.
            proj,mem,prob = compare(ref_projection,d),compare(ref_membrane,m),compare(ref_probability,p)
            effects = downstream(ref_probability,p,spikes,weights)
            row = dict(case=case_id,arm=arm,layout=layout,projection=proj,
                       readout_membrane=mem,full_softmax=prob,downstream=effects,
                       input_step_layouts=layout_inventory(steps),projection_step_layouts=layouts,
                       weight_layout=meta(weights))
            if proj["first"]:
                b,t,c = proj["first"]["index"]
                row["first_projection_operands"] = dict(spikes=npval(spikes[b,t]).tolist(),
                                                        weights=npval(weights[c]).tolist())
            row["exact"] = proj["exact"] and mem["exact"] and prob["exact"] and all(
                v["exact"] for v in effects.values())
            yield row


def softmax_case(case_id, membrane, actual_states, ref, spikes=None, weights=None):
    for layout,steps in (("emitted",actual_states),
                         ("history_slice",[membrane[:,t,:] for t in range(membrane.shape[1])])):
        ps = [probability_softmax(v.unsqueeze(1)).squeeze(1) for v in steps]
        got = torch.stack(ps,dim=1)
        prob = compare(ref,got)
        effects = downstream(ref,got,spikes,weights)
        row = dict(case=case_id,arm="SM1_singleton",layout=layout,probability=prob,
                   input_step_layouts=layout_inventory(steps),probability_step_layouts=layout_inventory(ps),
                   downstream=effects,exact=prob["exact"] and all(v["exact"] for v in effects.values()))
        if prob["first"]:
            b,t,_ = prob["first"]["index"]
            row["first_probability_operands"] = dict(logits=npval(membrane[b,t]).tolist(),
                                                      reference_row=npval(ref[b,t]).tolist(),
                                                      candidate_row=npval(got[b,t]).tolist())
        yield row


def actual_forward(config,device,dtype):
    name,B,capacity,T,H,C,bits = config
    I = 8
    # Fixed local generators. No global seed mutation or precision-policy change.
    init = torch.Generator(device=device).manual_seed(411)
    source = torch.Generator(device="cpu").manual_seed(577)
    noise = torch.Generator(device="cpu").manual_seed(719)
    common = dict(batch_size=capacity,fwd_weight_scale=1.5,alpha=0.,weight_variance=15.,
                  eprop=True,linear_decay=False,device=torch.device(device),dtype=dtype,
                  ref_per=2,gamma=15.,spike_threshold=.5,soft_reset=True)
    with rng_scope(initialization=init):
        hidden = nm.recurrent_layer(nb_inputs=I,nb_neurons=H,rec_weight_scale=.2,
                                    beta=.875,allow_autapses=False,**common)
        readout = nm.feedforward_layer(nb_inputs=H,nb_neurons=C,beta=BETA_OUT,**common)
    x = torch.randint(0,2,(B,T,I),generator=source).to(device=device,dtype=dtype)
    x[:,::3,0] = 1.
    hidden.ff_weights[0].fill_(.75)
    hidden.ff_weights[1].fill_(-.5)
    mixed = (torch.rand((C,H),generator=source,dtype=dtype)*2.-1.).to(device)
    mixed[0,0],mixed[0,1] = .625,-.375
    readout.ff_weights.copy_(mixed)
    p = dict(eprop=True,allow_autapses=False,dtype_torch=dtype,data_steps=T,
             nb_input_copies=1,lower_bound=-.5,quantize_weights=bits,
             return_extended_recs=False,beta_mem=BETA_OUT,readout_bias=BIAS)
    emitted,states = [],[]
    orig_hidden,orig_readout = nm._step_manual_recurrent,snn._step_eprop_readout
    def capture_hidden(*a,**kw):
        result = orig_hidden(*a,**kw)
        emitted.append(result[1])  # actual unstacked emitted tensor, no clone
        return result
    def capture_readout(*a,**kw):
        result = orig_readout(*a,**kw)
        states.append(result)  # actual unstacked membrane state
        return result
    sink,tile,diag = [],[],{}
    nm._step_manual_recurrent,snn._step_eprop_readout = capture_hidden,capture_readout
    try:
        with rng_scope(noise=noise,noise_enabled=True):
            prob,recs = snn.run_snn(x,[hidden,readout],p,forward_diagnostics=diag,
                                    _eprop_weight_sink=sink,_eprop_input_sink=tile)
    finally:
        nm._step_manual_recurrent,snn._step_eprop_readout = orig_hidden,orig_readout
    require(len(emitted)==len(states)==T and len(sink)==len(tile)==1,"actual S2 route/handoff missing")
    spikes,membrane = recs[1],recs[2]
    weights = sink[0][2]
    require((weights is readout.ff_weights)==(bits is None),"unexpected mathematical weight identity")
    same(diag["readout_weights"],weights,"same-forward weights")
    same(spikes,torch.stack(emitted,dim=1),"actual emitted layout reconstruction")
    same(membrane,torch.stack(states,dim=1),"actual readout state reconstruction")
    projection = readout_reference(spikes,weights)
    same(diag["readout_projection"],projection,"actual S2 readout projection")
    same(prob,probability_softmax(membrane),"actual S2 full softmax")
    require(bool(((spikes==0)|(spikes==1)).all()) and bool(spikes.any()) and
            bool((spikes==0).any()),"degenerate/nonbinary spike fixture")
    require(bool((weights<0).any()) and bool((weights>0).any()),"missing mixed-sign math weights")
    actual_meta = dict(name=name,B=B,capacity=capacity,T=T,H=H,C=C,I=I,bits=bits,
                       device=device,dtype=str(dtype),spike_count=int(spikes.sum().item()),
                       weights=meta(weights),spike_history=meta(spikes),
                       emitted_layouts=layout_inventory(emitted),membrane_layouts=layout_inventory(states),
                       math_weights_are_master=weights is readout.ff_weights,
                       source="actual S2 synthetic forward")
    return actual_meta,spikes,emitted,weights,projection,membrane,states,prob


def cancellation_fixture(device,dtype):
    # Binary exact spikes and mixed sign weights in [-1,1]; tiny residuals
    # deliberately expose different summation orders, not a training fixture.
    B,T,H,C = 4,8,50,6
    z = torch.ones((B,T,H),device=device,dtype=dtype)
    z[1,:,1::2] = 0
    z[2,::2,::3] = 0
    z[3,1::2,::4] = 0
    eps = 2.**(-24 if dtype==torch.float32 else -53)
    w = torch.tensor([1.,eps,-1.,-eps,.125,-.125],device=device,dtype=dtype).repeat(9)[:H]
    w = torch.stack([w.roll(i) for i in range(C)])
    steps = [z[:,t,:].contiguous() for t in range(T)]
    d = readout_reference(z,w)
    m,states = accepted_membrane(d)
    return z,steps,w,d,m,states,probability_softmax(m)


def stress_logits(device,dtype):
    e = 2.**(-23 if dtype==torch.float32 else -52)
    patterns = torch.tensor([[0,0,0,0,0,0],[1,1+e,1-e,1,1,1],
        [10000,9999,9998,-10000,0,-1],[-10000,-10000,-10000,-10000,-10000,-10000],
        [-1000,-100,0,10,100,1000],[1e-8,-1e-8,0.,-0.,2e-8,-2e-8],
        [-3,-3,-3,-4,-4,-4],[2,1,-1,-2,0,.25]],device=device,dtype=dtype)
    b = torch.arange(17,device=device)[:,None]
    t = torch.arange(64,device=device)[None,:]
    logits = patterns[(b+t)%8]
    return logits,[logits[:,i,:].contiguous() for i in range(64)]


def emit(file,row):
    file.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
    file.flush()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    require(torch.cuda.is_available(),"qualified validation requires CUDA")
    args.out.mkdir(parents=True,exist_ok=True)
    projection,softmax,cases = [],[],[]
    environment = dict(torch=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),matmul_precision=torch.get_float32_matmul_precision(),
        allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        default_dtype=str(torch.get_default_dtype()),threads=torch.get_num_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled())
    (args.out/"kernel_environment.json").write_text(json.dumps(environment,indent=2)+"\n")
    with (args.out/"projection.jsonl").open("x") as pf, (args.out/"softmax.jsonl").open("x") as sf, \
         (args.out/"cases.jsonl").open("x") as cf:
        for device in ("cpu","cuda:0"):
            for dtype in (torch.float32,torch.float64):
                for config in CASES:
                    case_id = f"{device}/{dtype}/{config[0]}"
                    print("CASE",case_id,flush=True)
                    metadata,z,steps,w,d,m,states,p = actual_forward(config,device,dtype)
                    emit(cf,dict(case=case_id,**metadata))
                    cases.append(case_id)
                    for row in projection_case(case_id,z,steps,w,d,m,p):
                        emit(pf,row); projection.append({k:row[k] for k in ('case','arm','layout','exact')})
                    for row in softmax_case(case_id,m,states,p,z,w):
                        emit(sf,row); softmax.append({k:row[k] for k in ('case','arm','layout','exact')})
                    del metadata,z,steps,w,d,m,states,p
                case_id = f"{device}/{dtype}/synthetic_cancellation"
                print("CASE",case_id,flush=True)
                z,steps,w,d,m,states,p = cancellation_fixture(device,dtype)
                emit(cf,dict(case=case_id,source="synthetic cancellation; emitted layout is a contiguous analogue",
                             spike_history=meta(z),weights=meta(w)))
                cases.append(case_id)
                for row in projection_case(case_id,z,steps,w,d,m,p):
                    emit(pf,row); projection.append({k:row[k] for k in ('case','arm','layout','exact')})
                del z,steps,w,d,m,states,p
                case_id = f"{device}/{dtype}/synthetic_logits"
                print("CASE",case_id,flush=True)
                m,states = stress_logits(device,dtype)
                emit(cf,dict(case=case_id,source="synthetic logits; emitted layout is a contiguous analogue",
                             membrane=meta(m)))
                cases.append(case_id)
                for row in softmax_case(case_id,m,states,probability_softmax(m)):
                    emit(sf,row); softmax.append({k:row[k] for k in ('case','arm','layout','exact')})
                del m,states
    require(len(cases)==36 and len(projection)==128 and len(softmax)==64,
            "incomplete feasibility matrix")
    def summarize(rows):
        arms = {}
        for row in rows:
            key = row["arm"]+"/"+row["layout"]
            a = arms.setdefault(key,dict(cases=0,exact=0,divergent_cases=[]))
            a["cases"] += 1
            a["exact"] += int(row["exact"])
            if not row["exact"]:
                a["divergent_cases"].append(row["case"])
        return arms
    summary = dict(cases=len(cases),actual_forward_cases=28,projection_comparisons=len(projection),
                   softmax_comparisons=len(softmax),projection=summarize(projection),
                   softmax=summarize(softmax),all_exact=all(x["exact"] for x in projection+softmax),
                   disposition="review required; no production change or automatic acceptance")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
    # A numerical divergence is a completed assessment requiring review, not
    # an incomplete run. Both gates always execute unless a setup/runtime fault.
    return 0 if summary["all_exact"] else 2


if __name__=="__main__":
    sys.exit(main())
