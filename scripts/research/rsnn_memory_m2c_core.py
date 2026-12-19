"""M2c isolated reversible source variants; no production dispatch."""
import ast
import textwrap
from pathlib import Path
import torch
from utils import neuron_models as nm
from scripts.research.rsnn_memory_m5b_core import source, method, replace_once

BASE="fa8f37fa2c6276ba4232b2eda0a1423b5ccd41f7"
TREE="5ccb6f3bab8cd68ef4126df7d56f6d7b9a9f240d"
ARMS=("R","F","C")
ATTRS=("refractory_rec","clamp_rec","threshold_rec")
RAW_ERROR="Non-finite pre-clamp, threshold difference or reset state"
SYN_ERROR="neuron dynamics: non-finite synaptic history"
ANCHOR="        if direct_history:\n            # Standard batch-major storage"
CALL="""_step_manual_recurrent(
                    self, input_activity[:, t], recurrent_weights,
                    post_reset_membrane, spikes, lower_bound, clamp_rec, threshold_rec)"""
CLAMP="        clamp_rec.append((membrane_drive >= float(lower_bound)).detach())"
REF="                refractory_rec.append(refractory_mask)"
REF_PUB="torch.stack(refractory_rec, dim=1)"
CLAMP_PUB="torch.stack(clamp_rec, dim=1)"
ACTIVE="""        _m2c_active = (direct_history and type(input_activity) is torch.Tensor
                       and input_activity.dtype in (torch.float32, torch.float64)
                       and (input_activity.device.type == 'cuda'
                            or (_m2c_allow_cpu and input_activity.device.type == 'cpu')))
"""
# R uses the actual unchanged source, including M2a and M5b's original flags.

def reversible(original, edits):
    changed=original
    for old,new in edits:
        changed=replace_once(changed,old,new)
    restored=changed
    for old,new in reversed(edits):
        restored=replace_once(restored,new,old)
    assert restored==original
    return changed

def helper_source(reference):
    raw=source(reference)
    node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)
              and n.name=="_step_manual_recurrent")
    return "".join(raw.splitlines(keepends=True)[node.lineno-1:node.end_lineno])

def variant(reference,arm):
    original=method(reference)
    helper=helper_source(reference)
    assert arm in ARMS
    if arm=="R":
        return original,helper
    mask="refractory_rec" if arm=="F" else "clamp_rec"
    init=ACTIVE+f"""        _m2c_active = _m2c_active and {mask} is not None
        if _m2c_active:
            {mask} = torch.empty(input_activity.shape, dtype=torch.bool, device=spikes.device)
"""
    edits=[(ANCHOR,init+ANCHOR)]
    if arm=="F":
        edits.extend([
            (REF,"                if _m2c_active:\n                    _m2c_write(refractory_rec, t, refractory_mask)\n                else:\n    "+REF),
            (REF_PUB,"(refractory_rec if _m2c_active else "+REF_PUB+")"),
        ])
    else:
        direct=CALL.replace("_step_manual_recurrent(","_m2c_clamp_step(",1).replace("clamp_rec, threshold_rec)","clamp_rec, threshold_rec, t)")
        edits.extend([(CALL,"("+direct+" if _m2c_active else "+CALL+")"),
                      (CLAMP_PUB,"(clamp_rec if _m2c_active else "+CLAMP_PUB+")")])
        helper=reversible(helper,[
            ("def _step_manual_recurrent(","def _m2c_clamp_step("),
            ("clamp_rec, threshold_rec):","clamp_rec, threshold_rec, t):"),
            (CLAMP,"        _m2c_write(clamp_rec, t, (membrane_drive >= float(lower_bound)).detach())"),
        ])
    return reversible(original,edits),helper

def observed(method_src,arm,protocol):
    if protocol=="plain":
        return method_src
    if protocol=="profile":
        return reversible(method_src,[
            ("        for t in range(nb_steps):","        for t in range(nb_steps):\n            _m2c_begin(t)"),
            ("            post_reset_membrane = next_post_reset_membrane",
             "            post_reset_membrane = next_post_reset_membrane\n            _m2c_end(t)"),
        ])
    assert protocol in ("check","memory")
    active="False" if arm=="R" else "_m2c_active"
    # All observations are outside the timestep loop; actual writes observed
    # only in correctness, not allocation/primary timing.
    inserts=[
        (ANCHOR,f"        _m2c_observe('activation', self, {active}, direct_history)\n"),
        ("        for t in range(nb_steps):","        _m2c_observe('loop_entry', self, refractory_rec, clamp_rec)\n"),
        ("        # The direct route filled every timestep;","        _m2c_observe('loop_complete', self, refractory_rec, clamp_rec)\n"),
        ("        if not bool(torch.stack(integrity_flags).all()):",
         "        _m2c_observe('raw_entry', self, integrity_flags, synaptic_finite_flags)\n"),
        ("        if synaptic_history is not None:\n            finite_tensors",
         "        _m2c_observe('raw_accepted', self)\n"),
        ("        # Boolean suppression mask [B,T,N]","        _m2c_observe('checks_accepted', self)\n"),
        ("        # Manual e-prop only, with a lower bound:","        _m2c_observe('refractory_published', self)\n"),
        ("        # Threshold history is available for e-prop or extended recordings.",
         "        _m2c_observe('clamp_published', self)\n"),
        ("        if return_syn:\n            return spike_history","        _m2c_observe('threshold_published', self)\n"),
    ]
    return reversible(method_src,[(a,b+a) for a,b in inserts])

def function(reference,arm,protocol="plain",*,allow_cpu=False,observe=None,
             write=None,step_wrapper=None,torch_proxy=None,begin=None,end=None):
    original,helper=variant(reference,arm)
    ns=dict(vars(nm),_m2c_allow_cpu=allow_cpu,_m2c_observe=observe,
            _m2c_write=nm._record_direct_hidden_step if write is None else write,
            _m2c_begin=begin,_m2c_end=end)
    if torch_proxy is not None:
        ns["torch"]=torch_proxy
    if arm=="C":
        exec(compile(helper,"<M2c clamp helper>","exec"),ns)
        if step_wrapper:
            ns["_m2c_clamp_step"]=step_wrapper(ns["_m2c_clamp_step"])
    if step_wrapper:
        ns["_step_manual_recurrent"]=step_wrapper(nm._step_manual_recurrent)
    exec(compile(textwrap.dedent(observed(original,arm,protocol)),"<M2c recurrent "+arm+">","exec"),ns)
    return ns["compute_activity"]

def static(reference,out):
    orig=method(reference)
    for arm in ARMS:
        meth,helper=variant(reference,arm)
        if arm=="R":
            assert meth==orig and helper==helper_source(reference)
        for protocol in ("plain","check","memory","profile"):
            src=textwrap.dedent(observed(meth,arm,protocol))
            compile(src,"<M2c "+arm+"/"+protocol+">","exec")
            assert src.count("torch.isfinite(")==2
            assert src.count("bool(torch.stack(")==2
            (out/f"native_{arm}_{protocol}.py").write_text(src)
        compile(helper,"<M2c helper>","exec")
        (out/f"helper_{arm}.py").write_text(helper)
    print("PASS immutable reference, exact reversible edits and generated source compilation")

def layout(v,B,T,H,device):
    assert type(v) is torch.Tensor and v.dtype==torch.bool and v.device==device
    assert tuple(v.shape)==(B,T,H) and v.is_contiguous() and v.storage_offset()==0
    assert v.stride()==(T*H,H,1) and v.untyped_storage().nbytes()==B*T*H
