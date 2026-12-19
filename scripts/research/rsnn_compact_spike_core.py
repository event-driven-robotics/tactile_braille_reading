"""Research-only compact spike representation; never imported by production."""
import ast
import hashlib
from pathlib import Path
import textwrap
import torch
from utils import neuron_models as nm

BLOB="be5c748572667f05556f48416232e8c7a7354b9c"
ARMS=("R","C")
CAP=262144
ERROR="Non-binary compact spike observation"
RAW="Non-finite pre-clamp, threshold difference or reset state"
SYN="neuron dynamics: non-finite synaptic history"
META="Unexpected compact spike observation layout, shape or dtype"
ATTRS=("refractory_rec","clamp_rec","threshold_rec")
DTYPES=(torch.float32,torch.float64)

def blob(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()

def verified(path):
    raw=Path(path).read_bytes()
    assert blob(raw)==BLOB and raw==Path(nm.__file__).read_bytes()
    return raw.decode()

def segment(raw,name,cls=None):
    nodes=ast.parse(raw).body
    if cls:
        nodes=next(n.body for n in nodes if isinstance(n,ast.ClassDef) and n.name==cls)
    n=next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==name)
    return "".join(raw.splitlines(keepends=True)[n.lineno-1:n.end_lineno])

def replace(src,old,new):
    assert src.count(old)==1,old
    return src.replace(old,new,1)

def reversible(src,edits):
    changed=src
    for old,new in edits:
        changed=replace(changed,old,new)
    restored=changed
    for old,new in reversed(edits):
        restored=replace(restored,new,old)
    assert restored==src
    return changed

def ordinary(t,parameter=False):
    return (type(t) in ((torch.Tensor,torch.nn.Parameter) if parameter else (torch.Tensor,))
            and t.layout==torch.strided and not t.is_conj() and not t.is_neg()
            and not t.is_inference() and (parameter or not t.requires_grad))

def qualified(x,w,spikes,model):
    # Explicit research namespace selection, not a deployable guard.
    # No capability bypass if a private mode query is unavailable.
    try:
        if (torch.is_grad_enabled() or torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu")
            or torch.autograd.forward_ad._current_level!=-1
            or torch.overrides._is_torch_function_mode_enabled()
            or torch.utils._python_dispatch.is_in_torch_dispatch_mode()):
            return False
    except (AttributeError,TypeError):
        return False
    return (type(model) is nm.recurrent_layer and ordinary(x) and ordinary(spikes)
            and ordinary(w,True) and x.device.type=="cuda" and x.dtype in DTYPES
            and x.is_contiguous() and x.dtype==spikes.dtype==w.dtype
            and x.device==spikes.device==w.device
            and (model.ref_per is None or model.ref_per<=0 or ordinary(model.ref_per_tensor)))

def codes(value):
    assert value.dtype in DTYPES and ordinary(value) and value.is_contiguous()
    integer,one=(torch.int32,0x3f800000) if value.dtype==torch.float32 else (torch.int64,0x3ff0000000000000)
    # Flatten explicitly: dtype-view requires unit last stride even for singleton dimensions.
    bits=value.view(-1).view(integer).view(value.shape)
    out=torch.full(value.shape,2,dtype=torch.uint8,device=value.device)
    out.masked_fill_(bits==0,0)
    out.masked_fill_(bits==one,1)
    return out

def write(history,t,value,dtype):
    if (not ordinary(value) or value.shape!=(history.shape[0],history.shape[2])
        or value.dtype!=dtype or value.device!=history.device or not value.is_contiguous()
        or history.untyped_storage().data_ptr()==value.untyped_storage().data_ptr()):
        raise RuntimeError(META)
    history[:,t,:].copy_(codes(value))

def validate(history,observe=None):
    assert history.dtype==torch.uint8 and history.is_contiguous()
    flat=history.view(-1)
    valid=torch.ones((),dtype=torch.bool,device=history.device)
    for start in range(0,flat.numel(),CAP):
        chunk=flat[start:start+CAP]
        if observe is not None:
            observe(start,chunk.numel())
        valid.logical_and_((chunk<=1).all())
    if not bool(valid):
        raise FloatingPointError(ERROR)

def widen(history,dtype):
    # Caller must have successfully validated every byte. Explicit destination
    # preserves canonical batch-major strides even in singleton cases.
    out=torch.empty(history.shape,dtype=dtype,device=history.device)
    out.copy_(history)
    return out

INIT="""        if direct_history:
            # Standard batch-major storage, as produced by stacking contiguous steps.
            pre_reset_membrane_history = spikes.new_empty(input_activity.shape)
            spike_history = spikes.new_empty(input_activity.shape)
"""
WRITE="""                _record_direct_hidden_step(spike_history, t, spikes)
"""
CHECK="""        # Boolean suppression mask [B,T,N] when refractoriness is enabled;"""
END="""        if return_syn:
            return spike_history, pre_reset_membrane_history, synaptic_history
"""
def sources(reference,arm,observed=False,profile=False):
    raw=verified(reference)
    original=segment(raw,"compute_activity","recurrent_layer")
    helper=segment(raw,"_step_manual_recurrent")
    assert arm in ARMS
    edits=[]
    if arm=="C":
        edits=[
            (INIT, """        compact = direct_history and _compact_qualified(input_activity, recurrent_weights, spikes, self)
        if direct_history:
            # Original membrane recording; independent compact spike destination.
            pre_reset_membrane_history = spikes.new_empty(input_activity.shape)
            spike_history = (torch.empty(input_activity.shape, dtype=torch.uint8, device=spikes.device)
                             if compact else spikes.new_empty(input_activity.shape))
"""),
            (WRITE, """                if compact:
                    _compact_write(spike_history, t, spikes, pre_reset_membrane_history.dtype)
                else:
                    _record_direct_hidden_step(spike_history, t, spikes)
"""),
            (CHECK, """        if compact:
            _compact_mark("scan_entry", self, spike_history)
            _compact_validate(spike_history)
            _compact_mark("scan_accepted", self, spike_history)
"""+CHECK),
            (END, """        if compact:
            _compact_mark("release_entry", self, spike_history)
            del integrity_flags, synaptic_finite_flags, refractory_rec, clamp_rec, threshold_rec
            _compact_mark("lists_released", self, spike_history)
            del synaptic_state, post_reset_membrane, spikes, next_post_reset_membrane
            del synaptic_drive, membrane_drive, unclamped_membrane_drive, threshold_relative_membrane, refractory_mask
            del recurrent_weights
            if not getattr(self, "allow_autapses", False):
                del recurrent_connectivity_mask
            _compact_mark("materialize_entry", self, spike_history)
            compact_history = spike_history
            spike_history = _compact_widen(compact_history, pre_reset_membrane_history.dtype)
            _compact_mark("materialized", self, spike_history)
            del compact_history
            _compact_mark("compact_released", self, spike_history)
"""+END)]
    src=reversible(original,edits)
    # Batch-level activation is recorded in every arm; no timestep callbacks
    # in lightweight measurement.
    src=reversible(src,[("        for t in range(nb_steps):",
                        '        _compact_mark("activation", self, '+("compact" if arm=="C" else "False")+', direct_history)\n        for t in range(nb_steps):')])
    if observed:
        anchors=[
            ('        for t in range(nb_steps):','loop_entry'),
            ('        # The direct route filled every timestep;','loop_complete'),
            ('        if not bool(torch.stack(integrity_flags).all()):','raw_entry'),
            ('        if synaptic_history is not None:\n            finite_tensors','raw_accepted'),
            (('        if compact:\n            _compact_mark("scan_entry"' if arm=="C" else CHECK),'checks_accepted'),
            ('        # Manual e-prop only, with a lower bound:','refractory_published'),
            ('        # Threshold history is available for e-prop or extended recordings.','clamp_published'),
            (('        if compact:\n            _compact_mark("release_entry"' if arm=="C" else END),'threshold_published'),
            (END,'returning')]
        src=reversible(src,[(a,'        _compact_mark("'+label+'", self, spike_history)\n'+a) for a,label in anchors])
    if profile:
        src=reversible(src,[("        for t in range(nb_steps):","        for t in range(nb_steps):\n            _compact_begin(t)"),
                            ("            post_reset_membrane = next_post_reset_membrane",
                             "            post_reset_membrane = next_post_reset_membrane\n            _compact_end(t)")])
    return textwrap.dedent(src),helper

def function(reference,arm,*,observe=None,profile=None,step_wrapper=None,fp_write=None,
             byte_write=None,scan=None,materialize=None,torch_proxy=None):
    src,helper=sources(reference,arm,observed=observe is not None,profile=profile is not None)
    decisions=[]
    def mark(label,model,*args):
        if label=="activation":
            decisions.append(tuple(args))
        if observe is not None:
            observe(label,model,*args)
    ns=dict(vars(nm),_compact_qualified=qualified,_compact_write=byte_write or write,
            _compact_validate=scan or validate,_compact_widen=materialize or widen,
            _compact_mark=mark,_compact_begin=None if profile is None else profile.begin,
            _compact_end=None if profile is None else profile.end)
    exec(compile(helper,"<verified original manual step>","exec"),ns)
    if step_wrapper is not None:
        ns["_step_manual_recurrent"]=step_wrapper(ns["_step_manual_recurrent"])
    if torch_proxy is not None:
        ns["torch"]=torch_proxy
    exec(compile(src,"<compact "+arm+">","exec"),ns)
    fn=ns["compute_activity"]
    def invoke(*args,**kw):
        # Capture actual accepted forward observer's writer at call time.
        ns["_record_direct_hidden_step"]=fp_write or nm._record_direct_hidden_step
        return fn(*args,**kw)
    invoke.decisions=decisions
    return invoke

def static(reference,out):
    for arm in ARMS:
        for observed,profile in ((False,False),(True,False),(True,True)):
            src,helper=sources(reference,arm,observed,profile)
            compile(src,"<reviewed method>","exec")
            compile(helper,"<original helper>","exec")
            assert src.count("torch.isfinite(")==2 and src.count("bool(torch.stack(")==2
            (out/f"native_{arm}_{int(observed)}_{int(profile)}.py").write_text(src)
        (out/f"helper_{arm}.py").write_text(helper)
    assert (out/"helper_R.py").read_bytes()==(out/"helper_C.py").read_bytes()
