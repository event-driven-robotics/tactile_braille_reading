"""E2 research-only encoder; immutable original compact core supplies R and C."""
from pathlib import Path
import torch
from scripts.research import rsnn_compact_spike_core as c
from utils import neuron_models as nm

ARMS=("R","C","E2")
CAP,ERROR,RAW,SYN,META,ATTRS,DTYPES,BLOB=(c.CAP,c.ERROR,c.RAW,c.SYN,c.META,c.ATTRS,c.DTYPES,c.BLOB)
blob,verified,reversible,codes,validate,widen=(c.blob,c.verified,c.reversible,c.codes,c.validate,c.widen)
CORE="e721292cf1bda662a2f3778ca6526e66ad5a569e"
CORRECTNESS="f6d25520be51d4f482ce788b2cf02d3b52ea81a7"
BENCH="4d9fd94746854416943bb8d964a1ad812c68be88"
SUMMARY="db2a1ba0255d58c165f7739405b75d64340d8a61"
def pinned(module,sha):
    raw=Path(module.__file__).read_bytes()
    assert blob(raw)==sha
    return raw.decode()

def constants(history):
    return tuple(torch.full((),v,dtype=torch.uint8,device=history.device) for v in (0,1,2))

def masks_and_inner(value,constants):
    zero,one,invalid=constants
    integer,one_bits=(torch.int32,0x3f800000) if value.dtype==torch.float32 else (torch.int64,0x3ff0000000000000)
    bits=value.view(-1).view(integer).view(value.shape)
    is_zero=bits==0
    is_one=bits==one_bits
    inner=torch.where(is_one,one,invalid)
    return is_zero,inner

def select(dst,is_zero,inner,zero):
    return torch.where(is_zero,zero,inner,out=dst)

reference_write=c.write

def write(history,t,value,dtype,local):
    assert type(local) is tuple and len(local)==3
    # The accepted C metadata gate, unchanged.
    if (not c.ordinary(value) or value.shape!=(history.shape[0],history.shape[2])
        or value.dtype!=dtype or value.device!=history.device or not value.is_contiguous()
        or history.untyped_storage().data_ptr()==value.untyped_storage().data_ptr()):
        raise RuntimeError(META)
    is_zero,inner=masks_and_inner(value,local)
    dst=history[:,t,:]
    assert select(dst,is_zero,inner,local[0]) is dst

def sources(reference,arm,observed=False,profile=False):
    pinned(c,CORE)
    if arm!="E2":
        return c.sources(reference,arm,observed,profile)
    src,helper=c.sources(reference,"C",observed,profile)
    release_anchor=('    _compact_mark("loop_complete", self, spike_history)' if observed
                    else '    # The direct route filled every timestep;')
    edits=[
        ('    for t in range(nb_steps):','    if compact:\n        _e2_constants = _e2_make_constants(spike_history)\n    for t in range(nb_steps):'),
        ('            _compact_write(spike_history, t, spikes, pre_reset_membrane_history.dtype)',
         '            _compact_write(spike_history, t, spikes, pre_reset_membrane_history.dtype, _e2_constants)'),
        (release_anchor,'    if compact:\n        del _e2_constants\n'+release_anchor)]
    return reversible(src,edits),helper

def function(reference,arm,*,observe=None,profile=None,step_wrapper=None,fp_write=None,
             byte_write=None,scan=None,materialize=None,torch_proxy=None):
    if arm!="E2":
        return c.function(reference,arm,observe=observe,profile=profile,step_wrapper=step_wrapper,
                          fp_write=fp_write,byte_write=byte_write,scan=scan,materialize=materialize,torch_proxy=torch_proxy)
    src,helper=sources(reference,arm,observe is not None,profile is not None)
    decisions=[]
    def mark(label,model,*args):
        if label=="activation":
            decisions.append(tuple(args))
        if observe is not None: observe(label,model,*args)
    ns=dict(vars(nm),_compact_qualified=c.qualified,_compact_write=byte_write or write,
            _compact_validate=scan or validate,_compact_widen=materialize or widen,
            _compact_mark=mark,_compact_begin=None if profile is None else profile.begin,
            _compact_end=None if profile is None else profile.end,_e2_make_constants=constants)
    exec(compile(helper,"<verified original manual step>","exec"),ns)
    if step_wrapper is not None: ns["_step_manual_recurrent"]=step_wrapper(ns["_step_manual_recurrent"])
    if torch_proxy is not None: ns["torch"]=torch_proxy
    exec(compile(src,"<E2 compact method>","exec"),ns)
    fn=ns["compute_activity"]
    def invoke(*args,**kw):
        ns["_record_direct_hidden_step"]=fp_write or nm._record_direct_hidden_step
        return fn(*args,**kw)
    invoke.decisions=decisions
    return invoke

def adapted(module,sha,edits):
    raw=pinned(module,sha)
    src=reversible(raw,edits)
    ns=dict(__name__="<isolated E2 adapter>",__file__=module.__file__)
    exec(compile(src,"<isolated E2 adapter>","exec"),ns)
    return ns,src

def static(reference,out):
    for arm in ARMS:
        for observed,profile in ((False,False),(True,False),(True,True)):
            src,helper=sources(reference,arm,observed,profile)
            compile(src,"<generated native method>","exec")
            compile(helper,"<original helper>","exec")
            assert src.count("torch.isfinite(")==2 and src.count("bool(torch.stack(")==2
            (out/f"native_{arm}_{int(observed)}_{int(profile)}.py").write_text(src)
        (out/f"helper_{arm}.py").write_text(helper)
    assert len({(out/f"helper_{arm}.py").read_bytes() for arm in ARMS})==1
