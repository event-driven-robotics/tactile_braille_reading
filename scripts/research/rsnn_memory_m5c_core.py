"""M5c research-only isolated variants of the immutable eligibility implementation."""
import ast
import weakref
from pathlib import Path
import torch
from utils import train_snn as training
from scripts.research.rsnn_memory_m5b_core import blob, replace_once

BASE="119188a15f8e7207940805d23fba62b81cc59877"
TREE="5894d68bd2ec0b548f6a0d5f66bc7ac2d2aee604"
TRAIN_BLOB="77291cea62f5529f720bc767f6ec2428217d67c7"
ARMS=("R","L","G","V")
MODES=("bellec","frenkel")
L_EDITS=[["torch.einsum(\"bo,or->br\",class_error,readout_math_weights)","_m5c_feedback(class_error,readout_math_weights)"],["torch.einsum(\n                        \"br,bi->ri\" if use_factorized_traces else \"br,bri->ri\",surrogate_weighted_learning_signal,state_derivative_traces[0])","(_m5c_outer if use_factorized_traces else _m5c_receiver)(surrogate_weighted_learning_signal,state_derivative_traces[0])"],["torch.einsum(\n                        \"br,bj->rj\" if use_factorized_traces else \"br,brj->rj\",surrogate_weighted_learning_signal,state_derivative_traces[1])","(_m5c_outer if use_factorized_traces else _m5c_receiver)(surrogate_weighted_learning_signal,state_derivative_traces[1])"],["torch.einsum(\"br,bri->ri\",hidden_learning_signal,filtered_eligibility_traces[0])","_m5c_receiver(hidden_learning_signal,filtered_eligibility_traces[0])"],["torch.einsum(\"br,brj->rj\",hidden_learning_signal,filtered_eligibility_traces[1])","_m5c_receiver(hidden_learning_signal,filtered_eligibility_traces[1])"],["torch.einsum(\"bo,br->or\",class_error,filtered_hidden_spikes)","_m5c_outer(class_error,filtered_hidden_spikes)"]]
G_EDITS=[["state_derivative_traces[family_index] = state_derivative_traces[family_index] * clamp_gate[t].unsqueeze(-1)","state_derivative_traces[family_index].mul_(clamp_gate[t].unsqueeze(-1))"]]
V_EDITS=[["        for family_index, presynaptic_activity in enumerate((expanded_input_history[t],previous_hidden_spikes)):","        _m5c_gate = _m5c_psi = None\n        for family_index, presynaptic_activity in enumerate((expanded_input_history[t],previous_hidden_spikes)):"],["clamp_gate[t].unsqueeze(-1)","(_m5c_gate if _m5c_gate is not None else (_m5c_gate := clamp_gate[t].unsqueeze(-1)))"],["psi.unsqueeze(-1) * local_state_derivative","(_m5c_psi if _m5c_psi is not None else (_m5c_psi := psi.unsqueeze(-1))) * local_state_derivative"]]
S_EDITS=[["    if not np.isfinite(nominal_threshold) or nominal_threshold <= 0.0:\n        raise ValueError(f\"spike_threshold must be > 0 for e-prop, got {nominal_threshold}\")\n","    # The unchanged grads_batch has already validated this Python float.\n"],["BELLEC_PSEUDO_DERIVATIVE_DAMPENING\n            / nominal_threshold","_m5c_scale('bellec', nominal_threshold, params)"],["float(params['gamma'])","_m5c_scale('frenkel', nominal_threshold, params)"]]

def source(reference):
    raw=Path(reference).read_bytes()
    assert blob(raw)==TRAIN_BLOB and raw==Path(training.__file__).read_bytes()
    return raw.decode("utf-8")

def extract(raw,name):
    n=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name==name)
    start=min([n.lineno]+[d.lineno for d in n.decorator_list])
    return "".join(raw.splitlines(keepends=True)[start-1:n.end_lineno])

def reversible(original,edits):
    changed=original
    for a,b in edits:
        changed=replace_once(changed,a,b)
    restored=changed
    for a,b in reversed(edits):
        restored=replace_once(restored,b,a)
    assert restored==original
    return changed

def variants(reference,arm):
    assert arm in ARMS
    raw=source(reference)
    step=extract(raw,"_step_eprop")
    surrogate=extract(raw,"_eprop_spike_derivative")
    grads=extract(raw,"grads_batch")
    if arm=="L":
        step=reversible(step,L_EDITS)
    elif arm=="G":
        step=reversible(step,G_EDITS)
    elif arm=="V":
        step=reversible(step,V_EDITS)
        surrogate=reversible(surrogate,S_EDITS)
    return dict(_step_eprop=step,_eprop_spike_derivative=surrogate,grads_batch=grads)

def feedback(a,b):
    return torch.bmm(a.unsqueeze(0),b.unsqueeze(0)).squeeze(0)

def outer(a,b):
    return torch.bmm(a.transpose(0,1).unsqueeze(0),b.unsqueeze(0)).squeeze(0)

def receiver(a,b):
    return torch.bmm(a.transpose(0,1).unsqueeze(1),b.permute(1,0,2)).squeeze(1)

CONTRACTIONS={"bo,or->br":feedback,"br,bi->ri":outer,"br,bj->rj":outer,
              "br,bri->ri":receiver,"br,brj->rj":receiver,"bo,br->or":outer}

def qualified(args,arm,allow_cpu):
    # Explicit research dispatch only; never change public production dispatch.
    # No custom tensor/dict hooks, autocast, unsupported shapes/types or devices.
    p=args["params"]
    if type(p) is not dict:
        return False
    if arm=="V" and type(p.get("gamma")) not in (int,float):
        return False
    x=args["expanded_input_history"]
    ordinary=(torch.Tensor,torch.nn.Parameter)
    if type(x) not in ordinary or x.ndim!=3 or min(x.shape)<=0:
        return False
    if x.dtype not in (torch.float32,torch.float64) or x.device.type not in (("cuda","cpu") if allow_cpu else ("cuda",)):
        return False
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda") or torch.is_inference_mode_enabled():
        return False
    T,B,I=x.shape
    z=args["hidden_spike_history"]
    prob=args["readout_probability_history"]
    if type(z) not in ordinary or type(prob) not in ordinary or z.ndim!=3 or prob.ndim!=3:
        return False
    H,C=z.shape[-1],prob.shape[-1]
    if min(H,C)<=0:
        return False
    math=[args[k] for k in ("input_math_weights","recurrent_math_weights","readout_math_weights")]
    for v,shape in zip([x,z,prob,args["hidden_pre_reset_membrane_history"],*math],
                       [(T,B,I),(T,B,H),(T,B,C),(T,B,H),(H,I),(H,H),(C,H)]):
        if type(v) not in ordinary or tuple(v.shape)!=shape or v.layout!=torch.strided or v.dtype!=x.dtype or v.device!=x.device:
            return False
    y=args["one_hot_targets"]
    if type(y) not in ordinary or tuple(y.shape)!=(B,C) or y.device!=x.device or y.layout!=torch.strided:
        return False
    for k in ("refractory_mask","clamp_gate"):
        v=args.get(k)
        if v is not None and (type(v) not in ordinary or tuple(v.shape)!=(T,B,H) or v.dtype!=torch.bool or v.device!=x.device or v.layout!=torch.strided):
            return False
    theta=args.get("realized_threshold")
    if theta is not None and (type(theta) not in ordinary or tuple(theta.shape)!=(T,) or theta.dtype!=x.dtype or theta.device!=x.device or theta.layout!=torch.strided):
        return False
    targets=args.get("grad_targets")
    if targets is not None and (type(targets) is not tuple or len(targets)!=3):
        return False
    for v,shape in zip(math if targets is None else targets,[(H,I),(H,H),(C,H)]):
        if type(v) not in ordinary or tuple(v.shape)!=shape or v.dtype!=x.dtype or v.device!=x.device or v.layout!=torch.strided:
            return False
        if not v.is_leaf:
            return False
        if v.grad is not None and (type(v.grad) not in ordinary or v.grad.dtype!=v.dtype or v.grad.device!=v.device or v.grad.layout!=torch.strided):
            return False
    return arm!="G" or args.get("clamp_gate") is not None

def build(reference,arm,*,allow_cpu=False,observe=None,before_step=None,profile=None,memory=None):
    """Compile and bind before measurement. Isolated, serial, nonreentrant callable."""
    codes={a:{k:compile(v,"<M5c "+a+" "+k+">","exec") for k,v in variants(reference,a).items()}
           for a in dict.fromkeys(("R",arm))}
    last={}
    cached=[]
    state_ref=None
    def scale(mode,nominal,params):
        # First use at original arithmetic site, after support calculation.
        if not cached:
            cached.append(training.BELLEC_PSEUDO_DERIVATIVE_DAMPENING/nominal
                          if mode=="bellec" else float(params["gamma"]))
            last["scale_preparations"]+=1
        return cached[0]
    def bind(chosen):
        ns=dict(vars(training),_m5c_feedback=feedback,_m5c_outer=outer,
                _m5c_receiver=receiver,_m5c_scale=scale)
        for k in ("_eprop_spike_derivative","_step_eprop"):
            exec(codes[chosen][k],ns)
        if observe is not None or before_step is not None or profile is not None:
            original=ns["_step_eprop"]
            def step(state,t,*a,**kw):
                if before_step is not None:
                    before_step(state,t)
                if profile is not None:
                    profile.begin(t)
                result=original(state,t,*a,**kw)
                if profile is not None:
                    profile.end(t)
                last["steps"]+=1
                if observe is not None:
                    observe(state,t)
                return result
            ns["_step_eprop"]=step
        if memory is not None:
            original_init=ns["_init_eprop_state"]
            original_final=ns["_finalize_eprop"]
            def init(*a,**kw):
                nonlocal state_ref
                memory("state_init_entry")
                state=original_init(*a,**kw)
                state_ref=weakref.ref(state)
                memory("state_initialized",state)
                return state
            def finalize(*a,**kw):
                assert state_ref is not None and state_ref() is not None
                memory("loop_complete",state_ref())
                result=original_final(*a,**kw)
                memory("finalized",state_ref())
                return result
            ns.update(_init_eprop_state=init,_finalize_eprop=finalize)
        exec(codes[chosen]["grads_batch"],ns)
        return ns["grads_batch"]
    functions={a:bind(a) for a in codes}
    def invoke(**args):
        nonlocal state_ref
        chosen=arm if arm!="R" and qualified(args,arm,allow_cpu) else "R"
        last.clear()
        last.update(active=chosen,scale_preparations=0,steps=0)
        cached.clear()
        state_ref=None
        try:
            return functions[chosen](**args)
        finally:
            cached.clear()
    def state_released():
        return state_ref is None or state_ref() is None
    invoke.last=last
    invoke.state_released=state_released
    return invoke

def static(reference,out):
    base=variants(reference,"R")
    for a in ARMS:
        v=variants(reference,a)
        assert v["grads_batch"]==base["grads_batch"]
        assert (v["_eprop_spike_derivative"]!=base["_eprop_spike_derivative"])==(a=="V")
        assert (v["_step_eprop"]!=base["_step_eprop"])==(a!="R")
        for k,src in v.items():
            compile(src,"<M5c "+a+" "+k+">","exec")
            (out/f"native_{a}_{k}.py").write_text(src,encoding="utf-8")
    print("PASS immutable reference, reversible scoped edits, generated Python compile")
