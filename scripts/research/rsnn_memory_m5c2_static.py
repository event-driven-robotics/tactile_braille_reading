"""Exact reversible production delta and historical reconstruction adapter."""
import ast
import hashlib
from pathlib import Path

BASE="7108add8c4bdce38576901e1c88d0858371c3dce"
TREE="4a04246eeffd7e7f866dc83bb1dfd8a14fc65799"
BASE_BLOB="77291cea62f5529f720bc767f6ec2428217d67c7"
PRODUCTION="utils/train_snn.py"
EDITS=[["        self.one_hot_targets_cast = one_hot_targets_cast\n","        self.one_hot_targets_cast = one_hot_targets_cast\n        self.reuse_clamp_result = False\n"],["def _step_eprop(state, t,","def _can_reuse_eprop_clamp_result(expanded_input_history, readout_probability_history,\n                                  one_hot_targets, hidden_pre_reset_membrane_history,\n                                  hidden_spike_history, input_math_weights,\n                                  recurrent_math_weights, readout_math_weights,\n                                  gradient_targets, refractory_mask, clamp_gate,\n                                  realized_threshold, params):\n    \"\"\"Qualify ordinary CUDA manual eligibility once, without changing validation.\"\"\"\n    if clamp_gate is None or type(params) is not dict or type(gradient_targets) is not tuple:\n        return False\n    if torch.is_grad_enabled() or torch.is_inference_mode_enabled():\n        return False\n    if torch.is_autocast_enabled(\"cpu\") or torch.is_autocast_enabled(\"cuda\"):\n        return False\n    # Foreign dispatch modes can override even ordinary Tensor arithmetic.\n    # If the installed torch does not expose these checks, keep the old route.\n    function_mode = getattr(torch.overrides, \"_is_torch_function_mode_enabled\", None)\n    dispatch_mode = getattr(getattr(torch.utils, \"_python_dispatch\", None),\n                            \"is_in_torch_dispatch_mode\", None)\n    if function_mode is None or dispatch_mode is None or function_mode() or dispatch_mode():\n        return False\n    ordinary = (torch.Tensor, torch.nn.Parameter)\n    x = expanded_input_history\n    if type(x) not in ordinary or x.ndim != 3 or min(x.shape) <= 0:\n        return False\n    if x.device.type != \"cuda\" or x.dtype not in (torch.float32, torch.float64):\n        return False\n    T, B, I = x.shape\n    z, p = hidden_spike_history, readout_probability_history\n    if type(z) not in ordinary or type(p) not in ordinary or z.ndim != 3 or p.ndim != 3:\n        return False\n    H, C = z.shape[-1], p.shape[-1]\n    if min(H, C) <= 0 or len(gradient_targets) != 3:\n        return False\n\n    def matches(v, shape, dtype=None):\n        return (type(v) in ordinary and tuple(v.shape) == shape\n                and v.device == x.device and v.layout == torch.strided\n                and (dtype is None or v.dtype == dtype)\n                and not v.is_conj() and not v.is_neg() and not torch.is_inference(v))\n\n    histories = ((x, (T, B, I)), (z, (T, B, H)), (p, (T, B, C)),\n                 (hidden_pre_reset_membrane_history, (T, B, H)))\n    matrices = ((input_math_weights, (H, I)), (recurrent_math_weights, (H, H)),\n                (readout_math_weights, (C, H)))\n    if not all(matches(v, shape, x.dtype) for v, shape in (*histories, *matrices)):\n        return False\n    if not matches(one_hot_targets, (B, C)):\n        return False\n    if not matches(clamp_gate, (T, B, H), torch.bool):\n        return False\n    if refractory_mask is not None and not matches(refractory_mask, (T, B, H), torch.bool):\n        return False\n    if realized_threshold is not None and not matches(realized_threshold, (T,), x.dtype):\n        return False\n    for v, (_, shape) in zip(gradient_targets, matrices):\n        if not matches(v, shape, x.dtype) or not v.is_leaf:\n            return False\n        if v.grad is not None and not matches(v.grad, shape, x.dtype):\n            return False\n    return True\n\n\ndef _step_eprop(state, t,"],["                    state_derivative_traces[family_index] = state_derivative_traces[family_index] * clamp_gate[t].unsqueeze(-1)","                    if state.reuse_clamp_result:\n                        # Only the fresh multiply/add result is private and writable.\n                        state_derivative_traces[family_index].mul_(clamp_gate[t].unsqueeze(-1))\n                    else:\n                        state_derivative_traces[family_index] = state_derivative_traces[family_index] * clamp_gate[t].unsqueeze(-1)"],["                              use_factorized_traces)\n    for t in range(T):\n        _step_eprop","                              use_factorized_traces)\n    if clamp_gate is not None and any(trainable_families[:2]):\n        state.reuse_clamp_result = _can_reuse_eprop_clamp_result(\n            expanded_input_history, readout_probability_history, one_hot_targets,\n            hidden_pre_reset_membrane_history, hidden_spike_history, input_math_weights,\n            recurrent_math_weights, readout_math_weights, gradient_targets,\n            refractory_mask, clamp_gate, realized_threshold, params)\n    for t in range(T):\n        _step_eprop"]]
ADAPTER_EDITS={"scripts/tests/test_rsnn_memory_m3b.py":[["            source=restore_train(source)","            from scripts.research.rsnn_memory_m5c2_static import restore_if_candidate\n            source=restore_train(restore_if_candidate(source))"]],"scripts/tests/test_rsnn_memory_m4b.py":[["from scripts.research.rsnn_memory_m4b_static import BASE_BLOB,blob,restore_train","from scripts.research.rsnn_memory_m4b_static import BASE_BLOB,blob,restore_train\nfrom scripts.research.rsnn_memory_m5c2_static import restore_if_candidate"],["            restore_train(Path(training.__file__).read_text()))","            restore_train(restore_if_candidate(Path(training.__file__).read_text())))"]]}

def blob(source):
    raw=source.encode("utf-8")
    return hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()

def transform(source, edits=EDITS, reverse=False):
    for before,after in reversed(edits) if reverse else edits:
        if reverse:
            before,after=after,before
        assert source.count(before)==1, before
        source=source.replace(before,after,1)
    return source

def restore_if_candidate(source):
    # Do not change any historical pin. Unrecognized deltas fail the original
    # hash check; this adapter handles only this exact reversible change.
    if "def _can_reuse_eprop_clamp_result(" not in source:
        return source
    restored=transform(source,reverse=True)
    assert blob(restored)==BASE_BLOB and transform(restored)==source
    return restored

def verify(reference):
    original=Path(reference).read_text()
    actual=Path(PRODUCTION).read_text()
    assert blob(original)==BASE_BLOB
    assert transform(original)==actual and restore_if_candidate(actual)==original
    a,b=ast.parse(original),ast.parse(actual)
    old={n.name:n for n in a.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    new={n.name:n for n in b.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    assert new.keys()==old.keys()|{"_can_reuse_eprop_clamp_result"}
    allowed={"_EpropBatchState","_step_eprop","grads_batch"}
    for k,n in old.items():
        if k not in allowed:
            assert ast.dump(n)==ast.dump(new[k]),k
        if isinstance(n,ast.FunctionDef):
            assert ast.dump(n.args)==ast.dump(new[k].args),k
    compile(actual,PRODUCTION,"exec")
    print("PASS exact M5c.2 delta and unchanged public signatures",flush=True)

def reference_namespace(reference=None):
    """Bind the complete original eligibility implementation, not live helpers."""
    from utils import train_snn as training
    source=(Path(reference).read_text() if reference is not None else
            restore_if_candidate(Path(training.__file__).read_text()))
    assert blob(source)==BASE_BLOB
    names={"_EpropBatchState","_init_eprop_state","_step_eprop",
           "_eprop_spike_derivative","_finalize_eprop","grads_batch"}
    nodes=[n for n in ast.parse(source).body
           if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes}==names
    ns=dict(vars(training))
    exec(compile(ast.Module(body=nodes,type_ignores=[]),"<verified M5c.2 R>","exec"),ns)
    assert ns["_step_eprop"] is not training._step_eprop
    assert ns["_EpropBatchState"] is not training._EpropBatchState
    return ns
