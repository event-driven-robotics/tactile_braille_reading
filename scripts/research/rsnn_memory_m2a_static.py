"""M2a static verification; no repository imports or numerical execution."""
import ast
from pathlib import Path
import subprocess

BASE="99ee952b299eef1e6d49642a4a6b1a32a3661ee8"
TREE="88f9faf3aa506305b75c457f52c8ca5b3228643d"
ALLOWED={"utils/neuron_models.py","utils/snn.py","scripts/tests/test_rsnn_memory_m2a.py",
         "scripts/research/rsnn_memory_m2a_probe.py","scripts/research/rsnn_memory_m2a_static.py",
         "scripts/research/run_rsnn_memory_m2a_validation.sh","docs/rsnn_memory_m2a_validation.md"}
NEURON_EDITS=[
  [
    "from collections import namedtuple\n",
    "from collections import namedtuple\nfrom contextlib import contextmanager\nfrom contextvars import ContextVar\n"
  ],
  [
    "class recurrent_layer:\n",
    "_DIRECT_HIDDEN_HISTORY = ContextVar(\"rsnn_direct_hidden_history\", default=None)\n\n\n@contextmanager\ndef _direct_hidden_history_scope(layer, input_projection, *, enabled):\n    \"\"\"Private, one-forward recording selection; never persist state on a layer.\"\"\"\n    token = _DIRECT_HIDDEN_HISTORY.set((layer, input_projection) if enabled else None)\n    try:\n        yield\n    finally:\n        _DIRECT_HIDDEN_HISTORY.reset(token)\n\n\ndef _record_direct_hidden_step(history, t, value):\n    \"\"\"Copy an observation, never substitute a history slice for carried state.\"\"\"\n    # copy_ can otherwise broadcast or convert dtype silently.\n    if (value.shape != (history.shape[0], history.shape[2])\n            or value.dtype != history.dtype or value.device != history.device\n            or value.layout != torch.strided or not value.is_contiguous()):\n        raise RuntimeError(\"Unexpected direct hidden history observation layout, shape or dtype\")\n    history[:, t, :].copy_(value)\n\n\nclass recurrent_layer:\n"
  ],
  [
    "        for t in range(nb_steps):",
    "        recording_scope = _DIRECT_HIDDEN_HISTORY.get()\n        direct_history = (\n            recording_scope is not None and recording_scope[0] is self\n            and recording_scope[1] is input_activity and type(self) is recurrent_layer\n            and use_manual_step and not return_syn\n            and type(nb_steps) is int and nb_steps > 0\n            and input_activity.ndim == 3\n            and input_activity.shape == (spikes.shape[0], nb_steps, self.nb_neurons)\n            and spikes.numel() > 0\n            and input_activity.layout == torch.strided and input_activity.is_contiguous()\n            and input_activity.device == spikes.device and input_activity.dtype == spikes.dtype\n            and recurrent_weights.shape == (self.nb_neurons, self.nb_neurons)\n            and recurrent_weights.layout == torch.strided\n            and recurrent_weights.device == spikes.device and recurrent_weights.dtype == spikes.dtype\n            and (refractory_rec is None\n                 or self.ref_per_tensor.shape[0] >= spikes.shape[0]\n                 and self.ref_per_tensor.shape[1] >= spikes.shape[1]))\n        if direct_history:\n            # Standard batch-major storage, as produced by stacking contiguous steps.\n            pre_reset_membrane_history = spikes.new_empty(input_activity.shape)\n            spike_history = spikes.new_empty(input_activity.shape)\n        for t in range(nb_steps):"
  ],
  [
    "            pre_reset_membrane_history.append(membrane_drive)\n            spike_history.append(spikes)\n",
    "            if direct_history:\n                _record_direct_hidden_step(pre_reset_membrane_history, t, membrane_drive)\n                _record_direct_hidden_step(spike_history, t, spikes)\n            else:\n                pre_reset_membrane_history.append(membrane_drive)\n                spike_history.append(spikes)\n"
  ],
  [
    "        # Now we merge the recorded membrane potentials into a single tensor\n        pre_reset_membrane_history = torch.stack(pre_reset_membrane_history, dim=1)\n        spike_history = torch.stack(spike_history, dim=1)\n",
    "        # The direct route filled every timestep; the eager route assembles lists.\n        if not direct_history:\n            pre_reset_membrane_history = torch.stack(pre_reset_membrane_history, dim=1)\n            spike_history = torch.stack(spike_history, dim=1)\n"
  ]
]
SNN_EDITS=[
  [
    "from .neuron_models import quantize_weight\n",
    "from .neuron_models import quantize_weight, _direct_hidden_history_scope\n"
  ],
  [
    "    if return_syn:\n        hidden_spike_history, hidden_pre_reset_membrane_history, hidden_synaptic_history = rec_layer.compute_activity(\n            input_projection, params['data_steps'], params[\"lower_bound\"], rec_weights=recurrent_math_weights, return_syn=return_syn)\n    else:\n        hidden_spike_history, hidden_pre_reset_membrane_history = rec_layer.compute_activity(\n            input_projection, params['data_steps'], params[\"lower_bound\"], rec_weights=recurrent_math_weights, return_syn=return_syn)\n",
    "    # Only the existing private native-training pair of handoffs opts in.\n    # Preserve the actual public recurrent call (including instrumented callers).\n    with _direct_hidden_history_scope(rec_layer, input_projection, enabled=(\n            _eprop_weight_sink is not None and _eprop_input_sink is not None\n            and not params.get(\"debug\", False) and not return_syn\n            and forward_diagnostics is None)):\n        if return_syn:\n            hidden_spike_history, hidden_pre_reset_membrane_history, hidden_synaptic_history = rec_layer.compute_activity(\n                input_projection, params['data_steps'], params[\"lower_bound\"], rec_weights=recurrent_math_weights, return_syn=return_syn)\n        else:\n            hidden_spike_history, hidden_pre_reset_membrane_history = rec_layer.compute_activity(\n                input_projection, params['data_steps'], params[\"lower_bound\"], rec_weights=recurrent_math_weights, return_syn=return_syn)\n"
  ]
]

def git(*a):
    return subprocess.check_output(["git",*a],text=True).strip()

def require(ok,label):
    if not ok:
        raise RuntimeError(label)
    print("PASS",label)

def source(path):
    return subprocess.check_output(["git","show",BASE+":"+path],text=True),Path(path).read_text(encoding="utf-8")

def restore(old,edits,recurrent=False):
    for i,(before,after) in enumerate(edits):
        if recurrent and i>=2:
            idx=old.index("class recurrent_layer:\n")
            prefix,tail=old[:idx],old[idx:]
            require(tail.count(before)==1,f"unique recurrent recording anchor {i}")
            old=prefix+tail.replace(before,after,1)
        else:
            require(old.count(before)==1,f"unique scope/import anchor {i}")
            old=old.replace(before,after,1)
    return old

def main():
    require(git("rev-parse",BASE+"^{tree}")==TREE,"baseline tree")
    require(not git("status","--porcelain","--untracked-files=all"),"clean candidate")
    require(set(git("diff","--name-only",BASE,"HEAD").splitlines())==ALLOWED,"exact file allowlist")
    require(git("hash-object","utils/train_snn.py")=="b65cda49ef117c167b5a78b27a8fe27cd56c934d",
            "M1 native training and S1 eligibility unchanged")
    n0,n1=source("utils/neuron_models.py")
    s0,s1=source("utils/snn.py")
    require(restore(n0,NEURON_EDITS,True)==n1,"exact neuron source except reviewed recording edits")
    require(restore(s0,SNN_EDITS)==s1,"exact snn source except reviewed scope edits")
    def find(nodes,name):
        return next(n for n in nodes if getattr(n,"name",None)==name)
    def same(a,b):
        return ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
    an,bn=ast.parse(n0),ast.parse(n1)
    ac,bc=find(an.body,"recurrent_layer"),find(bn.body,"recurrent_layer")
    af,bf=find(ac.body,"compute_activity"),find(bc.body,"compute_activity")
    require(same(af.args,bf.args),"public recurrent signature unchanged")
    require(same(find(an.body,"_step_manual_recurrent"),find(bn.body,"_step_manual_recurrent")),
            "S2 carried-state transition unchanged")
    oldloop=next(n for n in af.body if isinstance(n,ast.For))
    newloop=next(n for n in bf.body if isinstance(n,ast.For))
    require(same(oldloop.body[0],newloop.body[0]) and same(oldloop.body[-1],newloop.body[-1]),
            "original transition call and carried-state assignment")
    aa,bb=ast.parse(s0),ast.parse(s1)
    ar,br=find(aa.body,"run_snn"),find(bb.body,"run_snn")
    require(same(ar.args,br.args),"public network signature unchanged")
    require(same(find(aa.body,"_step_eprop_readout"),find(bb.body,"_step_eprop_readout")),
            "S2 readout transition unchanged")
    for p in sorted(ALLOWED):
        if p.endswith(".py"):
            compile(Path(p).read_bytes(),p,"exec")
            print("PASS compile",p)
    print("STATIC M2a PASS")
if __name__=="__main__":
    main()
