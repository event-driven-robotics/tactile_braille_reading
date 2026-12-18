"""S2 static-only verifier. No repository imports or numerical execution."""
import ast
import copy
from pathlib import Path
import subprocess

BASE = "3d744700818b87180de984a0be6a34cc0b9c9c57"
TREE = "fb22e17ae9cb3a870499fb766a99c8dac47758d1"
ALLOWED = {"utils/neuron_models.py", "utils/snn.py",
           "scripts/tests/test_rsnn_streaming_s2.py",
           "scripts/research/rsnn_streaming_s2_static.py",
           "scripts/research/run_rsnn_streaming_s2_validation.sh",
           "docs/rsnn_streaming_s2_validation.md"}

def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()

def require(ok,label):
    if not ok:
        raise RuntimeError(label)
    print("PASS",label)

def dump(nodes):
    return [ast.dump(n,include_attributes=False) for n in nodes]

def find(nodes,name):
    return next(n for n in nodes if getattr(n,"name",None)==name)

def source(path):
    old=subprocess.check_output(["git","show",BASE+":"+path],text=True)
    new=Path(path).read_text(encoding="utf-8")
    return ast.parse(old),ast.parse(new)

def main():
    require(git("rev-parse",BASE+"^{tree}")==TREE,"baseline tree")
    require(not git("status","--porcelain","--untracked-files=all"),"clean candidate")
    require(set(git("diff","--name-only",BASE,"HEAD").splitlines())==ALLOWED,"exact file allowlist")
    a,b=source("utils/neuron_models.py")
    old_cls=find(a.body,"recurrent_layer")
    new_cls=find(b.body,"recurrent_layer")
    require(dump([n for n in a.body if n is not old_cls])==
            dump([n for n in b.body if n is not new_cls and getattr(n,"name",None)!="_step_manual_recurrent"]),
            "unrelated neuron definitions, imports, clamp and threshold unchanged")
    old=find(old_cls.body,"compute_activity")
    new=find(new_cls.body,"compute_activity")
    require(dump([n for n in old_cls.body if n is not old])==
            dump([n for n in new_cls.body if n is not new]),
            "recurrent constructor, counter and unrelated methods unchanged")
    require(ast.dump(old.args)==ast.dump(new.args) and dump(old.decorator_list)==dump(new.decorator_list),
            "recurrent public signature")
    i=next(i for i,n in enumerate(old.body) if isinstance(n,ast.For))
    j=next(i for i,n in enumerate(new.body) if isinstance(n,ast.For))
    require(dump(old.body[:i])==dump(new.body[:j-1]),"initialization, topology and collector setup")
    require(dump(old.body[i+1:])==dump(new.body[j+1:]),"history stack, integrity, publication and returns")
    ol,nl=old.body[i],new.body[j]
    require(dump([ol.target,ol.iter])==dump([nl.target,nl.iter]),"chronological hidden loop")
    branch=nl.body[0]
    require(ast.unparse(new.body[j-1])=="use_manual_step = self.eprop and (not torch.is_grad_enabled()) and (not self.linear_decay) and (not self.use_synapse)"
            or ast.dump(new.body[j-1],include_attributes=False)==ast.dump(ast.parse(
            "use_manual_step = self.eprop and not torch.is_grad_enabled() and not self.linear_decay and not self.use_synapse").body[0],include_attributes=False),
            "restricted manual dispatch")
    k=next(i for i,n in enumerate(ol.body) if isinstance(n,ast.With))
    require(dump(ol.body[:k])==dump(branch.orelse),"excluded-route body unchanged")
    require(dump(ol.body[k:])==dump(nl.body[1:]),"shared deferred checks and recording")
    core=copy.deepcopy(ol.body[:k])
    # Original core: projection, synapse branch, leak branch, clamp gate,
    # raw assignment, clamp, threshold draw, subtraction, record,
    # mode branch, refractory mask, masked spike, detach, counter, reset.
    core[0].value.left=ast.Name(id="input_projection_t",ctx=ast.Load())
    core[1:3]=[core[1].orelse[0],core[2].orelse[0]]
    core[9:10]=core[9].body
    helper=find(b.body,"_step_manual_recurrent")
    require(dump(core)==dump(helper.body[1:-1]),"manual core AST (specialized supported branches)")
    require(ast.unparse(branch.body[0].value.func)=="_step_manual_recurrent"
            and ast.unparse(branch.test)=="use_manual_step", "manual call boundary")
    require(ast.unparse(branch.body[0].targets[0])==ast.unparse(helper.body[-1].value),
            "explicit carried values and observations returned in matching order")
    require([a.arg for a in helper.args.args]==["self","input_projection_t","recurrent_weights",
            "post_reset_membrane","spikes","lower_bound","clamp_rec","threshold_rec"],
            "private hidden signature")
    require([ast.unparse(a) for a in branch.body[0].value.args]==["self","input_activity[:, t]",
            "recurrent_weights","post_reset_membrane","spikes","lower_bound","clamp_rec","threshold_rec"],
            "hidden call argument bindings")
    a,b=source("utils/snn.py")
    old,new=find(a.body,"run_snn"),find(b.body,"run_snn")
    require(dump([n for n in a.body if n is not old])==
            dump([n for n in b.body if n is not new and getattr(n,"name",None)!="_step_eprop_readout"]),
            "all unrelated snn definitions unchanged")
    helper=find(b.body,"_step_eprop_readout")
    target=next(n for n in ast.walk(new) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
                and isinstance(n.value.func,ast.Name) and n.value.func.id=="_step_eprop_readout")
    require([ast.unparse(a) for a in target.value.args]==["readout_membrane_state",
            "readout_projection[:, t, :]","beta_out","readout_bias"],"readout call bindings")
    require([a.arg for a in helper.args.args]==["readout_membrane_state","readout_projection_t","beta_out","readout_bias"],
            "readout signature")
    expr=copy.deepcopy(helper.body[-1].value)
    expr.left.right=copy.deepcopy(target.value.args[1])
    target.value=expr
    require(dump([old])==dump([new]),"readout extraction exact; run_snn otherwise unchanged")
    for path in sorted(ALLOWED):
        if path.endswith(".py"):
            compile(Path(path).read_bytes(),path,"exec")
            print("PASS compile",path)
    print("STATIC S2 PASS")

if __name__=="__main__":
    main()
