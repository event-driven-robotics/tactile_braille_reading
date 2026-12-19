"""M5b research-only source variants; no production dispatch or mutation."""
import ast
import hashlib
from pathlib import Path
import textwrap

import torch

from utils import neuron_models as nm

BASE = "4e9406bb5e17bfab18d62af45373f89a92651385"
BASE_BLOB = "be5c748572667f05556f48416232e8c7a7354b9c"
ARMS = ("R", "S", "A")
RAW_ERROR = "Non-finite pre-clamp, threshold difference or reset state"
SYN_ERROR = "neuron dynamics: non-finite synaptic history"
RAW_NAMES = ("unclamped_membrane_drive", "threshold_relative_membrane", "next_post_reset_membrane")
RAW_EXPR = ("torch.stack([torch.isfinite(t).all() for t in\n"
            "                                                    (unclamped_membrane_drive, threshold_relative_membrane, next_post_reset_membrane)]).all()")
RAW_AND = "_m5b_and(" + ", ".join("torch.isfinite("+k+").all()" for k in RAW_NAMES) + ")"
SYN_EXPR = "torch.isfinite(synaptic_drive).all()"
RAW_APPEND = "integrity_flags.append("+RAW_EXPR+")"
SYN_APPEND = "synaptic_finite_flags.append("+SYN_EXPR+")"
RAW_STACK = "torch.stack(integrity_flags).all()"
SYN_STACK = "torch.stack(synaptic_finite_flags).all()"
RAW_WRITE = "integrity_flags[t].copy_("+RAW_EXPR+")"
SYN_WRITE = "synaptic_finite_flags[t].copy_("+SYN_EXPR+")"
RAW_AGG = "integrity_flags.append("+RAW_AND+")"
RAW_BUFFER = "integrity_flags.all()"
SYN_BUFFER = "synaptic_finite_flags.all()"
ALLOC = ('integrity_flags = torch.empty((nb_steps,), device=spikes.device, dtype=torch.bool)',
         'synaptic_finite_flags = torch.empty((nb_steps,), device=spikes.device, dtype=torch.bool)')


def blob(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()


def both(a,b,c):
    # All three finite reductions have been evaluated, unconditionally and in
    # their original order, before either conjunction executes.
    return torch.logical_and(torch.logical_and(a,b),c)


def source(reference):
    raw = Path(reference).read_bytes()
    assert blob(raw) == BASE_BLOB
    assert raw == Path(nm.__file__).read_bytes()
    return raw.decode("utf-8")


def method(reference):
    src = source(reference)
    cls = next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef)
               and n.name == "recurrent_layer")
    node = next(n for n in cls.body if isinstance(n,ast.FunctionDef)
                and n.name == "compute_activity")
    assert not node.decorator_list
    return "".join(src.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


def replace_once(s,a,b):
    assert s.count(a) == 1, a
    return s.replace(a,b,1)


def native_source(reference,arm):
    """Exact reversible candidate edits only in the recurrent method."""
    assert arm in ARMS
    original = method(reference)
    if arm == "R":
        return original
    anchor = "        if direct_history:\n            # Standard batch-major storage"
    active = ("        _m5b_active = (direct_history and type(input_activity) is torch.Tensor\n"
              "                        and input_activity.dtype in (torch.float32, torch.float64)\n"
              "                        and (input_activity.device.type == 'cuda'\n"
              "                             or (_m5b_allow_cpu and input_activity.device.type == 'cpu')))\n")
    if arm == "S":
        active += "        if _m5b_active:\n" + "".join("            "+v+"\n" for v in ALLOC)
    raw = "                "+RAW_APPEND
    syn = "                    "+SYN_APPEND
    candidate_raw = RAW_WRITE if arm == "S" else RAW_AGG
    edits = [(anchor,active+anchor),
             (raw,"                if _m5b_active:\n                    "+candidate_raw+
                  "\n                else:\n                    "+RAW_APPEND)]
    if arm == "S":
        edits.extend([
            (syn,"                    if _m5b_active:\n                        "+SYN_WRITE+
                 "\n                    else:\n                        "+SYN_APPEND),
            ("        if not bool("+RAW_STACK+"):",
             "        if not bool("+RAW_BUFFER+" if _m5b_active else "+RAW_STACK+"):"),
            ("        elif not bool("+SYN_STACK+"):",
             "        elif not bool("+SYN_BUFFER+" if _m5b_active else "+SYN_STACK+"):"),
        ])
    changed = original
    for a,b in edits:
        changed = replace_once(changed,a,b)
    restored = changed
    for a,b in reversed(edits):
        restored = replace_once(restored,b,a)
    assert restored == original
    compile(textwrap.dedent(changed),"<M5b native "+arm+">","exec")
    return changed


def native_code(reference,arm,observe=False):
    changed = native_source(reference,arm)
    if observe:
        # Correctness-only observations, no changes to candidate arithmetic.
        # The clean original R has no candidate activation.
        active = "False" if arm == "R" else "_m5b_active"
        inserts = [
            ("        if direct_history:\n            # Standard batch-major storage",
             "        _m5b_observe('activation', self, "+active+", direct_history)\n"),
            ("        if not bool(",
             "        _m5b_observe('raw_entry', self, integrity_flags, synaptic_finite_flags)\n"),
            ("        if synaptic_history is not None:\n            finite_tensors",
             "        _m5b_observe('raw_accepted', self)\n"),
            ("        # Boolean suppression mask [B,T,N]",
             "        _m5b_observe('checks_accepted', self)\n"),
            ("        # Manual e-prop only, with a lower bound:",
             "        _m5b_observe('refractory_published', self)\n"),
            ("        # Threshold history is available for e-prop or extended recordings.",
             "        _m5b_observe('clamp_published', self)\n"),
            ("        if return_syn:\n            return spike_history",
             "        _m5b_observe('threshold_published', self)\n"),
        ]
        before = changed
        for anchor,line in inserts:
            # Raw final check anchor is unique in this recurrent function.
            changed = replace_once(changed,anchor,line+anchor)
        assert "".join(l for l in changed.splitlines(keepends=True)
                       if not l.lstrip().startswith("_m5b_observe(")) == before

        class Strip(ast.NodeTransformer):
            def visit_Expr(self,node):
                v=node.value
                if isinstance(v,ast.Call) and isinstance(v.func,ast.Name) and v.func.id=="_m5b_observe":
                    return None
                return self.generic_visit(node)

        assert ast.dump(Strip().visit(ast.parse(textwrap.dedent(changed)))) == ast.dump(ast.parse(textwrap.dedent(before)))
    return compile(textwrap.dedent(changed),"<M5b native "+arm+">","exec")


def native_function(code,*,allow_cpu=False,observe=None,overrides=None):
    ns = dict(vars(nm),_m5b_allow_cpu=allow_cpu,_m5b_and=both,
              _m5b_observe=observe)
    if overrides:
        ns.update(overrides)
    exec(code,ns)
    return ns["compute_activity"]


def local_source(arm, protocol):
    """Use exactly the same predicate/recording expressions as native edits.

    The synthetic bank is not a neuron recurrence. No per-step observer call
    in the lightweight or allocation-only loop. Setup and final decisions are
    included in the measured call.
    """
    assert arm in ARMS and protocol in ("test","memory","lightweight","profile")
    raw = {"R":RAW_APPEND,"S":RAW_WRITE,"A":RAW_AGG}[arm]
    syn = SYN_WRITE if arm == "S" else SYN_APPEND
    setup = ALLOC if arm == "S" else ("integrity_flags = []","synaptic_finite_flags = []")
    raw_final = RAW_BUFFER if arm == "S" else RAW_STACK
    syn_final = SYN_BUFFER if arm == "S" else SYN_STACK
    lines = ["def run(bank, nb_steps, observer=None):",
             "    spikes = bank[0][0]"]
    lines += ["    "+v for v in setup]
    lines += ["    for t in range(nb_steps):",
              "        unclamped_membrane_drive, threshold_relative_membrane, next_post_reset_membrane, synaptic_drive = bank[t % len(bank)]"]
    if protocol == "profile":
        lines += ["        observer.begin(t)"]
    lines += ["        with torch.no_grad():","            "+raw]
    if protocol == "profile":
        lines += ["        observer.synaptic(t)"]
    lines += ["        with torch.no_grad():","            "+syn]
    if protocol == "profile":
        lines += ["        observer.end(t)"]
    if protocol in ("test","memory"):
        lines += ["    observer('filled', integrity_flags, synaptic_finite_flags)"]
    lines += ["    if not bool("+raw_final+"):",
              "        raise FloatingPointError("+repr(RAW_ERROR)+")"]
    if protocol in ("test","memory"):
        lines += ["    observer('raw_accepted')"]
    lines += ["    if not bool("+syn_final+"):",
              "        raise FloatingPointError("+repr(SYN_ERROR)+")"]
    if protocol in ("test","memory"):
        lines += ["    observer('synaptic_accepted')"]
    lines += ["    return None"]
    return "\n".join(lines)+"\n"


def local_function(arm,protocol,torch_namespace=torch):
    ns = dict(torch=torch_namespace,_m5b_and=both)
    exec(compile(local_source(arm,protocol),"<M5b isolated "+arm+">","exec"),ns)
    return ns["run"]


def flags_list(v):
    # Used only outside timed/profiling regions in the correctness harness.
    if v is None:
        return None
    t = v if isinstance(v,torch.Tensor) else torch.stack(v)
    return t.detach().cpu().tolist()


def static(reference):
    original = method(reference)
    for statement in (RAW_APPEND,SYN_APPEND,RAW_STACK,SYN_STACK):
        assert original.count(statement) == 1, statement
    for arm in ARMS:
        for observe in (False,True):
            native_code(reference,arm,observe)
        for protocol in ("test","memory","lightweight","profile"):
            src = local_source(arm,protocol)
            tree = ast.parse(src)
            calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call)]
            # R/S use a list comprehension over exactly three named operands;
            # A has three explicit raw calls. Synaptic call is independent.
            assert len([n for n in calls if isinstance(n.func,ast.Attribute)
                        and n.func.attr=="isfinite"]) == (4 if arm=="A" else 2)
            assert all(not isinstance(n,ast.BoolOp) for n in ast.walk(tree))
            assert all(not (isinstance(n.func,ast.Attribute) and n.func.attr=="item") for n in calls)
            assert len([n for n in calls if isinstance(n.func,ast.Name)
                        and n.func.id=="bool"]) == 2
            if protocol == "lightweight":
                assert not any(isinstance(n.func,ast.Name) and n.func.id=="observer"
                               or isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name)
                               and n.func.value.id=="observer" for n in calls)
            compile(src,"<M5b static>","exec")
        print("PASS pinned native reversible source and isolated AST/compile",arm)
