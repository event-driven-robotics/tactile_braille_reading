"""P6a immutable extraction and finite primitive inventory (stdlib only)."""
import ast
import hashlib
import itertools
import linecache

BASE = "257e03baa5953c5cbda8f04c9bb2071ac6a1b880"
TREE = "6dc90949a8553db62a711cc81d950a12c0f320f1"
SOURCE = "77291cea62f5529f720bc767f6ec2428217d67c7"
ARMS = ("R", "X", "D", "I")
PROCESSES = tuple(itertools.product(("cpu", "cuda"), ("float32", "float64")))
GEOMETRIES = (("singleton", 1, 1), ("dense", 3, 5), ("native_stride", 3, 5))
NOMINALS = (0.7, 1.0)
REPS = ("scalar", "tensor")
SURFACES = ("leaf", "bellec_none", "bellec_mask", "frenkel_none", "frenkel_mask")
BANK_SIZE = 48
FAULTS = ("nominal_zero", "nominal_negative", "nominal_inf", "nominal_nan",
          "gamma_missing", "gamma_bad", "mask_dtype", "mask_shape")
EAGER_FAULTS = ("threshold_shape", "voltage_type", "nominal_type")
ANCHOR = """    triangular_support = torch.clamp(
        1.0 - torch.abs((voltage - (nominal_threshold if realized_threshold is None else realized_threshold)) / nominal_threshold),
        min=0.0,
    )
"""
SELECT = "(nominal_threshold if realized_threshold is None else realized_threshold)"
REPLACEMENT = """    triangular_support = _p6a_leaf(voltage, nominal_threshold,
                                    nominal_threshold if realized_threshold is None else realized_threshold)
"""


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources(raw):
    require(hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == SOURCE,
            "immutable train_snn blob mismatch")
    text = raw.decode("utf-8")
    module = ast.parse(text)
    nodes = [n for n in module.body if isinstance(n, ast.FunctionDef)
             and n.name == "_eprop_spike_derivative"]
    require(len(nodes) == 1, "surrogate source ambiguity")
    n = nodes[0]
    original = "".join(text.splitlines(keepends=True)[n.lineno - 1:n.end_lineno])
    require(original.count(ANCHOR) == 1 and ANCHOR.count(SELECT) == 1, "anchor mismatch")
    wrapper = original.replace(ANCHOR, REPLACEMENT, 1)
    require(wrapper.count(REPLACEMENT) == 1 and wrapper.replace(REPLACEMENT, ANCHOR, 1) == original,
            "wrapper reversal failed")
    ref_leaf = ("def leaf(voltage, nominal_threshold, realized_threshold):\n"
                + ANCHOR.replace("    triangular_support = ", "    return ", 1))
    leaf = ref_leaf.replace(SELECT, "realized_threshold", 1)
    require(leaf.replace("(voltage - realized_threshold)", "(voltage - " + SELECT + ")", 1)
            == ref_leaf, "leaf reversal failed")
    assignment = [n for n in module.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "BELLEC_PSEUDO_DERIVATIVE_DAMPENING"
                          for t in n.targets)]
    require(len(assignment) == 1 and ast.literal_eval(assignment[0].value) == 0.3,
            "Bellec constant identity mismatch")
    return {"reference_wrapper": original, "candidate_wrapper": wrapper,
            "reference_leaf": ref_leaf, "candidate_leaf": leaf}


def groups():
    return tuple(itertools.product(GEOMETRIES, NOMINALS, REPS))


def cases(group, arm):
    (name, b, h), nominal, rep = group
    kinds = ("nominal",) if rep == "scalar" else ("positive", "negative")
    count = (BANK_SIZE + b*h - 1)//(b*h)
    for kind, chunk, surface in itertools.product(kinds, range(count), SURFACES):
        yield (kind, chunk, surface)
    if (name, nominal, rep) == ("dense", 0.7, "scalar"):
        for fault in FAULTS:
            yield ("fault", -1, fault)
        if arm in ("R", "X"):
            for fault in EAGER_FAULTS:
                yield ("fault", -1, fault)


def key(group, arm, case):
    return [group[0][0], group[1], group[2], arm, *case]


def inventory():
    return [key(g, a, c) for g in groups() for a in ARMS for c in cases(g, a)]


def static(out, raw):
    src = sources(raw)
    for name, value in src.items():
        compile(value, name + ".py", "exec")  # Python syntax only, never torch.compile
        (out / (name + ".py")).write_text(value, encoding="utf-8")
    keys = inventory()
    require(len(groups()) == 12 and len(keys) == 6758
            and len({tuple(k) for k in keys}) == len(keys), "inventory identity mismatch")
    return keys


def functions(src, torch, np, compiled_leaf=None, tag=""):
    """Build fresh isolated code objects, never replace production functions."""
    common = dict(__name__=__name__, torch=torch, np=np, BELLEC_PSEUDO_DERIVATIVE_DAMPENING=0.3)
    def build(name, namespace, symbol):
        code = src[name]
        filename = "<p6a:" + name + ":" + tag + ">"
        linecache.cache[filename] = (len(code), None, code.splitlines(keepends=True), filename)
        exec(compile(code, filename, "exec"), namespace)
        return namespace[symbol]
    if compiled_leaf is None:
        return (build("reference_leaf", dict(common), "leaf"),
                build("candidate_leaf", dict(common), "leaf"))
    return build("candidate_wrapper", dict(common, _p6a_leaf=compiled_leaf),
                 "_eprop_spike_derivative")
