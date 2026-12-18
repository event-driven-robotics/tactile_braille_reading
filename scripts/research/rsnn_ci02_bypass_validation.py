#!/usr/bin/env python3
"""CI02g.1: test-only bypass dispatch, exact model comparisons, no timing.

Production source remains unchanged. A temporary Python patch is scoped to
each arm and restored even on failure. No performance inference from captures.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
from unittest.mock import patch

import rsnn_ci02_matched_validation as matched
import rsnn_research_integration_validation as ri

p4, ROOT = ri.p4, ri.ROOT
require = ri.require
sha = matched.sha
PREDECESSOR = "796619278e8dba3a695352bc26a31bc37a0dbd67"
TREE = "515424775b9b8890cb9b1644427bae3386e4e331"
RESOURCE_SHA = "bc438a36d525ab317999a6afac6e5b995048eb22cd61c3305cf60bb94d4a8aa2"
PROBE = "scripts/research/rsnn_ci02_bypass_validation.py"
NEURON = "utils/neuron_models.py"
BLOB = "eb69f863221ff937ca9bcbb70b5c350ee37df642"
SELECTED = ("B1", "B2", "F1", "F2", "L4", "E2")
DEVICES = ("cpu", "cuda:0")
ROLES = ("custom", "bypass")


@contextmanager
def dispatch(role):
    """Same outer call for both arms; only the bypass dispatch differs."""
    from utils.neuron_models import _MembraneClampMin
    torch = p4.torch
    original = _MembraneClampMin.apply
    counts = dict(no_grad=0, frozen=0, tracked=0, native=0, custom=0)

    def apply(x, bound):
        reason = ("no_grad" if not torch.is_grad_enabled() else
                  "frozen" if not x.requires_grad else "tracked")
        counts[reason] += 1
        if role == "bypass" and reason != "tracked":
            counts["native"] += 1
            y = torch.clamp_min(x, bound)
        else:
            counts["custom"] += 1
            y = original(x, bound)
        require(y.requires_grad == (reason == "tracked"), "Clamp graph mismatch")
        return y

    with patch.object(_MembraneClampMin, "apply", new=staticmethod(apply)):
        yield counts
    require(_MembraneClampMin.apply == original, "Clamp patch not restored")


def check_dispatch(left, right):
    for key in ("no_grad", "frozen", "tracked"):
        require(left[key] == right[key], "Dispatch reason differs: " + key)
    require(left["native"] == 0 and left["custom"] ==
            sum(left[k] for k in ("no_grad", "frozen", "tracked")), "Control dispatch")
    require(right["native"] == right["no_grad"] + right["frozen"] and
            right["custom"] == right["tracked"], "Bypass dispatch")


def train_pair(device, name, config, folder):
    rows, counts = {}, {}
    for role in ROLES:
        dest = folder / role
        dest.mkdir()
        with dispatch(role) as counter:
            # Both arms have the accepted production class. The historical
            # observer captures the outer dispatch output and its gradient.
            rows[role] = matched.observed_case(
                config, device, config.get("observation", "off"), dest, "candidate")
        counts[role] = dict(counter)
        p4.save(dest / "dispatch.json", counts[role])
    left, right = (rows[r] for r in ROLES)
    ri.exact(left, right)
    for key in ("clamp_events", "mathematical_weights", "witnesses"):
        p4.require_exact(left[key], right[key])
    for row in (left, right):
        metrics = row["result"]["scientific"]["metrics"]
        row["gradient_metrics"] = {k:v for k,v in metrics.items()
                                   if k.startswith("gradient_") and
                                   k != "gradient_measurement_seconds"}
    p4.require_exact(left["gradient_metrics"], right["gradient_metrics"])
    check_dispatch(counts["custom"], counts["bypass"])
    b = counts["bypass"]
    require(b["native"] + b["custom"] == len(right["clamp_events"]),
            "Dispatch count differs from observed clamp calls")
    if config["lower"] is None:
        require(not b["native"] and not b["custom"], "Unclamped dispatch")
    elif config["mode"] in ("bellec", "frenkel"):
        require(b["native"] > 0 and b["custom"] == 0 and b["no_grad"] > 0,
                "Manual native bypass not exercised")
    else:
        require(b["native"] > 0 and b["custom"] > 0 and b["tracked"] > 0,
                "Training/validation dispatch not exercised")
    return dict(exact=True, updates=6, dispatch=counts,
                witnesses=left["witnesses"])


def forward_arm(device, config, context, role):
    torch = p4.torch
    from utils.snn import run_snn
    torch.manual_seed(config["seed"])
    factory = matched.make_factory(p4.make_layers, p4.recurrent_layer)
    # Use the same known suprathreshold fixture in clamped and unclamped
    # direct forwards. Only the actual forward bound changes. This avoids
    # a vacuous mixed-path gradient check when random inputs do not spike.
    fixture_config = dict(config, lower=0.)
    layers, params, init_rng = factory(fixture_config, device)
    params["lower_bound"] = config["lower"]
    weights = p4.weight_list(layers)
    x, labels = matched.fixtures(fixture_config, p4.synthetic)
    x = x.to(device)
    before = p4.rng(device)
    diagnostics = {}
    grad_context = {"no_grad": torch.no_grad, "inference": torch.inference_mode,
                    "frozen": torch.enable_grad, "mixed": torch.enable_grad}[context]
    with dispatch(role) as counts, grad_context():
        out, histories = run_snn(x, layers, params, forward_diagnostics=diagnostics)
        tensors = [out, *histories]
        graph = [t.requires_grad for t in tensors]
        if context == "mixed":
            require(graph[0] and graph[3] and not graph[1] and not graph[2],
                    "Unexpected mixed frozen-hidden graph")
            # Deliberately nonzero incoming membrane gradient, no optimizer.
            loss = out.sum() + histories[2].sum()
            loss.backward()
            require(weights[0].grad is None and weights[1].grad is None and
                    weights[2].grad is not None and
                    bool(torch.any(weights[2].grad != 0)), "Frozen/readout gradient contract")
        else:
            require(not any(graph) and all(w.grad is None for w in weights),
                    "Unexpected inference/frozen graph or gradient")
        row = dict(input=p4.snap(x,True), labels=p4.snap(labels,True),
                   outputs=[p4.snap(t,True) for t in tensors],
                   graph=graph, initialization_rng=init_rng,
                   diagnostics={k:p4.snap(t,True) for k,t in diagnostics.items()},
                   masters=[p4.snap(w,True) for w in weights],
                   gradients=[p4.snap(w.grad,True) for w in weights],
                   layer_records=[{k:p4.snap(getattr(layer,k,None),True) for k in
                                   ("threshold_rec","refractory_rec","clamp_rec","ref_per_tensor")}
                                  for layer in layers],
                   rng_before=before, rng_after=p4.rng(device))
    require(row["rng_before"]==row["rng_after"], "Unexpected global RNG draw")
    return row, dict(counts)


def forward_pair(device, mode, dtype, lower, context, folder):
    flags = ([False,False,True] if context == "mixed" else
             [False,False,False] if context == "frozen" else [True,True,True])
    c = p4.case(mode, dtype, lower=lower, flags=flags, bits=8, noise=0.)
    results, counts = {}, {}
    for role in ROLES:
        results[role],counts[role] = forward_arm(device,c,context,role)
        p4.save(folder/(role+".json"),dict(science=results[role],dispatch=counts[role]))
    p4.require_exact(results["custom"],results["bypass"])
    check_dispatch(counts["custom"],counts["bypass"])
    b=counts["bypass"]
    steps=c["steps"]
    expected = dict(no_grad=0,frozen=0,tracked=0,native=0,custom=0)
    if lower is not None:
        if context in ("no_grad","inference"):
            expected.update(no_grad=2*steps,native=2*steps)
        elif context == "frozen":
            expected.update(frozen=2*steps,native=2*steps)
        else:
            expected.update(frozen=steps,tracked=steps,native=steps,custom=steps)
    require(b==expected, "Wrong direct-forward dispatch: "+repr((b,expected)))
    return dict(exact=True,dispatch=counts,config=c,context=context)


def integrity_pair(device, folder):
    # Invoke unchanged existing guard assertions with real model layers.
    # No pytest suite launch; these functions require no pytest fixtures.
    from scripts.tests.test_rsnn_integrity import (
        test_negative_overflow_cannot_be_hidden_by_clamp,
        test_real_forward_master_dtype_and_binary_nan_guard,
    )
    torch=p4.torch
    results={}
    for role in ROLES:
        rows={}
        for kind in ("ff","rec"):
            torch.manual_seed(42)
            with dispatch(role) as count, torch.no_grad():
                test_negative_overflow_cannot_be_hidden_by_clamp(str(device),kind)
            require(count["no_grad"] > 0, "Overflow guard did not exercise clamp")
            rows["overflow_"+kind]=dict(passed=True,dispatch=dict(count))
        for dtype in (torch.float32,torch.float64):
            for eprop in (False,True):
                torch.manual_seed(42)
                with dispatch(role) as count:
                    test_real_forward_master_dtype_and_binary_nan_guard(str(device),dtype,eprop)
                require(count["no_grad"] > 0, "Finite control did not exercise clamp")
                rows[str(dtype)+"/"+str(eprop)]=dict(passed=True,dispatch=dict(count))
        results[role]=rows
        p4.save(folder/(role+".json"),rows)
    for key in results["custom"]:
        check_dispatch(results["custom"][key]["dispatch"],results["bypass"][key]["dispatch"])
    return dict(passed=6,results=results)


def preflight(args,out):
    require(p4.git("branch","--show-current")=="research/rsnn-ci02-clamp-contract","Wrong branch")
    require(p4.git("rev-parse","HEAD")==args.expected_head,"Wrong head")
    require(not p4.git("status","--porcelain","--untracked-files=all"),"Dirty checkout")
    require(p4.git("rev-parse",PREDECESSOR+"^{tree}")==TREE,"Predecessor tree differs")
    require(p4.git("rev-parse","HEAD:"+NEURON)==BLOB,"Production blob differs")
    require(set(p4.git("diff","--name-status",PREDECESSOR,"HEAD").splitlines())==
            {"A\t"+PROBE,"M\tdocs/rsnn_ci02_clamp_contract.md"},"Unexpected delta")
    require(sha(args.resource_archive)==RESOURCE_SHA,"Accepted resource archive differs")
    envdir=Path.home()/".local/share/rsnn-envs/integration-ri-qualified"
    require(Path(sys.executable).absolute()==envdir/".venv/bin/python" and
            platform.python_version()=="3.11.15","Wrong interpreter")
    require({n:sha(envdir/n) for n in ri.HOME_ENV_HASHES}==ri.HOME_ENV_HASHES,"Manifest differs")
    freeze=subprocess.check_output([sys.executable,"-m","pip","freeze","--all"])
    (out/"live_freeze.txt").write_bytes(freeze)
    require(freeze==(envdir/"environment.txt").read_bytes(),"Live freeze differs")
    with (out/"pip_check.txt").open("x") as f:
        subprocess.run([sys.executable,"-m","pip","check"],stdout=f,stderr=subprocess.STDOUT,check=True)
    with (out/"native_control.log").open("x") as f:
        subprocess.run([sys.executable,".github/scripts/check_clamp_boundary.py",
                        "--version","2.13.0","--require-accepted"],cwd=ROOT,
                       stdout=f,stderr=subprocess.STDOUT,check=True)
    p4.load_modules()
    p4.configure()
    torch=p4.torch
    require(str(torch.__version__)=="2.13.0+cu130" and torch.version.cuda=="13.0"
            and torch.cuda.is_available(),"Qualified CPU/CUDA environment required")
    imports={}
    for name,module in tuple(sys.modules.items()):
        if name=="utils" or name.startswith(("utils.","scripts.","rsnn_")):
            file=getattr(module,"__file__",None)
            if file:
                file=Path(file).resolve()
                require(file.is_relative_to(ROOT),"Cross-checkout import: "+str(file))
                imports[name]=str(file.relative_to(ROOT))
    return dict(head=args.expected_head,tree=p4.git("rev-parse","HEAD^{tree}"),
                production_blob=BLOB,resource_sha=RESOURCE_SHA,probe_sha=sha(Path(__file__)),
                environment=p4.environment(),imports=imports,manifest_hashes=ri.HOME_ENV_HASHES)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-head",required=True)
    parser.add_argument("--resource-archive",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    out=args.output.resolve()
    require(not out.is_relative_to(ROOT),"Evidence outside worktree")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="FAILED",training={},forward={},integrity={},
                budget=dict(training_pairs=12,training_executions=24,updates=72,
                            direct_forward_pairs=64,integrity_pairs=12))
    def save():
        p4.save(out/"report.json",report)
    try:
        report["provenance"]=preflight(args,out)
        save()
        configs=matched.cases()
        for dev in DEVICES:
            device=p4.torch.device(dev)
            if device.type=="cuda":
                p4.torch.cuda.set_device(device)
            folder=out/dev.replace(":","")
            folder.mkdir()
            for name in SELECTED:
                print(dev,"training",name,flush=True)
                dest=folder/("train_"+name)
                dest.mkdir()
                report["training"][dev+"/"+name]=train_pair(device,name,configs[name],dest)
                save()
            for mode in ("bptt_linear","bptt_exponential"):
                for dtype in ("float32","float64"):
                    for lower in (None,0.):
                        for context in ("no_grad","inference","frozen","mixed"):
                            name="_".join((mode,dtype,str(lower),context))
                            dest=folder/name
                            dest.mkdir()
                            report["forward"][dev+"/"+name]=forward_pair(
                                device,mode,dtype,lower,context,dest)
                            save()
            dest=folder/"integrity"
            dest.mkdir()
            report["integrity"][dev]=integrity_pair(device,dest)
            save()
        require(len(report["training"])==12 and
                sum(r["updates"] for r in report["training"].values())==72 and
                len(report["forward"])==64 and
                sum(r["passed"] for r in report["integrity"].values())==12,"Budget differs")
        report["environment_end"]=p4.environment()
        p4.require_exact(ri.a.stable_environment(report["provenance"]["environment"]),
                         ri.a.stable_environment(report["environment_end"]))
        require(p4.git("rev-parse","HEAD")==args.expected_head and
                not p4.git("status","--porcelain","--untracked-files=all"),"Source changed")
        report["status"]="COMPLETE_READY_FOR_REVIEW"
    except BaseException:
        report["failure"]=traceback.format_exc()
        raise
    finally:
        save()
        print("BYPASS STATUS:",report["status"],flush=True)


if __name__=="__main__":
    main()
