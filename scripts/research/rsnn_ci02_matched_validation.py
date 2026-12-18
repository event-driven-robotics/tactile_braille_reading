#!/usr/bin/env python3
"""CI02 matched science gate, using immutable RI capture components.

No bypass, benchmark campaign, full regression, or real data.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
from unittest.mock import patch

import rsnn_research_integration_validation as ri

p4, d, ROOT = ri.p4, ri.d, ri.ROOT
BASE = "8625e93571400c11997c74fce067e4779760f0e3"
CANDIDATE = "8afcbecb2b8c11d2c5adff04766dc5dbe2628c6a"
TREES = {BASE: "022b0e09e2c47ba34f37f0233175fdbef4c36f52",
         CANDIDATE: "df66c02f0be13523717cec6405807c4e64ad3512"}
PROBE = "scripts/research/rsnn_ci02_matched_validation.py"
FOCUSED_SHA = "1a3da1de1e582be80cb0759cbe62ebede1a109c3d983b73762af7d850549c752"
require = ri.require


def cases():
    out = {}
    for prefix, mode in (("L", "bptt_linear"), ("E", "bptt_exponential")):
        specs = [
            dict(dtype="float32", lower=0., bits=8, observation="combined"),
            dict(dtype="float64", lower=0., bits=1, soft=True, noise=10.,
                 synapse=True, autapses=True, flags=[True,False,True],
                 samples=11, steps=65, epochs=1),
            dict(dtype="float32", lower=-.5, bits=None, synapse=True),
            dict(dtype="float64", lower=.5, bits=None, soft=True,
                 flags=[False,True,True], observation="combined"),
            dict(dtype="float32", lower=None, bits=8, soft=True, noise=20., autapses=True),
            dict(dtype="float64", lower=None, bits=None, flags=[True,True,False],
                 samples=11, steps=65, epochs=1),
        ]
        for i, spec in enumerate(specs, 1):
            out[prefix+str(i)] = p4.case(mode, metric="expected_accuracy", **spec)
    for name, mode, dtype, bits, soft in (
            ("B1","bellec","float32",1,False), ("F1","frenkel","float64",8,True)):
        out[name] = p4.case(mode,dtype,metric="expected_accuracy", lower=0.,bits=bits,
                            soft=soft,noise=20.,autapses=True,flags=[True,False,True],
                            K=8,input_copies=2,samples=11,steps=65,epochs=1,
                            observation="sample")
    out["B2"] = p4.case("bellec","float64",metric="expected_accuracy",bits=None,soft=True)
    out["F2"] = p4.case("frenkel","float32",metric="expected_accuracy",bits=None,soft=True)
    require(len(out)==16, "Matrix count")
    return out


def fixtures(config, synthetic0):
    x,y = synthetic0(config)
    # Validation has a distinct seed; retain its seeded fixture unchanged.
    if config["lower"] is not None and config["seed"] == 42:
        x[:,0,:] = 0
        if config["lower"] == 0:
            x[:,1,:] = 0
            x[:,1,:2] = 1
        else:
            x[:,0,0] = 1
    return x,y


def masters(config):
    t = p4.torch
    width = 24 * config["input_copies"]
    h = config["hidden"]
    g = t.Generator(device="cpu").manual_seed(config["seed"])
    wi = t.randn((h,width),generator=g,dtype=t.float64)/math.sqrt(width)
    wr = t.randn((h,h),generator=g,dtype=t.float64)*.02/math.sqrt(h)
    wo = t.randn((6,h),generator=g,dtype=t.float64)/math.sqrt(h)
    lower = config["lower"]
    if lower == 0:
        for copy in range(config["input_copies"]):
            s = 24*copy
            wi[0,s:s+2] = -1
            wi[1,s:s+2] = t.tensor([1.,-1.],dtype=t.float64)
            wi[2:5,s:s+2] = 1
        wo[0,2:5] = 1
        wo[1,2:5] = -1
    elif lower is not None:
        require(config["bits"] is None and width==24,"Nonzero boundary fixture")
        wi[:,0] = 0
        wi[0,0],wi[1,0],wi[2,0],wi[3,0] = lower-.5,lower,lower+.5,2.
        wo[0,3],wo[1,3],wo[2,3] = lower-.5,lower,lower+.5
    return [wi,wr,wo]


def make_factory(original, layer_class):
    def make(c, device):
        def recurrent(*args, **kw):
            require(not args and kw["nb_inputs"]==24,"Constructor anchor")
            return layer_class(**dict(kw,nb_inputs=24*c["input_copies"]))
        with patch.object(p4,"recurrent_layer",recurrent),patch.object(p4,"masters",masters):
            return original(c,device)
    return make


def manifest():
    rows = {}
    for name,c in cases().items():
        val = dict(c,samples=7,seed=c["seed"]+1000)
        rows[name] = dict(config=c, train=[p4.sha(x) for x in fixtures(c,p4.synthetic)],
                          validation=[p4.sha(x) for x in fixtures(val,p4.synthetic)],
                          masters=[p4.sha(x.to(getattr(p4.torch,c["dtype"]))) for x in masters(c)])
    return rows


def observed_case(c,device,variant,dest,role):
    torch = p4.torch
    from utils import neuron_models as nm, snn
    native_arm = p4.train_arm
    synthetic0, make0 = p4.synthetic,p4.make_layers
    layer_class = p4.recurrent_layer
    factory = make_factory(make0,layer_class)
    events, math_weights = [], []
    quantize0 = snn.quantize_weight
    phase = ["training"]
    is_manual = c["mode"] in ("bellec","frenkel")
    require((role=="candidate")==hasattr(nm,"_MembraneClampMin"),"Wrong clamp source")
    owner = torch if role=="base" else nm._MembraneClampMin
    attribute = "clamp_min" if role=="base" else "apply"
    operation = getattr(owner,attribute)

    def wrap_layer(original,kind):
        def layer(self,*args,**kw):
            calls=[]
            def clamp(x,bound):
                y=operation(x,bound)
                record=dict(layer=kind,phase=phase[0],bound=float(bound),
                            drive=p4.snap(x,True),output=p4.snap(y,True),gradients=[])
                calls.append(record)
                events.append(record)
                if y.requires_grad:
                    def hook(grad):
                        record["gradients"].append(p4.snap(grad,True))
                    y.register_hook(hook)
                return y
            with patch.object(owner,attribute,side_effect=clamp):
                result=original(self,*args,**kw)
            require(len(calls)==(c["steps"] if c["lower"] is not None else 0),
                    "Unexpected clamp call count")
            if is_manual and kind=="hidden" and c["lower"] is not None:
                expected=torch.stack([torch.tensor(q["drive"]["values"],dtype=getattr(torch,c["dtype"]))
                                      >= q["bound"] for q in calls],dim=1)
                require(torch.equal(expected,self.clamp_rec.detach().cpu()),"Manual gate mismatch")
            return result
        return layer

    def quantize(weight,bits):
        proxy=quantize0(weight,bits)
        math_weights.append(dict(phase=phase[0],bits=bits,
                                 master=p4.snap(weight,True),proxy=p4.snap(proxy,True)))
        return proxy

    def arm(config,dev,data,*,capture):
        evaluate=p4.validation.run_snn
        def evaluation(*a,**kw):
            phase[0]="validation"
            try:
                return evaluate(*a,**kw)
            finally:
                phase[0]="training"
        with ExitStack() as stack:
            stack.enter_context(patch.object(p4.validation,"run_snn",evaluation))
            stack.enter_context(patch.object(snn,"quantize_weight",quantize))
            for cls,kind in ((p4.recurrent_layer,"hidden"),(p4.feedforward_layer,"readout")):
                stack.enter_context(patch.object(cls,"compute_activity",
                                                wrap_layer(cls.compute_activity,kind)))
            return native_arm(config,dev,data,capture=capture)

    with ExitStack() as stack:
        stack.enter_context(patch.object(p4,"synthetic",lambda cfg: fixtures(cfg,synthetic0)))
        stack.enter_context(patch.object(p4,"make_layers",factory))
        # RI installs its width-aware factory for copies>1; substitute only
        # fixture construction, not any historical source or production math.
        stack.enter_context(patch.object(d,"width_aware_factory",lambda:factory))
        stack.enter_context(patch.object(p4,"train_arm",arm))
        row=ri.run_case(c,device,variant,dest)
    counts={}
    for kind in ("hidden","readout"):
        selected=[e for e in events if e["phase"]=="training" and e["layer"]==kind]
        count=dict(calls=len(selected),below=0,equal=0,above=0,equal_nonzero_grad=0)
        for e in selected:
            x=p4.np.asarray(e["drive"]["values"])
            b=e["bound"]
            count["below"]+=int((x<b).sum())
            count["equal"]+=int((x==b).sum())
            count["above"]+=int((x>b).sum())
            for g in e["gradients"]:
                count["equal_nonzero_grad"]+=int(((x==b)&(p4.np.asarray(g["values"])!=0)).sum())
        counts[kind]=count
    row["mathematical_weights"]=math_weights
    row["clamp_events"]=events
    row["witnesses"]=counts
    # Persist raw capture before asserting witnesses, including failures.
    p4.save(dest/"capture.json",row)
    require(row["result"]["updates_expected"]==3,"Update count")
    require(sum(q["phase"]=="training" for q in math_weights)==9,"Training weight capture count")
    require(sum(q["phase"]=="validation" for q in math_weights)==3*c["epochs"]*math.ceil(7/c["batch"]),
            "Validation weight capture count")
    if c["lower"] is None:
        require(not events,"No-clamp case invoked clamp")
    else:
        for kind in ("hidden",) if is_manual else ("hidden","readout"):
            w=counts[kind]
            require(w["calls"]==3*c["steps"],"Training clamp count")
            require(all(w[k]>0 for k in ("below","equal","above")),"Missing branch witness: "+kind)
            if not is_manual:
                require(w["equal_nonzero_grad"]>0,"Missing nonzero equality gradient: "+kind)
        if is_manual:
            require(counts["readout"]["calls"]==0,"Manual readout clamped")
    return row


def worker(args):
    p4.load_modules()
    p4.configure()
    torch=p4.torch
    device=torch.device(args.device)
    if device.type=="cuda":
        require(torch.cuda.is_available(),"CUDA unavailable")
        torch.cuda.set_device(device)
    require(str(torch.__version__)=="2.13.0+cu130","Wrong torch")
    p4.require_exact(manifest(),json.loads(args.manifest.read_text()))
    imports={}
    for name,module in tuple(sys.modules.items()):
        if name=="utils" or name.startswith(("utils.","scripts.","rsnn_")):
            file=getattr(module,"__file__",None)
            if file:
                file=Path(file).resolve()
                require(file.is_relative_to(ROOT),"Cross-export import: "+str(file))
                imports[name]=str(file.relative_to(ROOT))
    state=dict(role=args.role,device=args.device,imports=imports,
               environment=p4.environment(),cases=[],status="FAILED")
    try:
        for name,c in cases().items():
            print(args.role,args.device,name,flush=True)
            dest=args.output/name
            dest.mkdir()
            row=observed_case(c,device,c.get("observation","off"),dest,args.role)
            expected=json.loads(args.manifest.read_text())[name]
            require([row["input_sha256"],row["labels_sha256"]]==expected["train"],"Actual train fixture differs")
            require(row["validation_sha256"]==expected["validation"],"Actual validation fixture differs")
            require([x["sha256"] for x in row["result"]["scientific"]["initial"]]==expected["masters"],
                    "Actual initial masters differ")
            state["cases"].append(name)
        state["environment_end"]=p4.environment()
        p4.require_exact(ri.a.stable_environment(state["environment"]),
                         ri.a.stable_environment(state["environment_end"]))
        state["status"]="COMPLETE"
    except BaseException:
        state["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output/"worker.json",state)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controller(args):
    out=args.output.resolve()
    require(not out.is_relative_to(ROOT),"Evidence outside worktree")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="FAILED",pairs=0,executions=0,updates=0,comparisons={})
    try:
        require(not p4.git("status","--porcelain","--untracked-files=all").strip(),"Dirty checkout")
        require(p4.git("rev-parse","HEAD").strip()==args.expected_head,"Wrong runner head")
        require(sha(args.focused_archive)==FOCUSED_SHA,"Focused archive differs")
        require(set(p4.git("diff","--name-status",CANDIDATE,"HEAD").splitlines())==
                {"A\t"+PROBE,"M\tdocs/rsnn_ci02_clamp_contract.md"},"Unexpected runner delta")
        for rev,tree in TREES.items():
            require(p4.git("rev-parse",rev+"^{tree}").strip()==tree,"Tree differs")
        envdir=Path.home()/".local/share/rsnn-envs/integration-ri-qualified"
        require(Path(sys.executable).absolute()==envdir/".venv/bin/python","Wrong interpreter")
        require({n:sha(envdir/n) for n in ri.HOME_ENV_HASHES}==ri.HOME_ENV_HASHES,"Manifest differs")
        freeze=subprocess.check_output([sys.executable,"-m","pip","freeze","--all"])
        require(freeze==(envdir/"environment.txt").read_bytes(),"Live freeze differs")
        (out/"live_freeze.txt").write_bytes(freeze)
        subprocess.run([sys.executable,"-m","pip","check"],check=True)
        p4.load_modules()
        p4.configure()
        require(str(p4.torch.__version__)=="2.13.0+cu130" and p4.torch.version.cuda=="13.0", "Wrong torch build")
        require(p4.torch.cuda.is_available(),"CUDA required")
        p4.save(out/"fixture_manifest.json",manifest())
        report.update(head=args.expected_head,trees=TREES,focused_sha=FOCUSED_SHA,
                      fixture_manifest_sha=sha(out/"fixture_manifest.json"),
                      probe_sha=sha(Path(__file__)))
        with tempfile.TemporaryDirectory(prefix="ci02_exports_") as tmp:
            roots={role:Path(tmp)/role for role in ("base","candidate")}
            report["verified_blobs"]={role:ri.export(rev,roots[role])
                for role,rev in (("base",BASE),("candidate",CANDIDATE))}
            # All shared historical Python helpers must be byte-identical.
            for path,h in report["verified_blobs"]["base"].items():
                if path.startswith("scripts/research/") and path.endswith(".py"):
                    require(report["verified_blobs"]["candidate"].get(path)==h,
                            "Historical helper differs: "+path)
            for root in roots.values():
                shutil.copyfile(Path(__file__),root/PROBE)
            env=dict(os.environ,PYTHONHASHSEED="0",MPLBACKEND="Agg",
                     OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",PYTHONDONTWRITEBYTECODE="1")
            env.pop("PYTHONPATH",None)
            for device in ("cpu","cuda:0"):
                folder=out/device.replace(":","")
                folder.mkdir()
                for role,root in roots.items():
                    dest=folder/role
                    dest.mkdir()
                    with (dest/"execution.log").open("x") as log:
                        subprocess.run([sys.executable,str(root/PROBE),"--worker",
                            "--role",role,"--device",device,"--output",str(dest),
                            "--manifest",str(out/"fixture_manifest.json")],
                            cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    verified=ri.verify_tree(root,ri.tracked(BASE if role=="base" else CANDIDATE))
                    require(verified==report["verified_blobs"][role],"Export changed")
                    require(sha(root/PROBE)==report["probe_sha"],"Worker probe changed")
                    state=json.loads((dest/"worker.json").read_text())
                    require(state["status"]=="COMPLETE" and state["cases"]==list(cases()),
                            "Incomplete worker")
                    report["executions"]+=16
                    report["updates"]+=48
                for name in cases():
                    left,right=[json.loads((folder/role/name/"capture.json").read_text())
                                for role in roots]
                    ri.exact(left,right)
                    for key in ("clamp_events","witnesses","mathematical_weights"):
                        p4.require_exact(left[key],right[key])
                    # RI scientific comparator omits all component telemetry.
                    # Here require exact same-variant telemetry except wall time.
                    for row in (left,right):
                        metrics=row["result"]["scientific"]["metrics"]
                        row["gradient_metrics"]={k:v for k,v in metrics.items()
                            if k.startswith("gradient_") and k!="gradient_measurement_seconds"}
                    p4.require_exact(left["gradient_metrics"],right["gradient_metrics"])
                    report["comparisons"][device+"/"+name]=left["witnesses"]
                    report["pairs"]+=1
                print(device,"16 exact pairs",flush=True)
        require((report["pairs"],report["executions"],report["updates"])==(32,64,192),
                "Budget differs")
        require(p4.git("rev-parse","HEAD").strip()==args.expected_head and
                not p4.git("status","--porcelain","--untracked-files=all").strip(),"Source changed")
        report["status"]="COMPLETE_READY_FOR_REVIEW"
    except BaseException:
        report["failure"]=traceback.format_exc()
        raise
    finally:
        p4.save(out/"comparison.json",report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--role",choices=("base","candidate"))
    parser.add_argument("--device",choices=("cpu","cuda:0"))
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--expected-head")
    parser.add_argument("--focused-archive",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    if args.worker:
        worker(args)
    else:
        controller(args)


if __name__=="__main__":
    main()
