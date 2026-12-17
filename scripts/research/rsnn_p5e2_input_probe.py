#!/usr/bin/env python3
"""P5e.2 exact-first multi-copy replay and bounded two-update memory diagnostic."""
import argparse
from contextlib import ExitStack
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
import weakref

import rsnn_p4_reference_probe as p4
import rsnn_p5a_refractory_probe as a

ROOT=p4.ROOT
BASE="561d20152d68a46ae85e99b5d68f5609c5263c3e"
PREDECESSOR="b9f5068dbe5c80b2faf5978c58590e772ede63f4"
CANDIDATE="bf71ca9397a97c00e30552bf85658324b04344da"
PINS={"r1":p4.PIN,"p5e1":PREDECESSOR,"candidate":CANDIDATE}
PRODUCTION=("utils/neuron_models.py","utils/snn.py","utils/train_snn.py")
HELPERS=(a.PROBE,"scripts/research/rsnn_p4_reference_probe.py")
PROBE="scripts/research/rsnn_p5e2_input_probe.py"
RUNNER="scripts/research/run_rsnn_p5e2_input_validation.sh"
TEST="scripts/tests/test_rsnn_p5e2_input_reuse.py"
TARGETED=52


def hashes(root,paths):
    return {p:p4.file_hash(root/p) for p in paths}


def source():
    if p4.git("branch","--show-current")!="research/rsnn-performance":
        raise RuntimeError("Wrong branch")
    if p4.git("status","--porcelain","--untracked-files=all"):
        raise RuntimeError("Clean checkout required")
    changed=p4.git("diff","--name-only",CANDIDATE,"HEAD").splitlines()
    if any(p not in (TEST,PROBE,RUNNER) and not (p.endswith(".md") and
           (p.startswith("docs/") or "/" not in p)) for p in changed):
        raise RuntimeError("Unexpected change from P5e.2 pin: "+str(changed))
    if p4.git("diff","--name-only",BASE,"HEAD","--",*HELPERS):
        raise RuntimeError("Accepted measurement helpers changed")
    if set(p4.git("diff","--name-only",PREDECESSOR,CANDIDATE,"--","utils","poetry.lock").splitlines())!={"utils/snn.py","utils/train_snn.py"}:
        raise RuntimeError("Unexpected production or dependency delta")
    return dict(head=p4.git("rev-parse","HEAD"),pins=PINS,
                production_sha256=hashes(ROOT,PRODUCTION),
                helper_sha256=hashes(ROOT,HELPERS),
                harness_sha256=hashes(ROOT,(PROBE,RUNNER,TEST)),
                lock_sha256=p4.file_hash(ROOT/"poetry.lock"))


def cases():
    common=dict(samples=11,steps=65,epochs=1,extended=False)
    return {
        "bellec_c1":p4.case("bellec",bits=None,soft=True,**common),
        "bellec_c2":p4.case("bellec","float64",input_copies=2,autapses=True,
                             noise=10.,lower=-.5,K=8,flags=[True,False,True],**common),
        "bellec_c4":p4.case("bellec",input_copies=4,bits=1,flags=[True,True,False],
                             **dict(common,extended=True)),
        "bellec_c8":p4.case("bellec","float64",input_copies=8,bits=64,
                             flags=[False,True,True],**common),
        "frenkel_c1":p4.case("frenkel","float64",bits=8,**common),
        "frenkel_c2":p4.case("frenkel",input_copies=2,soft=True,bits=None,**common),
        "frenkel_c4":p4.case("frenkel","float64",input_copies=4,autapses=True,
                              noise=10.,lower=-.5,K=8,flags=[True,False,True],
                              **dict(common,extended=True)),
        "frenkel_c8":p4.case("frenkel",input_copies=8,bits=1,
                              flags=[False,False,True],**common),
        "bptt_exp_c2":p4.case("bptt_exponential",input_copies=2,**common),
        "bptt_linear_c4":p4.case("bptt_linear","float64",input_copies=4,
                                  synapse=True,bits=1,soft=True,lower=-.5,**common),
    }


def width_aware_factory():
    """Adapt only fixture construction, not immutable P4 or production source."""
    original=p4.make_layers
    layer_class=p4.recurrent_layer

    def make(c,device):
        width=24*c["input_copies"]
        if width==24:
            return original(c,device)

        def recurrent(*args,**kwargs):
            if args or kwargs.get("nb_inputs")!=24:
                raise RuntimeError("P4 constructor anchor changed")
            return layer_class(**dict(kwargs,nb_inputs=width))

        def masters(config):
            g=p4.torch.Generator(device="cpu").manual_seed(config["seed"])
            h=config["hidden"]
            t=p4.torch
            return [t.randn((h,width),generator=g,dtype=t.float64)/math.sqrt(width),
                    t.randn((h,h),generator=g,dtype=t.float64)*.02/math.sqrt(h),
                    t.randn((6,h),generator=g,dtype=t.float64)/math.sqrt(h)]

        # The class is restored before P4 installs its native capture hooks.
        with patch.object(p4,"recurrent_layer",recurrent),patch.object(p4,"masters",masters):
            layers,p,initial=original(c,device)
        if tuple(layers[0].ff_weights.shape)!=(c["hidden"],width):
            raise AssertionError("Wrong widened input matrix")
        return layers,p,initial

    return make


def allocator(device):
    cuda=p4.torch.cuda
    p4.sync(device)
    return dict(allocated=cuda.memory_allocated(device),
                reserved=cuda.memory_reserved(device),
                peak_allocated=cuda.max_memory_allocated(device),
                peak_reserved=cuda.max_memory_reserved(device))


def pilot(c,device,data,role,row):
    """Native two-batch capture; disjoint allocator scopes, metadata only."""
    from utils import snn
    torch=p4.torch
    training=p4.training
    forward0=training.run_snn
    batch0=training.check_batch
    manual0=training.grads_batch
    step0=torch.optim.Adamax.step
    expand0=snn.expand_input_copies
    training_expand0=getattr(training,"expand_input_copies",None)
    events=[]
    row["batches"]=events
    refs=[]
    current=None
    scope=None
    prefix={}
    gaps=[]
    row["gaps"]=gaps

    def begin(name,dest):
        nonlocal scope
        if scope is not None:
            raise AssertionError("Overlapping memory scopes")
        p4.sync(device)
        torch.cuda.reset_peak_memory_stats(device)
        record=dict(name=name,entry=allocator(device))
        dest.append(record)
        scope=record

    def end(expected,endpoint=None):
        nonlocal scope
        if scope is None or scope["name"]!=expected:
            raise AssertionError("Unexpected phase boundary: "+expected)
        scope["exit"]=allocator(device) if endpoint is None else {
            k:endpoint[k] for k in ("allocated","reserved","peak_allocated","peak_reserved")}
        if any(scope["exit"]["peak_"+k]<scope["entry"][k] for k in ("allocated","reserved")):
            raise AssertionError("Inconsistent peak reset")
        scope=None

    def batch(x,y,*args,**kwargs):
        nonlocal current
        if current is None:
            prefix.update(allocator(device))
        else:
            end("after_optimizer")
        current=dict(index=len(events)+1,size=len(x),phases=[],expansions=[],
                     prior_tiles_live_at_batch_entry=sum(ref() is not None for ref in refs))
        events.append(current)
        begin("batch_preparation",current["phases"])
        return batch0(x,y,*args,**kwargs)

    def expanded(x,count,origin):
        if current is None or scope is None:
            raise AssertionError("Expansion outside native batch")
        before=allocator(device)
        t=(training_expand0 if origin=="manual" else expand0)(x,count)
        after=allocator(device)
        if count!=2 or t.shape[-1]!=48 or t is x:
            raise AssertionError("Unexpected pilot expansion")
        record=dict(origin=origin,before=before,after=after,shape=list(t.shape),
                    stride=list(t.stride()),logical_bytes=t.numel()*t.element_size(),
                    storage_bytes=t.untyped_storage().nbytes(),data_ptr=t.data_ptr())
        current["expansions"].append(record)
        refs.append(weakref.ref(t))
        return t

    def forward(*args,**kwargs):
        end("batch_preparation")
        current["prior_tiles_live_at_forward_entry"]=sum(ref() is not None for ref in refs)
        begin("forward",current["phases"])
        result=forward0(*args,**kwargs)
        current["forward_tile_live_on_return"]=refs[-1]() is not None
        end("forward")
        begin("between_forward_and_manual",current["phases"])
        return result

    def manual(*args,**kwargs):
        end("between_forward_and_manual")
        x=kwargs["x"]
        last=current["expansions"][-1]
        if x.data_ptr()!=last["data_ptr"] or refs[-1]() is None:
            raise AssertionError("Gradient input does not match last expansion")
        current["gradient_input_matches_expansion"]=True
        begin("manual_gradient",current["phases"])
        result=manual0(*args,**kwargs)
        end("manual_gradient")
        begin("post_gradient_through_optimizer",current["phases"])
        return result

    def step(opt,*args,**kwargs):
        current["tiles_live_at_optimizer"]=sum(ref() is not None for ref in refs)
        result=step0(opt,*args,**kwargs)
        end("post_gradient_through_optimizer")
        begin("after_optimizer",gaps)
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(snn,"expand_input_copies",
                                         lambda x,n:expanded(x,n,"forward")))
        if training_expand0 is not None:
            stack.enter_context(patch.object(training,"expand_input_copies",
                                             lambda x,n:expanded(x,n,"manual")))
        stack.enter_context(patch.object(training,"check_batch",batch))
        stack.enter_context(patch.object(training,"run_snn",forward))
        stack.enter_context(patch.object(training,"grads_batch",manual))
        stack.enter_context(patch.object(torch.optim.Adamax,"step",step))
        result=p4.train_arm(c,device,data,capture=True)
    # P4 records this endpoint immediately after native train(), before
    # final scientific snapshots. Its last reset scope is the final gap.
    end("after_optimizer",result["memory_after"])
    result["post_last_reset_memory"]=result.pop("memory_after")
    if len(events)!=2 or len(gaps)!=2 or result["updates_expected"]!=2:
        raise AssertionError("Expected exactly two consecutive native batches")
    if any(b["size"]!=64 for b in events):
        raise AssertionError("Expected two complete B64 batches")
    expected=["forward"] if role=="candidate" else ["forward","manual"]
    for b in events:
        if [r["origin"] for r in b["expansions"]]!=expected:
            raise AssertionError("Unexpected expansion count")
        b["peak_allocated"]=max(s["exit"]["peak_allocated"] for s in b["phases"])
        b["peak_reserved"]=max(s["exit"]["peak_reserved"] for s in b["phases"])
        b["tile_logical_bytes_created"]=sum(r["logical_bytes"] for r in b["expansions"])
    if role=="candidate":
        if any(b["prior_tiles_live_at_forward_entry"] or b["tiles_live_at_optimizer"]
               or not b["forward_tile_live_on_return"] for b in events):
            raise AssertionError("Candidate tile lifetime contract failed")
    row["prefix"]=prefix
    row["instrumented_aggregate_peak"]={
        k:max(prefix[k],*(b[k] for b in events),*(g["exit"][k] for g in gaps))
        for k in ("peak_allocated","peak_reserved")}
    return result


def worker(args):
    p4.load_modules()
    p4.configure()
    device=p4.torch.device(args.device)
    if device.type=="cuda":
        if not p4.torch.cuda.is_available():
            raise RuntimeError("CUDA required; no fallback")
        p4.torch.cuda.set_device(device)
    out=args.output
    state=dict(status="RUNNING",role=args.role,root=str(ROOT),
               environment=p4.environment(),production_sha256=hashes(ROOT,PRODUCTION),
               helper_sha256=hashes(ROOT,HELPERS),probe_sha256=p4.file_hash(Path(__file__)),
               cases={})
    imports={}
    for name,module in tuple(sys.modules.items()):
        if name=="utils" or name.startswith(("utils.","scripts.","rsnn_")):
            file=getattr(module,"__file__",None)
            if file:
                file=Path(file).resolve()
                if not file.is_relative_to(ROOT):
                    raise RuntimeError("Cross-checkout import: "+str(file))
                imports[name]=str(file.relative_to(ROOT))
    if not set(PRODUCTION).issubset(imports.values()):
        raise RuntimeError("Missing production imports")
    state["imports"]=imports
    try:
        if args.stage=="W2":
            fixed=tuple(p4.torch.load(args.fixture,map_location="cpu",weights_only=True))
            if p4.sha(fixed[0])!=p4.INPUT_HASH or p4.sha(fixed[1])!=p4.LABEL_HASH:
                raise RuntimeError("Wrong audited batch")
            rows={"frenkel_c2":p4.case("frenkel",batch=64,samples=128,steps=3700,
                                      epochs=1,input_copies=2,workers=4,extended=False)}
        else:
            fixed=None
            rows=cases()
        with patch.object(p4,"make_layers",width_aware_factory()):
            for name,c in rows.items():
                print(args.stage,args.role,args.device,name,flush=True)
                data=p4.synthetic(c) if fixed is None else fixed
                r=dict(config=c,input_sha256=p4.sha(data[0]),labels_sha256=p4.sha(data[1]))
                try:
                    if args.stage=="W2":
                        r["result"]=pilot(c,device,data,args.role,r)
                    else:
                        r["result"]=p4.train_arm(c,device,data,capture=True)
                        if r["result"]["updates_expected"]!=3:
                            raise AssertionError("Expected three synthetic updates")
                    r["status"]="COMPLETE"
                except BaseException:
                    r["status"]="FAILED"
                    r["error"]=traceback.format_exc()
                    raise
                finally:
                    p4.save(out/(name+".json"),r)
                state["cases"][name]=name+".json"
                p4.save(out/"worker.json",state)
        state["production_sha256_end"]=hashes(ROOT,PRODUCTION)
        state["environment_end"]=p4.environment()
        p4.require_exact(state["production_sha256"],state["production_sha256_end"])
        p4.require_exact(a.stable_environment(state["environment"]),a.stable_environment(state["environment_end"]))
        state["status"]="COMPLETE"
    except BaseException:
        state["status"]="FAILED"
        state["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(out/"worker.json",state)


def export(rev,folder):
    old=a.PIN
    try:
        a.PIN=rev
        return a.extract_reference(folder)
    finally:
        a.PIN=old


def run(args):
    identity=source()
    report=dict(status="RUNNING",source=identity,W1={},W2={})
    p4.save(args.output,report)
    try:
        report["targeted_tests"]=a.junit_counts(args.output.parent/"targeted.xml")
        if report["targeted_tests"]!=dict(tests=TARGETED,failures=0,errors=0,skipped=0):
            raise AssertionError("Incomplete targeted tests")
        p4.load_modules()
        p4.configure()
        if not p4.torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        report["environment"]=p4.environment()
        with tempfile.TemporaryDirectory(prefix="rsnn_p5e2_") as folder:
            tmp=Path(folder)
            roots={k:tmp/k for k in PINS}
            report["verified_blobs"]={k:export(rev,roots[k]) for k,rev in PINS.items()}
            report["exported_production_sha256"]={k:hashes(root,PRODUCTION) for k,root in roots.items()}
            p4.require_exact(identity["production_sha256"],report["exported_production_sha256"]["candidate"])
            for root in roots.values():
                shutil.copyfile(ROOT/PROBE,root/PROBE)
            def launch(role,device,stage,fixture=None):
                root=roots[role]
                out=args.output.parent/stage/device.replace(":","")/role
                out.mkdir(parents=True,exist_ok=False)
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1")
                env.pop("PYTHONPATH",None)
                cmd=[sys.executable,str(root/PROBE),"--worker","--role",role,
                     "--device",device,"--stage",stage,"--output",str(out)]
                if fixture is not None:
                    cmd+=["--fixture",str(fixture)]
                print(stage,device,role,flush=True)
                with (out/"console.log").open("x") as log:
                    subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                state=json.loads((out/"worker.json").read_text())
                if state["status"]!="COMPLETE" or state["root"]!=str(root):
                    raise RuntimeError("Incomplete or wrong worker")
                p4.require_exact(state["production_sha256"],report["exported_production_sha256"][role])
                p4.require_exact(state["helper_sha256"],identity["helper_sha256"])
                p4.require_exact(state["probe_sha256"],identity["harness_sha256"][PROBE])
                p4.require_exact(a.stable_environment(state["environment"]),a.stable_environment(report["environment"]))
                return {k:json.loads((out/v).read_text()) for k,v in state["cases"].items()}
            for device in ("cpu","cuda:0"):
                records={k:launch(k,device,"W1") for k in PINS}
                rows=report["W1"][device]={}
                if any(set(v)!=set(cases()) for v in records.values()):
                    raise AssertionError("W1 matrix incomplete")
                for name in cases():
                    for k in ("r1","p5e1"):
                        a.exact(records[k][name],records["candidate"][name],capture=True)
                    rows[name]=dict(exact=True,config=records["candidate"][name]["config"])
                p4.save(args.output,report)
            data,report["data"]=p4.real_batch(args.trusted_encoded)
            fixture=tmp/"batch.pt"
            p4.torch.save(data,fixture)
            del data
            records={k:launch(k,"cuda:0","W2",fixture)["frenkel_c2"]
                     for k in ("p5e1","candidate")}
            a.exact(records["p5e1"],records["candidate"],capture=True)
            x,y=(records[k] for k in ("p5e1","candidate"))
            summary={k:dict(batches=r["batches"],gaps=r["gaps"],prefix=r["prefix"],
                            instrumented_aggregate_peak=r["instrumented_aggregate_peak"])
                     for k,r in records.items()}
            old=x["instrumented_aggregate_peak"]["peak_allocated"]
            new=y["instrumented_aggregate_peak"]["peak_allocated"]
            report["W2"]["frenkel_c2"]=dict(exact=True,config=x["config"],updates=4,
                    arms=summary,instrumented_aggregate_reduction=1-new/old)
            report["exported_production_sha256_end"]={k:hashes(root,PRODUCTION) for k,root in roots.items()}
            p4.require_exact(report["exported_production_sha256"],report["exported_production_sha256_end"])
        report["source_end"]=source()
        report["environment_end"]=p4.environment()
        p4.require_exact(identity,report["source_end"])
        p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(report["environment_end"]))
        report["status"]="COMPLETE"
        report["disposition"]="MEMORY_DIAGNOSTIC_READY_FOR_REVIEW"
    except BaseException:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-encoded",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--role",choices=tuple(PINS))
    parser.add_argument("--device",choices=("cpu","cuda:0"))
    parser.add_argument("--stage",choices=("W1","W2"))
    parser.add_argument("--fixture",type=Path)
    args=parser.parse_args()
    args.output=args.output.resolve()
    if args.worker:
        worker(args)
    elif args.trusted_encoded and not args.output.exists():
        run(args)
    else:
        parser.error("Unique --output and --trusted-encoded required")


if __name__=="__main__":
    main()
