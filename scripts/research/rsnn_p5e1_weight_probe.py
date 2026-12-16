#!/usr/bin/env python3
"""P5e.1 exact-first replay; no timing campaign, no expanded-input change."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import shutil
import tempfile
import traceback

import rsnn_p4_reference_probe as p4
import rsnn_p5a_refractory_probe as a

ROOT=p4.ROOT
BASE="d03fe352ddab42b5aba9619741632077cfd82c6e"
PREDECESSOR="9e2961f1f86d21d337484a7c7b495a4bd90a561a"
CANDIDATE="b9f5068dbe5c80b2faf5978c58590e772ede63f4"
PRODUCTION=("utils/neuron_models.py","utils/snn.py","utils/train_snn.py")
HELPERS=(a.PROBE,"scripts/research/rsnn_p4_reference_probe.py")
PROBE="scripts/research/rsnn_p5e1_weight_probe.py"
RUNNER="scripts/research/run_rsnn_p5e1_weight_validation.sh"
TEST="scripts/tests/test_rsnn_p5e1_weight_reuse.py"
TARGETED=50
FULL=1883


def source():
    if p4.git("branch","--show-current")!="research/rsnn-performance":
        raise RuntimeError("Wrong branch")
    if p4.git("status","--porcelain","--untracked-files=all"):
        raise RuntimeError("Clean checkout required")
    changed=p4.git("diff","--name-only",CANDIDATE,"HEAD").splitlines()
    if any(p not in (TEST,PROBE,RUNNER) and not (p.endswith(".md") and
           (p.startswith("docs/") or "/" not in p)) for p in changed):
        raise RuntimeError("Unexpected change from P5e.1 production pin: "+str(changed))
    if p4.git("diff","--name-only",BASE,"HEAD","--",*HELPERS):
        raise RuntimeError("Accepted measurement helpers changed")
    if set(p4.git("diff","--name-only",PREDECESSOR,CANDIDATE,"--","utils","poetry.lock").splitlines())!={"utils/snn.py","utils/train_snn.py"}:
        raise RuntimeError("Unexpected production or dependency delta")
    return dict(head=p4.git("rev-parse","HEAD"),reference=p4.PIN,
                predecessor=PREDECESSOR,candidate=CANDIDATE,
                production_sha256={p:p4.file_hash(ROOT/p) for p in PRODUCTION},
                helper_sha256={p:p4.file_hash(ROOT/p) for p in HELPERS},
                harness_sha256={p:p4.file_hash(ROOT/p) for p in (PROBE,RUNNER,TEST)},
                lock_sha256=p4.file_hash(ROOT/"poetry.lock"))


def export(rev,folder):
    old=a.PIN
    try:
        a.PIN=rev
        return a.extract_reference(folder)
    finally:
        a.PIN=old


def cases():
    original=p4.cases_w1()
    rows={name:dict(c,extended=name in ("bellec_autaptic","frenkel_autaptic_frozen"))
          for name,c in original.items() if c["mode"] in ("bellec","frenkel")}
    rows.update(
        bellec_64_frozen_input=p4.case("bellec","float64",bits=64,autapses=True,
              flags=[False,True,True],steps=65,samples=11,epochs=1,extended=False),
        frenkel_frozen_output=p4.case("frenkel",bits=8,autapses=True,
              flags=[True,True,False],soft=True,lower=-.5,noise=10.,K=8,extended=False),
        bellec_output_only=p4.case("bellec",bits=1,flags=[False,False,True],extended=False),
        frenkel_unquantized=p4.case("frenkel","float64",bits=None,autapses=True,
              flags=[True,False,True],extended=False),
        bptt_exponential_control=dict(original["bptt_exponential_float32"],extended=False),
        bptt_linear_control=dict(original["bptt_linear_float32"],extended=False),
    )
    if len(rows)!=14:
        raise AssertionError("Unexpected W1 case matrix")
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-encoded",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output=args.output.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    identity=source()
    report=dict(status="RUNNING",source=identity,W1={},W2={},
                budget="W1 plus one captured W2 Frenkel pair, no timing inference")
    p4.save(args.output,report)
    try:
        report["targeted_tests"]=a.junit_counts(args.output.parent/"targeted.xml")
        if report["targeted_tests"]!=dict(tests=TARGETED,failures=0,errors=0,skipped=0):
            raise AssertionError("Incomplete targeted tests")
        p4.load_modules()
        p4.configure()
        if not p4.torch.cuda.is_available():
            raise RuntimeError("CUDA required for complete matrix; no fallback")
        report["environment"]=p4.environment()
        with tempfile.TemporaryDirectory(prefix="rsnn_p5e1_") as folder:
            tmp=Path(folder)
            pins={"r1":p4.PIN,"p5d":PREDECESSOR,"candidate":CANDIDATE}
            roots={k:tmp/k for k in pins}
            report["verified_blobs"]={k:export(rev,roots[k]) for k,rev in pins.items()}
            def hashes():
                return {k:{p:p4.file_hash(root/p) for p in PRODUCTION} for k,root in roots.items()}
            report["exported_production_sha256"]=hashes()
            p4.require_exact(report["exported_production_sha256"]["candidate"],identity["production_sha256"])
            for root in roots.values():
                for path in HELPERS:
                    shutil.copyfile(ROOT/path,root/path)
            def workers(stack,roles,device,folder,data):
                result={}
                for role in roles:
                    root=roots[role]
                    w=a.Worker(root,role,device,folder/role,data,p4.file_hash(root/a.PRODUCTION))
                    stack.callback(w.close)
                    result[role]=w
                    if not set(PRODUCTION).issubset(w.info["imports"].values()):
                        raise RuntimeError("Missing production imports")
                    p4.require_exact(a.stable_environment(report["environment"]),
                                     a.stable_environment(w.info["environment"]))
                return result
            for device in ("cpu","cuda:0"):
                rows=report["W1"][device]={}
                with ExitStack() as stack:
                    ws=workers(stack,roots,device,args.output.parent/"correctness"/device.replace(":",""),None)
                    for name,c in cases().items():
                        print("W1",device,name,flush=True)
                        records={k:w.run(name,c,capture=True,real=False) for k,w in ws.items()}
                        for k in ("r1","p5d"):
                            a.exact(records[k],records["candidate"],capture=True)
                        rows[name]=dict(exact=True,config=c)
                        p4.save(args.output,report)
            data,report["data"]=p4.real_batch(args.trusted_encoded)
            fixture=tmp/"batch.pt"
            p4.torch.save(data,fixture)
            del data
            # One realistic captured pair only. No warmup, measured repeat,
            # or claim based on these instrumentation-affected times/peaks.
            c=p4.cases_w2()["frenkel"]
            with ExitStack() as stack:
                ws=workers(stack,("p5d","candidate"),"cuda:0",args.output.parent/"real_capture",fixture)
                print("W2 captured Frenkel pair",flush=True)
                records={k:w.run("frenkel_diagnostic",c,capture=True,real=True) for k,w in ws.items()}
                a.exact(records["p5d"],records["candidate"],capture=True)
                report["W2"]["frenkel"]=dict(exact=True,config=c,updates=2)
                p4.save(args.output,report)
            report["exported_production_sha256_end"]=hashes()
            p4.require_exact(report["exported_production_sha256"],report["exported_production_sha256_end"])
        report["source_end"]=source()
        report["environment_end"]=p4.environment()
        p4.require_exact(identity,report["source_end"])
        p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(report["environment_end"]))
        report["status"]="COMPLETE"
        report["disposition"]="EXACT_REPLAY_READY_FOR_FULL_REGRESSION"
    except BaseException:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output,report)


if __name__=="__main__":
    main()
