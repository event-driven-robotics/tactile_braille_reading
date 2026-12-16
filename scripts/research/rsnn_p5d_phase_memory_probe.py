#!/usr/bin/env python3
"""P5d follow-up: exactly two instrumented Frenkel updates, no timing screen."""
import argparse
from contextlib import ExitStack
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
from unittest.mock import patch

import rsnn_p4_reference_probe as p4
import rsnn_p5a_refractory_probe as a

ROOT=p4.ROOT
SCREEN_HEAD="7bd0435d8b376132107bf5077a0852cd30b63007"
PINS={"p5c":"42b4b41e5a2559f50adaa784894d04366c526050",
      "candidate":"9e2961f1f86d21d337484a7c7b495a4bd90a561a"}
SCREEN_SHA="27c85e1109c518b1c4640c450c76f900aa20028fb89b2f8820e8294e85c9e3e2"
DIAG_SHA={"p5c":"7c1d62bc10b2241a56a95b9b4c5706ae9eb6a8dbe3d689ca4490e7e2043873ee",
          "candidate":"b6c9c6f3ef5395d5d34a81befcf3bf38729af702aed75aef2d9fadcaea63fb6f"}
PRODUCTION=("utils/neuron_models.py","utils/snn.py","utils/train_snn.py")
PROBE="scripts/research/rsnn_p5d_phase_memory_probe.py"
RUNNER="scripts/research/run_rsnn_p5d_phase_memory.sh"
HELPERS=(a.PROBE,"scripts/research/rsnn_p4_reference_probe.py")
FORWARD=("forward_before_hidden","hidden_loop","hidden_history_assembly","forward_after_hidden")


def source():
    if p4.git("branch","--show-current")!="research/rsnn-performance":
        raise RuntimeError("Wrong branch")
    if p4.git("status","--porcelain","--untracked-files=all"):
        raise RuntimeError("Clean checkout required")
    changed=p4.git("diff","--name-only",SCREEN_HEAD,"HEAD").splitlines()
    if any(p not in (PROBE,RUNNER) and not (p.endswith(".md") and
           (p.startswith("docs/") or "/" not in p)) for p in changed):
        raise RuntimeError("Screen source changed: "+str(changed))
    return dict(head=p4.git("rev-parse","HEAD"),reference=p4.PIN,pins=PINS,
                production_sha256={p:p4.file_hash(ROOT/p) for p in PRODUCTION},
                helper_sha256={p:p4.file_hash(ROOT/p) for p in HELPERS},
                lock_sha256=p4.file_hash(ROOT/"poetry.lock"),
                diagnostic_sha256={p:p4.file_hash(ROOT/p) for p in (PROBE,RUNNER)})


def allocator(device):
    cuda=p4.torch.cuda
    return dict(allocated=cuda.memory_allocated(device),reserved=cuda.memory_reserved(device),
                peak_allocated=cuda.max_memory_allocated(device),
                peak_reserved=cuda.max_memory_reserved(device))


class Segments:
    """Disjoint reset scopes. No per-step tracing, no live tensor snapshots."""
    def __init__(self,device):
        self.device=device
        self.rows={}
        self.active=None

    def begin(self,name):
        if self.active is not None or name in self.rows:
            raise AssertionError("Overlapping or repeated segment "+name)
        p4.sync(self.device)
        p4.torch.cuda.reset_peak_memory_stats(self.device)
        self.rows[name]={"entry":allocator(self.device)}
        self.active=name

    def end(self,name):
        if self.active!=name:
            raise AssertionError("Unexpected segment end "+name)
        p4.sync(self.device)
        row=self.rows[name]
        row["exit"]=allocator(self.device)
        for k in ("allocated","reserved"):
            row["peak_minus_entry_"+k]=row["exit"]["peak_"+k]-row["entry"][k]
            if row["peak_minus_entry_"+k]<0:
                raise AssertionError("Invalid allocator peak")
        self.active=None

    def transition(self,old,new):
        self.end(old)
        self.begin(new)


def record_tensor(t):
    return dict(shape=list(t.shape),dtype=str(t.dtype),
                logical_bytes=t.numel()*t.element_size(),
                storage_bytes=t.untyped_storage().nbytes())


def instrument(c,device,data,role,row):
    torch=p4.torch
    training=p4.training
    forward_original=training.run_snn
    hidden_original=p4.recurrent_layer.compute_activity
    manual_original=training.grads_batch
    seg=Segments(device)
    row["segments"]=seg.rows
    row["history_stacks"]={}
    original_stack=torch.stack
    lines,first=inspect.getsourcelines(hidden_original)
    anchors={}
    for name in ("mem_rec","spk_rec","syn_rec"):
        hits=[first+i for i,l in enumerate(lines) if l.strip().startswith(name+" = torch.stack(")]
        if len(hits)!=1:
            raise RuntimeError("Expected unique stack anchor: "+name)
        anchors[hits[0]]=name

    def observed_stack(values,*args,**kwargs):
        frame=sys._getframe(1)
        name=anchors.get(frame.f_lineno) if frame.f_code is hidden_original.__code__ else None
        del frame
        if name is None:
            return original_stack(values,*args,**kwargs)
        if name=="mem_rec":
            seg.transition("hidden_loop","hidden_history_assembly")
        if seg.active!="hidden_history_assembly" or name in row["history_stacks"]:
            raise AssertionError("Unexpected stack boundary")
        p4.sync(device)
        before=allocator(device)
        result=original_stack(values,*args,**kwargs)
        p4.sync(device)
        after=allocator(device)
        # Store metadata only; do not retain values/result or inspect frame locals.
        row["history_stacks"][name]=dict(before=before,after=after,
                                        result=record_tensor(result),inputs=len(values))
        return result

    def hidden(*args,**kwargs):
        if kwargs.get("return_syn",False):
            raise AssertionError("Expected ordinary unrecorded path")
        seg.transition("forward_before_hidden","hidden_loop")
        with patch.object(torch,"stack",observed_stack):
            result=hidden_original(*args,**kwargs)
        seg.transition("hidden_history_assembly","forward_after_hidden")
        if len(result)!=2:
            raise AssertionError("Unexpected hidden return contract")
        return result

    def forward(*args,**kwargs):
        seg.begin("forward_before_hidden")
        result=forward_original(*args,**kwargs)
        seg.end("forward_after_hidden")
        return result

    def manual(*args,**kwargs):
        seg.begin("manual_gradient")
        result=manual_original(*args,**kwargs)
        seg.end("manual_gradient")
        return result

    # P4 captures wrap these wrappers; hashes and optimizer snapshots occur
    # outside the measured forward and manual-gradient scopes.
    with ExitStack() as stack:
        stack.enter_context(patch.object(training,"run_snn",forward))
        stack.enter_context(patch.object(training,"grads_batch",manual))
        stack.enter_context(patch.object(p4.recurrent_layer,"compute_activity",hidden))
        result=p4.train_arm(c,device,data,capture=True)
    if seg.active is not None or set(seg.rows)!=set(FORWARD)|{"manual_gradient"}:
        raise AssertionError("Incomplete phase measurement")
    expected={"mem_rec","spk_rec","syn_rec"} if role=="p5c" else {"mem_rec","spk_rec"}
    if set(row["history_stacks"])!=expected:
        raise AssertionError("Unexpected executed history stacks")
    if result["updates_expected"]!=1:
        raise AssertionError("Expected exactly one native update")
    for value in row["history_stacks"].values():
        if value["result"]["shape"]!=[c["batch"],c["steps"],c["hidden"]] or value["inputs"]!=c["steps"]:
            raise AssertionError("Unexpected history dimensions")
    row["aggregate_peaks"]={}
    for name,keys in (("hidden",FORWARD[1:3]),("forward",FORWARD)):
        row["aggregate_peaks"][name]={k:max(seg.rows[s]["exit"][k] for s in keys)
                                      for k in ("peak_allocated","peak_reserved")}
    # Last reset means this is NOT a whole-training peak. Keep historical
    # clean measured peaks from the screen for that separate question.
    result["post_last_reset_memory"]=result.pop("memory_after")
    return result


def worker(args):
    p4.load_modules()
    p4.configure()
    device=p4.torch.device("cuda:0")
    if not p4.torch.cuda.is_available():
        raise RuntimeError("CUDA required; no fallback")
    p4.torch.cuda.set_device(device)
    row=dict(status="RUNNING",role=args.role,root=str(ROOT),
             environment=p4.environment(),config=p4.cases_w2()["frenkel"],
             production_sha256={p:p4.file_hash(ROOT/p) for p in PRODUCTION},
             helper_sha256={p:p4.file_hash(ROOT/p) for p in HELPERS},
             diagnostic_sha256=p4.file_hash(Path(__file__)))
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
    row["imports"]=imports
    try:
        data=tuple(p4.torch.load(args.fixture,map_location="cpu",weights_only=True))
        row.update(input_sha256=p4.sha(data[0]),labels_sha256=p4.sha(data[1]))
        if row["input_sha256"]!=p4.INPUT_HASH or row["labels_sha256"]!=p4.LABEL_HASH:
            raise RuntimeError("Wrong audited batch")
        row["result"]=instrument(row["config"],device,data,args.role,row)
        row["environment_end"]=p4.environment()
        p4.require_exact(a.stable_environment(row["environment"]),a.stable_environment(row["environment_end"]))
        row["status"]="COMPLETE"
    except BaseException:
        row["status"]="FAILED"
        row["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output,row)


def run(args):
    identity=source()
    screen=Path(args.screen_report).resolve()
    if p4.file_hash(screen)!=SCREEN_SHA:
        raise RuntimeError("Expected original reviewed P5d comparison.json")
    previous=json.loads(screen.read_text())
    if previous["status"]!="COMPLETE" or previous["disposition"]!="NO_CLEAR_BENEFIT":
        raise RuntimeError("Unexpected screen status")
    p4.require_exact(identity["production_sha256"],previous["source"]["production_sha256"])
    p4.require_exact(identity["helper_sha256"],previous["source"]["helper_sha256"])
    p4.require_exact(identity["lock_sha256"],previous["source"]["lock_sha256"])
    historical={}
    for role,sha in DIAG_SHA.items():
        path=screen.parent/"timings"/role/"frenkel_diagnostic.json"
        if p4.file_hash(path)!=sha:
            raise RuntimeError("Wrong historical captured arm: "+role)
        historical[role]=json.loads(path.read_text())
    p4.load_modules()
    p4.configure()
    report=dict(status="RUNNING",source=identity,environment=p4.environment(),
                screen_report_sha256=SCREEN_SHA,screen_diagnostic_sha256=DIAG_SHA,
                historical_clean_summary=previous["W2"]["frenkel"]["summary"],arms={})
    p4.save(args.output,report)
    try:
        p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(previous["environment"]))
        data,report["data"]=p4.real_batch(args.trusted_encoded)
        p4.require_exact({k:v for k,v in report["data"].items() if k!="data_prep_seconds"},
                         {k:v for k,v in previous["data"].items() if k!="data_prep_seconds"})
        with tempfile.TemporaryDirectory(prefix="rsnn_p5d_phase_") as folder:
            tmp=Path(folder)
            fixture=tmp/"batch.pt"
            p4.torch.save(data,fixture)
            del data
            report["verified_blobs"]={}
            for role,rev in PINS.items():
                root=tmp/role
                old=a.PIN
                try:
                    a.PIN=rev
                    report["verified_blobs"][role]=a.extract_reference(root)
                finally:
                    a.PIN=old
                expected={p:p4.file_hash(root/p) for p in PRODUCTION}
                p4.require_exact(expected,previous["exported_production_sha256"][role])
                shutil.copyfile(ROOT/PROBE,root/PROBE)
                outfile=args.output.parent/(role+".json")
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1")
                env.pop("PYTHONPATH",None)
                print("Instrumented update:",role,flush=True)
                with (args.output.parent/(role+".log")).open("x") as log:
                    subprocess.run([sys.executable,str(root/PROBE),"--worker","--role",role,
                                    "--fixture",str(fixture),"--output",str(outfile)],
                                   cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                row=json.loads(outfile.read_text())
                if row["status"]!="COMPLETE" or row["root"]!=str(root):
                    raise AssertionError("Worker incomplete or wrong checkout")
                p4.require_exact(row["production_sha256"],expected)
                p4.require_exact(row["helper_sha256"],identity["helper_sha256"])
                p4.require_exact(row["diagnostic_sha256"],identity["diagnostic_sha256"][PROBE])
                p4.require_exact(a.stable_environment(row["environment"]),a.stable_environment(report["environment"]))
                p4.require_exact(expected,{p:p4.file_hash(root/p) for p in PRODUCTION})
                # a.exact compares config, input/labels, final scientific and
                # captured actual forward, gradients and optimizer state.
                a.exact(historical[role],row,capture=True)
                report["arms"][role]=dict(exact_historical=True,segments=row["segments"],
                    aggregate_peaks=row["aggregate_peaks"],history_stacks=row["history_stacks"])
                p4.save(args.output,report)
        r,c=(json.loads((args.output.parent/(role+".json")).read_text()) for role in PINS)
        a.exact(r,c,capture=True)
        report["exact_pair"]=True
        report["source_end"]=source()
        report["environment_end"]=p4.environment()
        p4.require_exact(identity,report["source_end"])
        p4.require_exact(a.stable_environment(report["environment"]),a.stable_environment(report["environment_end"]))
        report["status"]="COMPLETE"
    except BaseException:
        report["status"]="FAILED"
        report["error"]=traceback.format_exc()
        raise
    finally:
        p4.save(args.output,report)


def report_md(folder):
    path=folder/"memory.json"
    lines=["# P5d phase-memory diagnostic","",
           "One instrumented Frenkel update per revision, no timing campaign.",""]
    if path.exists():
        d=json.loads(path.read_text())
        lines += ["Status: "+d["status"],"Exact paired replay: "+str(d.get("exact_pair",False)),"",
                  "| Scope | P5c peak allocated MiB | P5d peak allocated MiB | P5c minus P5d MiB |",
                  "|---|---:|---:|---:|"]
        if len(d["arms"])==2:
            a0,b0=(d["arms"][k] for k in PINS)
            for name in FORWARD+("manual_gradient","hidden","forward"):
                def peak(row):
                    return (row["segments"][name]["exit"] if name in row["segments"]
                            else row["aggregate_peaks"][name])["peak_allocated"]
                x,y=peak(a0)/2**20,peak(b0)/2**20
                lines.append(f"| {name} | {x:.3f} | {y:.3f} | {x-y:.3f} |")
            lines+=["","## Executed dense history stacks",""]
            for role,row in d["arms"].items():
                for name,r in row["history_stacks"].items():
                    lines.append(f"- {role} {name}: {r['result']['logical_bytes']} logical bytes; allocated before/after {r['before']['allocated']}/{r['after']['allocated']} bytes.")
        if "error" in d:
            lines+=["","Failure:","",d["error"]]
    else:
        lines.append("No diagnostic JSON; inspect logs.")
    lines+=["","Disjoint phase peaks, not sums. Aggregate hidden/forward maxima cover only their partitioned segments. No clean whole-run measurement in this follow-up; previous screen supplies whole-run peaks. Instrumentation synchronizes at boundaries; timings not interpreted. Stack snapshots are allocator counters and logical tensor sizes, not a complete allocation decomposition. No acceptance or scaling extrapolation."]
    (folder/"report.md").write_text("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-encoded",type=Path)
    parser.add_argument("--screen-report",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--report",type=Path)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--role",choices=tuple(PINS))
    parser.add_argument("--fixture",type=Path)
    args=parser.parse_args()
    if args.report:
        report_md(args.report)
        return
    if not args.output or args.output.exists():
        parser.error("Unique --output required")
    args.output=args.output.resolve()
    if args.worker:
        worker(args)
    elif args.trusted_encoded and args.screen_report:
        run(args)
    else:
        parser.error("--trusted-encoded and --screen-report required")


if __name__=="__main__":
    main()
