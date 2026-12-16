#!/usr/bin/env python3
"""P4 R1 candidate: exact-first W0-W2 pilot, no model changes or held-out use."""
import argparse
from contextlib import ExitStack
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from unittest.mock import patch
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PIN = "e49821cb75b5a862a5d229a7efc80fb40e5a36eb"
MODES = ("bptt_linear", "bptt_exponential", "bellec", "frenkel")
HARNESS = {
    "scripts/research/rsnn_p4_reference_probe.py",
    "scripts/research/run_rsnn_p4_reference_validation.sh",
}
SOURCE_HASH = "cb2ee3e47879767e218c2f4b38ff1fb383999f0ed0d15bc08b47e22425761d02"
INPUT_HASH = "c694385e41d76137363fc38493c77f82a25377c6cdd0220d8a9fd80a4e26c642"
LABEL_HASH = "356a6f95de16c1c908c6c2f9f4be5c5e41976243c20d685b37c8dd8404869f27"
MEMBERSHIP_HASH = "cbd30562ad7b465519c940297b8983b3e881b692fcdc7860ef75e20cbce77b8b"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_identity():
    """Verify an equivalent clean checkout; only docs/new harness may differ."""
    if git("branch", "--show-current") != "research/rsnn-performance":
        raise RuntimeError("Expected research/rsnn-performance branch")
    dirty = git("status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise RuntimeError("Clean checkout required; do not discard user changes:\n"+dirty)
    head = git("rev-parse", "HEAD")
    changed = git("diff", "--name-only", "--no-renames", PIN, head).splitlines()
    def allowed(path):
        return path in HARNESS or (path.endswith(".md") and
               (path.startswith("docs/") or "/" not in path))
    unexpected = [p for p in changed if not allowed(p)]
    if unexpected:
        raise RuntimeError("Scientific source differs from pinned candidate: "+str(unexpected))
    return dict(reference_candidate=PIN, reference_tree=git("rev-parse", PIN+"^{tree}"),
                checkout=head, clean=True, allowed_diff=changed,
                harness_sha256={p:file_hash(ROOT/p) for p in sorted(HARNESS)},
                local_poetry_lock_sha256=file_hash(ROOT/"poetry.lock") if (ROOT/"poetry.lock").is_file() else None)


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def load_modules():
    global torch, np, training, validation, recurrent_layer, feedforward_layer
    global quantize_weight, RNGStreams, rng_scope, current_generator, json_safe
    global DataLoader, TensorDataset, ForbiddenTest, sha, sync, rng, memory, gpu_status
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from utils import train_snn as training, validate_snn as validation
    from utils.neuron_models import recurrent_layer, feedforward_layer, quantize_weight
    from utils.rsnn_rng import RNGStreams, rng_scope, current_generator
    from utils.classification_metrics import json_safe
    from rsnn_noise_replay import ForbiddenTest
    from rsnn_noise_probe import sha, sync, rng
    from rsnn_realistic_profile import memory, gpu_status


def configure():
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False


def environment():
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                cpu_count=os.cpu_count(), cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                torch=str(torch.__version__), numpy=np.__version__, cuda_build=torch.version.cuda,
                cuda_available=torch.cuda.is_available(), cuda_count=torch.cuda.device_count(),
                devices=[dict(index=i,name=torch.cuda.get_device_name(i),
                              total_memory=torch.cuda.get_device_properties(i).total_memory)
                         for i in range(torch.cuda.device_count())],
                torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                matmul_precision=torch.get_float32_matmul_precision(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                torch_config=torch.__config__.show(),
                environment={k:os.environ.get(k) for k in
                             ("CUDA_VISIBLE_DEVICES","OMP_NUM_THREADS","MKL_NUM_THREADS",
                              "CUBLAS_WORKSPACE_CONFIG","PYTHONHASHSEED","MPLBACKEND")},
                packages=sorted({(d.metadata.get("Name") or "unknown")+"=="+d.version
                                 for d in importlib.metadata.distributions()}),
                gpu_status=gpu_status())


def case(mode, dtype="float32", **overrides):
    c=dict(mode=mode,dtype=dtype,batch=4,steps=64,samples=4,epochs=3,hidden=12,
           seed=42,bits=8,soft=False,lower=None,noise=0.,synapse=False,
           autapses=False,flags=[True,True,True],K=None,
           dt=.001,tau_mem=.06,tau_mem_rec=.06,tau_ratio=10.,
           threshold=1.,gamma=15.,refractory=3,lr=.07944159,
           lr_layer=[1.,1.,1.],l1=.0015,l2=.01,readout_bias=0.,
           input_copies=1,letters=list("GHIJKL"),metric="legacy_accuracy",
           early_stop=0,train_eval_interval=0,telemetry=False,random_tie=True,
           workers=0,extended=True)
    c.update(overrides)
    return c


def cases_w1():
    rows={mode+"_"+dtype:case(mode,dtype) for mode in MODES
          for dtype in ("float32","float64")}
    rows.update(
        linear_binary_filtered=case("bptt_linear",bits=1,soft=True,lower=-.5,noise=10.,
                                    synapse=True,autapses=True,steps=65,samples=11,epochs=1),
        exponential_unquantized_filtered=case("bptt_exponential",bits=None,synapse=True,
                                    flags=[True,False,True],steps=65,samples=11,epochs=1),
        bellec_factorized=case("bellec",bits=None,soft=True),
        bellec_autaptic=case("bellec",bits=1,autapses=True,noise=20.,lower=-.5,K=8,
                            steps=65,samples=11,epochs=1),
        frenkel_factorized=case("frenkel",bits=1,soft=True),
        frenkel_autaptic_frozen=case("frenkel",autapses=True,soft=True,lower=-.5,noise=20.,
                            flags=[True,False,True],K=8,steps=65,samples=11,epochs=1),
    )
    return rows


def cases_w2():
    return {mode:case(mode,batch=128,steps=3700,samples=128,epochs=1,
                      workers=4,extended=False) for mode in MODES}


def synthetic(c):
    g=torch.Generator(device="cpu").manual_seed(c["seed"])
    x=(torch.rand((c["samples"],c["steps"],24),generator=g,dtype=torch.float64)<.05)
    y=torch.arange(c["samples"],dtype=torch.long)%6
    return x.to(getattr(torch,c["dtype"])), y


def masters(c):
    # Explicit historical P3 real-batch initialization, not parser random defaults.
    g=torch.Generator(device="cpu").manual_seed(c["seed"])
    h=c["hidden"]
    return [torch.randn((h,24),generator=g,dtype=torch.float64)/math.sqrt(24),
            torch.randn((h,h),generator=g,dtype=torch.float64)*.02/math.sqrt(h),
            torch.randn((6,h),generator=g,dtype=torch.float64)/math.sqrt(h)]


def make_layers(c,device):
    dtype=getattr(torch,c["dtype"])
    linear=c["mode"]=="bptt_linear"
    eprop=c["mode"] in ("bellec","frenkel")
    beta=c["dt"]/c["tau_mem"] if linear else float(np.exp(-c["dt"]/c["tau_mem"]))
    beta_rec=c["dt"]/c["tau_mem_rec"] if linear else float(np.exp(-c["dt"]/c["tau_mem_rec"]))
    alpha=float(np.exp(-c["dt"]/(c["tau_mem"]/c["tau_ratio"]))) if c["synapse"] else 0.
    common=dict(batch_size=c["batch"],fwd_weight_scale=1.,alpha=alpha,
                weight_variance=c["noise"],eprop=eprop,linear_decay=linear,
                device=device,dtype=dtype,ref_per=c["refractory"],gamma=c["gamma"],
                spike_threshold=c["threshold"],soft_reset=c["soft"])
    streams=RNGStreams(c["seed"])
    with rng_scope(initialization=streams.generator("initialization",device)):
        layers=[recurrent_layer(nb_inputs=24,nb_neurons=c["hidden"],rec_weight_scale=.02,
                                 beta=beta_rec,allow_autapses=c["autapses"],**common),
                feedforward_layer(nb_inputs=c["hidden"],nb_neurons=6,beta=beta,**common)]
    w=weight_list(layers)
    with torch.no_grad():
        for dst,src in zip(w,masters(c)):
            dst.copy_(src.to(device=device,dtype=dtype))
    for dst,flag in zip(w,c["flags"]):
        dst.requires_grad_(flag)
    p=dict(eprop=eprop,eprop_mode=c["mode"] if eprop else "frenkel",
           nb_input_copies=c["input_copies"],data_steps=c["steps"],nb_hidden=c["hidden"],
           lower_bound=c["lower"],quantize_weights=c["bits"],beta_mem=beta,beta_mem_rec=beta_rec,
           dtype_torch=dtype,device=device,delayed_output=c["K"],gamma=c["gamma"],
           soft_reset=c["soft"],spike_threshold=c["threshold"],readout_bias=c["readout_bias"],
           batch_size=c["batch"],epochs=c["epochs"],learning_rate=c["lr"],
           letters=c["letters"],reg_spikes=c["l1"],reg_neurons=c["l2"],
           eprop_lr_layer=tuple(c["lr_layer"]),debug=False,early_stop_epochs=c["early_stop"],
           train_eval_interval=c["train_eval_interval"],evaluation_metric=c["metric"],
           random_tie_breaking=c["random_tie"],strict_training=False,weight_telemetry=c["telemetry"],
           rng_master_seed=c["seed"],threshold_noise_std=c["noise"],linear_decay=linear,
           synapse=c["synapse"],allow_autapses=c["autapses"],return_extended_recs=c["extended"],
           tau_mem=c["tau_mem"],tau_mem_rec=c["tau_mem_rec"],tau_ratio=c["tau_ratio"],
           time_step=c["dt"],ref_per_timesteps=c["refractory"],evaluation_noise="configured")
    return layers,p,streams.state_dict()


def weight_list(layers):
    return [layers[0].ff_weights,layers[0].rec_weights,layers[1].ff_weights]


def snap(t,values=False):
    if t is None:
        return None
    d=t.detach().cpu().contiguous()
    row=dict(sha256=sha(d),shape=list(d.shape),dtype=str(d.dtype))
    if values:
        row["values"]=d.tolist()
    return row


def real_batch(path):
    """Reuse the accepted data subset loader, not the full 1080-record raster audit."""
    from sklearn.model_selection import train_test_split
    from utils import data_loader as corrected
    from rsnn_p3_data_probe import corrected_before_split
    started=time.perf_counter()
    with Path(path).open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
        if digest!=SOURCE_HASH:
            raise ValueError("Wrong audited encoded dataset; no substitution: "+digest)
        f.seek(0)
        raw=pickle.load(f)  # Only the explicitly trusted, exact audited local file.
    layout,base,declaration,_=corrected._resolve_schema(raw,{"encoding_type":"mechanoreceptor"},digest)
    if (layout,base)!=("fa-sa-rows",0):
        raise ValueError("Audited import schema changed")
    letters=list("GHIJKL")
    labels=raw["letter"]
    ids=np.array([i for i,l in enumerate(labels) if l in letters],dtype=np.int64)
    yy=[letters.index(labels[i]) for i in ids]
    tr,rest,_,yr=train_test_split(ids,yy,test_size=.30,stratify=yy,random_state=42,shuffle=True)
    va,_,_,_=train_test_split(rest,yr,test_size=1/3,stratify=yr,random_state=42,shuffle=True)
    mh=hashlib.sha256(tr.astype("<i8").tobytes()).hexdigest()
    vh=hashlib.sha256(va.astype("<i8").tobytes()).hexdigest()
    if (len(tr),len(va))!=(840,240) or set(tr)&set(va) or mh!=MEMBERSHIP_HASH or vh!="778d5195d405503aafea20cdaee1f31a4a0b42dac9ab188e36094f7ba9f93073":
        raise AssertionError("Audited ordered train/validation membership changed")
    membership=tr[:128]
    # The original file is never edited. Only training rows are rasterized.
    subset={k:[raw[k][int(i)] for i in membership] for k in
            ("letter","taxel_data","fa_spikes","sa_spikes")}
    del raw
    with tempfile.TemporaryDirectory(prefix="rsnn_p4_w2_disposable_") as temp:
        fixture=Path(temp)/"selected_records.pkl"
        with fixture.open("wb") as f:
            pickle.dump(subset,f)
        cfg=dict(max_time=3700,time_bin_size=1,encoding_type="mechanoreceptor",
                 selected_channels=list(range(12)),dtype_torch=torch.float32,
                 validation=False,debug=False,split_seed=42,source_channel_base=0,
                 source_schema_provenance="P2e audited source SHA256 "+digest+"; first128 ordered training rows")
        x,y=corrected_before_split(fixture,cfg,letters)
    if tuple(x.shape)!=(128,3700,24) or sha(x)!=INPUT_HASH or sha(y)!=LABEL_HASH:
        raise AssertionError("Corrected first128 input/label identity mismatch")
    if y.tolist()!=[letters.index(labels[int(i)]) for i in membership]:
        raise AssertionError("Label order mismatch")
    return (x,y),dict(source_sha256=digest,source_schema=declaration,split_seed=42,
                       train_membership_sha256=mh,validation_membership_sha256=vh,
                       source_row_ids=membership.tolist(),input_sha256=sha(x),labels_sha256=sha(y),
                       input_shape=list(x.shape),preprocessing=cfg["preprocessing"],
                       preprocessing_identifier=cfg["preprocessing_identifier"],
                       data_prep_seconds=time.perf_counter()-started,
                       held_out_rasterized=False,held_out_evaluated=False)


def first_difference(a,b,path=""):
    """Locate first differing stored field, preserving exact comparison policy."""
    if type(a)!=type(b):
        return path or "root"
    if isinstance(a,dict):
        if a.keys()!=b.keys():
            return path+" (keys)"
        for k in a:
            result=first_difference(a[k],b[k],path+"."+k)
            if result is not None: return result
    elif isinstance(a,list):
        if len(a)!=len(b): return path+" (length)"
        for i,(x,y) in enumerate(zip(a,b)):
            result=first_difference(x,y,path+"["+str(i)+"]")
            if result is not None: return result
    elif a!=b:
        return path or "root"
    return None


def require_exact(a,b):
    difference=first_difference(a,b)
    if difference is not None:
        raise AssertionError("Exact replay mismatch at "+difference)


def train_arm(c,device,data,*,capture):
    """Native train(), with separate instrumented and minimally timed arms.

    The capture arm snapshots actual forward/optimizer boundaries, never
    replays a forward to infer hidden activity or removes production checks.
    """
    gc.collect()
    if device.type=="cuda":
        sync(device)
        torch.cuda.empty_cache()
    torch.manual_seed(c["seed"])
    start=time.perf_counter()
    layers,p,initial_rng=make_layers(c,device)
    dataset=TensorDataset(*data)
    w=weight_list(layers)
    initial=[snap(t,True) for t in w]
    sync(device)
    setup_seconds=time.perf_counter()-start
    before=rng(device)
    history={}
    batches,updates,forwards,phases=[],[],[],{}
    def phase(name,fn,*args,**kwargs):
        sync(device)
        t=time.perf_counter()
        result=fn(*args,**kwargs)
        sync(device)
        phases.setdefault(name,[]).append(time.perf_counter()-t)
        return result

    # Store real batch labels/scores and actual full histories; hashes for long
    # histories, values as well on the small W1 workloads.
    small=c["steps"]<100
    original_forward=training.run_snn
    original_batch=training.check_batch
    original_update=training.check_update_inputs
    original_step=torch.optim.Adamax.step
    original_manual=training.grads_batch
    original_backward=torch.Tensor.backward
    original_hidden=recurrent_layer.compute_activity
    original_readout=feedforward_layer.compute_activity
    def batch(x,y,*a,**kw):
        result=phase("batch_integrity",original_batch,x,y,*a,**kw)
        batches.append(dict(x=snap(x),y=snap(y,True),size=len(y)))
        return result
    def forward(*a,**kw):
        noise=current_generator("noise")
        noise_before=snap(noise.get_state()) if noise is not None else None
        out,recs=phase("forward",original_forward,*a,**kw)
        noise_after=snap(noise.get_state()) if noise is not None else None
        forwards.append(dict(output=snap(out,small),histories=[snap(t,small) for t in recs],
                             thresholds=[snap(getattr(l,"threshold_rec",None),small) for l in layers],
                             refractory=[snap(getattr(l,"refractory_rec",None),small) for l in layers],
                             clamp=[snap(getattr(l,"clamp_rec",None),small) for l in layers],
                             noise_before=noise_before,noise_after=noise_after))
        return out,recs
    def update(loss,scores,named,opt):
        result=phase("update_integrity",original_update,loss,scores,named,opt)
        updates.append(dict(loss=snap(loss,True),scores=snap(scores,True),
                            gradients=[snap(t.grad,True) for t in w]))
        return result
    def step(opt,*a,**kw):
        result=phase("optimizer_step",original_step,opt,*a,**kw)
        updates[-1].update(masters=[snap(t,True) for t in w],
                           effective=[snap(quantize_weight(t,c["bits"]),True) for t in w],
                           optimizer=[{k:snap(v,True) if torch.is_tensor(v) else v
                                       for k,v in opt.state.get(t,{}).items()} for t in w])
        return result
    def manual(*a,**kw):
        return phase("manual_gradient",original_manual,*a,**kw)
    def backward(t,*a,**kw):
        return phase("backward",original_backward,t,*a,**kw)
    def hidden(*a,**kw):
        return phase("hidden_recurrence_within_forward",original_hidden,*a,**kw)
    def readout(*a,**kw):
        return phase("spiking_readout_within_forward",original_readout,*a,**kw)
    def loader(*a,**kw):
        kw.update(num_workers=0,pin_memory=False)
        return DataLoader(*a,**kw)

    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    before_memory=memory(device)
    sync(device)
    started=time.perf_counter()
    with ExitStack() as stack:
        if c["workers"]==0:
            stack.enter_context(patch.object(training,"DataLoader",loader))
        if capture:
            for name,fn in (("run_snn",forward),("check_batch",batch),
                            ("check_update_inputs",update),("grads_batch",manual)):
                stack.enter_context(patch.object(training,name,fn))
            stack.enter_context(patch.object(torch.optim.Adamax,"step",step))
            stack.enter_context(patch.object(torch.Tensor,"backward",backward))
            stack.enter_context(patch.object(recurrent_layer,"compute_activity",hidden))
            stack.enter_context(patch.object(feedforward_layer,"compute_activity",readout))
        loss,accuracy,selected=training.train(p,dataset,layers,dataset_test=ForbiddenTest(),
                                             dataset_validation=None,metric_history=history)
    sync(device)
    elapsed=time.perf_counter()-started
    after_memory=memory(device)
    after=rng(device)
    require_exact(before,after)
    if len(loss)!=c["epochs"] or not np.isfinite(loss).all():
        raise AssertionError("Incomplete or nonfinite training")
    expected=c["epochs"]*math.ceil(c["samples"]/c["batch"])
    if sum(history["timing_batch_count"])!=expected:
        raise AssertionError("Incomplete native updates")
    final=[snap(t,True) for t in w]
    for i,flag in enumerate(c["flags"]):
        if not flag:
            require_exact(initial[i],final[i])
            if w[i].grad is not None:
                raise AssertionError("Frozen weight has gradient")
    common=json_safe(dict(initial=initial,initialization_rng=initial_rng,final=final,
                          effective=[snap(quantize_weight(t,c["bits"]),True) for t in w],
                          selected=[snap(t,True) for t in weight_list(selected)],
                          loss=loss,accuracy=accuracy,private_rng=p["rng_training_state"],
                          global_rng_before=before,global_rng_after=after,
                          eligibility_variant=p["eligibility_variant"],
                          metrics={k:v for k,v in history.items() if not k.startswith("timing_")}))
    result=dict(scientific=common,setup_seconds=setup_seconds,wall_seconds=elapsed,
                native_timing=json_safe({k:v for k,v in history.items() if k.startswith("timing_")}),
                memory_before=before_memory,memory_after=after_memory,updates_expected=expected)
    if capture:
        if len(batches)!=expected or len(updates)!=expected or len(forwards)!=expected:
            raise AssertionError("Incomplete scientific snapshots")
        for record in updates:
            for i,flag in enumerate(c["flags"]):
                if not flag and (record["gradients"][i] is not None or record["optimizer"][i]):
                    raise AssertionError("Frozen gradient/optimizer state present")
                if not flag:
                    require_exact(initial[i],record["masters"][i])
            if not c["autapses"] and c["flags"][1]:
                if np.any(np.diag(np.asarray(record["gradients"][1]["values"]))!=0):
                    raise AssertionError("Disabled autapse gradient is nonzero")
        result["capture"]=json_safe(dict(batches=batches,forwards=forwards,updates=updates))
        result["phase_seconds"]=phases
    return result


def summarize(samples):
    vals=[r["wall_seconds"] for r in samples]
    med=statistics.median(vals)
    return dict(n=len(vals),median_seconds=med,min_seconds=min(vals),max_seconds=max(vals),
                q1_seconds=float(np.percentile(vals,25)),q3_seconds=float(np.percentile(vals,75)),
                relative_range=(max(vals)-min(vals))/med,
                extend_recommended=(max(vals)-min(vals))/med>.10,
                peak_allocated_bytes=max(r["memory_after"]["peak_allocated"] for r in samples) if "peak_allocated" in samples[0]["memory_after"] else None,
                peak_reserved_bytes=max(r["memory_after"]["peak_reserved"] for r in samples) if "peak_reserved" in samples[0]["memory_after"] else None,
                samples_per_second=128/med,timesteps_per_second=128*3700/med)


def run_workload(args,identity):
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no fallback")
    if device.type=="cuda":
        torch.cuda.set_device(device)
    report=dict(status="RUNNING",stage=args.stage,device=args.device,identity=identity,
                environment=environment(),repeats=args.repeats,cases={},errors=[])
    output=args.output
    save(output,report)
    try:
        cases=cases_w1() if args.stage=="W1" else cases_w2()
        if args.case:
            if args.stage!="W2" or args.case not in cases:
                raise ValueError("Case selection supported for W2 only")
            cases={args.case:cases[args.case]}
        fixed=None
        if args.stage=="W2":
            fixed,report["data"]=real_batch(args.trusted_encoded)
            save(output,report)
        for key,c in cases.items():
            print(args.stage,args.device,key,flush=True)
            data=synthetic(c) if fixed is None else fixed
            row=dict(config=c,status="RUNNING",input_sha256=sha(data[0]),labels_sha256=sha(data[1]))
            report["cases"][key]=row
            save(output,report)
            row["diagnostic"]=train_arm(c,device,data,capture=True)
            save(output,report)
            if args.stage=="W1":
                row["replay"]=train_arm(c,device,data,capture=True)
                save(output,report)
                require_exact(row["diagnostic"]["scientific"],row["replay"]["scientific"])
                require_exact(row["diagnostic"]["capture"],row["replay"]["capture"])
                row["exact_replay"]=True
            else:
                row["warmup"]=train_arm(c,device,data,capture=False)
                save(output,report)
                require_exact(row["diagnostic"]["scientific"],row["warmup"]["scientific"])
                row["measured"]=[]
                for i in range(args.repeats):
                    print(key,"timing repeat",i+1,"/",args.repeats,flush=True)
                    r=train_arm(c,device,data,capture=False)
                    row["measured"].append(r)
                    save(output,report)
                    require_exact(row["diagnostic"]["scientific"],r["scientific"])
                row["summary"]=summarize(row["measured"])
                row["exact_final_replay"]=True
            row["status"]="COMPLETE"
            save(output,report)
        report["status"]="COMPLETE"
    except BaseException:
        report["status"]="FAILED"
        report["errors"].append(traceback.format_exc())
        raise
    finally:
        save(output,report)


def junit_totals(path):
    root=ET.parse(path).getroot()
    suites=[root] if root.tag=="testsuite" else list(root.findall("testsuite"))
    return {k:sum(int(s.get(k,0)) for s in suites) for k in ("tests","failures","errors","skipped")}


def check_junit(path,cuda):
    totals=junit_totals(path)
    if not totals["tests"] or totals["failures"] or totals["errors"]:
        raise AssertionError("W0 regression failures: "+str(totals))
    if cuda and (totals["tests"]!=1636 or totals["skipped"]):
        raise AssertionError("Expected all 1636 CUDA-inclusive tests: "+str(totals))
    totals["passed"]=totals["tests"]-totals["skipped"]
    return dict(status="COMPLETE" if cuda else "CPU_ONLY",counts=totals,
                expected_cuda_inclusive=1636)


def report_run(folder):
    folder=Path(folder)
    lines=["# P4 candidate W0-W2 local pilot","",
           "Reference source: "+PIN,
           "No R1 promotion. Timings are a screening baseline, not a speedup claim.","",
           "Runner exit status: "+((folder/"exit_status.txt").read_text().strip() if (folder/"exit_status.txt").exists() else "unknown"),
           "Requested stages: "+((folder/"requested_stages.txt").read_text().strip().replace("\n",", ") if (folder/"requested_stages.txt").exists() else "unknown"),""]
    rows=[]
    if not (folder/"regression"/"w0.json").exists() and (folder/"regression"/"w0.xml").exists():
        lines.extend(["## W0 — gate did not complete", "Recorded JUnit counts: "+str(junit_totals(folder/"regression"/"w0.xml")), ""])
    for path in sorted(folder.glob("regression/*.json"))+sorted(folder.glob("correctness/*.json"))+sorted(folder.glob("timings/w2_*.json")):
        d=json.loads(path.read_text())
        lines.append("## "+path.stem)
        lines.append("Status: "+d["status"])
        if "counts" in d:
            lines.append("Regression counts: "+str(d["counts"]))
        if "cases" in d:
            lines.append("Completed cases: "+str(sum(r["status"]=="COMPLETE" for r in d["cases"].values()))+"/"+str(len(d["cases"])))
        for key,row in d.get("cases",{}).items():
            if "summary" in row:
                s=row["summary"]
                lines.append("- "+key+": "+f'{s["median_seconds"]:.4f} s median ({s["min_seconds"]:.4f}–{s["max_seconds"]:.4f} s), n={s["n"]}, relative range {s["relative_range"]:.1%}; extend recommended: {s["extend_recommended"]}')
                phases=row["diagnostic"]["phase_seconds"]
                phase_summary={name:sum(values) for name,values in phases.items()}
                mb=s["peak_allocated_bytes"]
                mem_text="not applicable" if mb is None else f"{mb/2**20:.1f} MiB"
                lines.append(f'  - {s["samples_per_second"]:.2f} samples/s; peak allocated GPU memory: {mem_text}')
                lines.append("  - Synchronized diagnostic phases (nested): "+", ".join(f"{name}={value:.4f} s" for name,value in phase_summary.items()))
                rows.append(dict(device=d["device"],case=key,**s,
                    diagnostic_forward_seconds=phase_summary.get("forward"),
                    diagnostic_hidden_seconds=phase_summary.get("hidden_recurrence_within_forward"),
                    diagnostic_spiking_readout_seconds=phase_summary.get("spiking_readout_within_forward"),
                    diagnostic_gradient_seconds=phase_summary.get("manual_gradient",phase_summary.get("backward")),
                    diagnostic_optimizer_seconds=phase_summary.get("optimizer_step"),
                    diagnostic_batch_integrity_seconds=phase_summary.get("batch_integrity"),
                    diagnostic_update_integrity_seconds=phase_summary.get("update_integrity")))
        for error in d.get("errors",[]):
            lines.extend(["","Failure:","", "    "+error.replace("\n","\n    ")])
        lines.append("")
    lines.extend(["## Interpretation","",
                  "W0 uses the pinned full suite; prior P3 production probes are not redundantly rerun.",
                  "W1 snapshots compare exact hashes/values within device/dtype, not across them.",
                  "W2 timing includes native DataLoader, integrity checks, training and metric aggregation; excludes model setup and data preparation.",
                  "Diagnostic phase times are synchronized and instrumented; do not sum them into the minimally timed wall time.",
                  "CPU RSS/HWM is process-level; CUDA peaks describe each measured arm. GPU memory is null on CPU.",
                  "A relative range above 10% flags a targeted follow-up, not a confidence interval. Three repeats are a pilot.",
                  "No actual held-out rasterization/evaluation, W3-W6, profiler traces, architecture efficacy or optimization claims."])
    (folder/"report.md").write_text("\n".join(lines)+"\n")
    if rows:
        with (folder/"timings"/"summary.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("preflight","W0","W1","W2","report"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda:0"),default="cpu")
    parser.add_argument("--devices",nargs="+",choices=("cpu","cuda:0"),default=["cpu","cuda:0"])
    parser.add_argument("--trusted-encoded",type=Path)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--case",choices=MODES)
    parser.add_argument("--junit",type=Path)
    parser.add_argument("--baseline-manifest",type=Path)
    args=parser.parse_args()
    args.output=args.output.resolve()
    if args.stage=="report":
        report_run(args.output)
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.repeats<3:
        parser.error("Use at least three measured W2 repetitions")
    identity=source_identity()
    load_modules()
    configure()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.stage=="preflight":
        env=environment()
        available="cuda:0" not in args.devices or env["cuda_available"]
        save(args.output,dict(status="COMPLETE" if available else "FAILED",identity=identity,environment=env,
                              requested_devices=args.devices,repeats=args.repeats,
                              workload_manifest=dict(W1=cases_w1(),W2=cases_w2()),
                              trusted_encoded=str(args.trusted_encoded) if args.trusted_encoded else None))
        if not available:
            raise RuntimeError("CUDA unavailable; no fallback")
        if args.baseline_manifest is not None:
            baseline=json.loads(args.baseline_manifest.read_text())
            require_exact(baseline["identity"],identity)
            # Runtime GPU utilization/free memory changes; package/source and
            # execution policy must not change during the campaign.
            require_exact({k:v for k,v in baseline["environment"].items() if k!="gpu_status"},
                          {k:v for k,v in env.items() if k!="gpu_status"})
    elif args.stage=="W0":
        if args.junit is None: parser.error("W0 needs --junit")
        save(args.output,check_junit(args.junit,torch.cuda.is_available()))
    else:
        if args.stage=="W2" and args.trusted_encoded is None:
            parser.error("W2 needs explicitly trusted audited --trusted-encoded")
        run_workload(args,identity)


if __name__=="__main__":
    main()
