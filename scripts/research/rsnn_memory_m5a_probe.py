"""M5a: isolated observation of immutable M4b; no optimized candidate."""
import argparse
import ast
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import weakref

import torch

from scripts.research import rsnn_memory_m4b_probe as memory_probe
from scripts.research import rsnn_memory_m4b_timing as timing_probe
from utils import neuron_models as nm, train_snn as training, snn

BASE = "64ebb7a1ced1fdc20a89d13c3dd2ed28ca9d8020"
BLOBS = {
    "utils/neuron_models.py": "be5c748572667f05556f48416232e8c7a7354b9c",
    "utils/train_snn.py": "77291cea62f5529f720bc767f6ec2428217d67c7",
    "utils/snn.py": "e1440d40243cff8b8679a67ff3ee573203cebd68",
}
WINDOW = range(1024, 1056)
MAX_EVENTS = 250000
MAX_BYTES = 32 * 1024 * 1024
ATTRS = ("refractory_rec", "clamp_rec", "threshold_rec")
CALLBACKS = {"_m5_mark", "_m5_records", "_m5_state", "_m5_begin", "_m5_end", "_m5_region"}
INSERTIONS = json.loads(Path(__file__).with_name("rsnn_memory_m5a_insertions.json").read_text())


def blob(source):
    raw = source.encode("utf-8")
    return hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()


def instrument(path, reference, profile):
    src = (reference / Path(path).name).read_text(encoding="utf-8")
    assert blob(src) == BLOBS[path], path
    assert Path(path).read_text(encoding="utf-8") == src, path
    lines = src.splitlines(keepends=True)
    by_line = {}
    for item in INSERTIONS[path]:
        if profile or not item["profile"]:
            by_line.setdefault(item["line"], []).append(item["code"])
    assert all(0 <= i < len(lines) for i in by_line)
    changed = "".join("".join(by_line.get(i, []))+line for i,line in enumerate(lines))
    assert "".join(line for line in changed.splitlines(keepends=True)
                   if not line.lstrip().startswith("_m5_")) == src

    class Strip(ast.NodeTransformer):
        def visit_Expr(self, node):
            call = node.value
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id in CALLBACKS):
                return None
            return self.generic_visit(node)

    assert ast.dump(Strip().visit(ast.parse(changed))) == ast.dump(ast.parse(src))
    compile(changed, path, "exec")
    return ast.parse(changed)


def selected_code(tree, name, class_name=None, extras=()):
    body = tree.body
    if class_name is not None:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef)
                    and n.name == class_name)
    main = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    extra = [next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == k)
             for k in extras]
    return compile(ast.Module(body=[*extra, main], type_ignores=[]),
                   f"<M5a verified {name}>", "exec")


def codes(reference, profile):
    n = instrument("utils/neuron_models.py", reference, profile)
    t = instrument("utils/train_snn.py", reference, profile)
    s = instrument("utils/snn.py", reference, profile)
    return {
        "hidden": selected_code(n, "compute_activity", "recurrent_layer",
                                ("_step_manual_recurrent",) if profile else ()),
        "eligibility": selected_code(t, "grads_batch", extras=("_step_eprop",) if profile else ()),
        "forward": selected_code(s, "run_snn") if profile else None,
    }


def storage_summary(values):
    """Metadata only; no tensor, view or storage objects survive this call."""
    if isinstance(values, torch.Tensor):
        values = (values,)
    if values is None:
        values = ()
    counts = {}
    storages = set()
    for tensor in values:
        if tensor is None:
            continue
        assert isinstance(tensor, torch.Tensor)
        device = str(tensor.device)
        row = counts.setdefault(device, dict(tensors=0, logical_bytes=0, distinct_storage_bytes=0))
        row["tensors"] += 1
        row["logical_bytes"] += tensor.numel()*tensor.element_size()
        storage = tensor.untyped_storage()
        key = (device, storage.data_ptr(), storage.nbytes())
        if key not in storages:
            storages.add(key)
            row["distinct_storage_bytes"] += storage.nbytes()
    return counts


def bounds(a, b, kind):
    peak = "peak_"+kind
    assert b[peak] >= a[peak] and a[peak] >= a[kind] and b[peak] >= b[kind]
    upper = b[peak]
    lower = upper if upper > a[peak] else max(a[kind], b[kind])
    return dict(lower=lower, upper=upper, exact=lower == upper)


class Observer:
    def __init__(self, profile, out):
        self.profile = profile
        self.out = out
        self.calls = dict(hidden=0, eligibility=0, forward=0)
        self.rows = []
        self.events = []
        self.previous = {}
        self.current = {}
        self.windows = []
        self.active = None
        self.scope = None

    def snapshot(self):
        if self.profile:
            event = torch.cuda.Event(enable_timing=True)
            host = time.perf_counter_ns()
            event.record(torch.cuda.current_stream())
            return dict(host_ns=host), event
        torch.cuda.synchronize()
        return dict(allocated=torch.cuda.memory_allocated(),
                    reserved=torch.cuda.memory_reserved(),
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved()), None

    def mark(self, label, model=None):
        group = label.split("_", 1)[0]
        if label in ("hidden_entry", "eligibility_entry", "forward_input_projection_entry"):
            self.calls[group] += 1
        batch = self.calls[group]
        assert batch in (1, 2), (group, batch)
        row, event = self.snapshot()
        row.update(phase=label, group=group, batch=batch)
        if model is not None and not self.profile:
            if label == "hidden_entry":
                self.previous = {k: (None if getattr(model, k, None) is None
                                     else weakref.ref(getattr(model, k))) for k in ATTRS}
                self.current = {}
            row["previous_alive"] = {k: r is not None and r() is not None
                                     for k,r in self.previous.items()}
            row["previous_still_attribute"] = {
                k: r is not None and r() is not None and r() is getattr(model,k,None)
                for k,r in self.previous.items()}
            row["layer_records"] = {k: storage_summary(getattr(model,k,None)) for k in ATTRS}
            if label.endswith("_published"):
                key = {"hidden_refractory_published":"refractory_rec",
                       "hidden_clamp_published":"clamp_rec",
                       "hidden_threshold_published":"threshold_rec"}[label]
                value = getattr(model,key)
                assert isinstance(value, torch.Tensor)
                assert not row["previous_still_attribute"][key]
                self.current[key] = weakref.ref(value)
            if label in ("hidden_threshold_published","hidden_exit"):
                assert all(r() is getattr(model,k) for k,r in self.current.items())
            if batch == 2 and label in ("hidden_entry", "hidden_loop_complete",
                                        "hidden_raw_check_entry", "hidden_raw_check_accepted",
                                        "hidden_synaptic_check_accepted"):
                assert all(row["previous_still_attribute"].values())
        self.rows.append(row)
        if event is not None:
            self.events.append(event)
        return row

    def records(self, label, model, integrity, synaptic, refractory, clamp, threshold, membrane, spikes):
        row = self.mark(label, model)
        if not self.profile:
            groups = dict(integrity_flags=integrity, synaptic_flags=synaptic,
                          refractory_steps=refractory, clamp_steps=clamp,
                          threshold_steps=threshold, membrane=membrane, spikes=spikes)
            assert all(len(groups[k]) == 3700 for k in (
                "integrity_flags","synaptic_flags","refractory_steps","clamp_steps","threshold_steps"))
            row["loop_records"] = {k: storage_summary(v) for k,v in groups.items()}

    def state(self, label, state):
        row = self.mark(label)
        if not self.profile:
            row["eligibility_state"] = {
                "derivatives": storage_summary(state.state_derivative_traces),
                "filtered": storage_summary(state.filtered_eligibility_traces),
                "readout": storage_summary(state.filtered_hidden_spikes),
                "previous_spikes": storage_summary(state.previous_hidden_spikes),
                "previous_surrogate": storage_summary(state.psi_prev),
            }

    def close_scope(self):
        if self.scope is not None:
            self.scope.__exit__(None,None,None)
            self.scope = None

    def region(self, name):
        if self.active is None:
            return
        self.close_scope()
        self.scope = torch.profiler.record_function("M5a::"+name)
        self.scope.__enter__()

    def begin(self, group, t):
        if self.calls[group] != 2 or t not in WINDOW:
            return
        assert self.profile
        if t == WINDOW.start:
            assert self.active is None
            prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False, profile_memory=True, with_stack=False)
            started = time.perf_counter_ns()
            prof.__enter__()
            self.active = dict(group=group, batch=2, timesteps=[], profiler=prof,
                               enter_host_ns=time.perf_counter_ns()-started)
        assert self.active is not None and self.active["group"] == group
        self.active["timesteps"].append(t)
        self.region(group+"_step")

    def end(self, group, t):
        if self.calls[group] != 2 or t not in WINDOW:
            return
        assert self.active["group"] == group and self.active["timesteps"][-1] == t
        self.close_scope()
        if t == WINDOW.stop-1:
            window = self.active
            assert window["timesteps"] == list(WINDOW)
            started = time.perf_counter_ns()
            self.active = None
            window["profiler"].__exit__(None,None,None)
            window["exit_host_ns"] = time.perf_counter_ns()-started
            self.windows.append(window)

    def abort(self):
        if self.active is not None:
            self.close_scope()
            self.active["profiler"].__exit__(None,None,None)
            self.active = None

    def callbacks(self):
        return dict(_m5_mark=self.mark, _m5_records=self.records, _m5_state=self.state,
                    _m5_begin=self.begin, _m5_end=self.end, _m5_region=self.region)

    def write_profiles(self):
        summaries = []
        assert [w["group"] for w in self.windows] == ["hidden","eligibility"]
        for w in self.windows:
            prof = w["profiler"]
            events = prof.events()
            averages = []
            numeric = ("count","cpu_time_total","self_cpu_time_total","device_time_total",
                       "self_device_time_total","cpu_memory_usage","self_cpu_memory_usage",
                       "device_memory_usage","self_device_memory_usage")
            for ev in prof.key_averages():
                averages.append(dict(name=ev.key, **{k:getattr(ev,k) for k in numeric
                                                    if hasattr(ev,k)}))
            meta = {k:v for k,v in w.items() if k != "profiler"}
            meta["event_count"] = len(events)
            meta["operator_averages"] = averages
            name = self.out.with_name(self.out.stem+"_"+w["group"]+"_operators.json")
            meta["raw_event_file"] = name.name
            meta["status"] = "limit_or_incomplete"
            summary_path = name.with_name(name.stem+"_summary.json")
            summary_path.write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
            assert 0 < len(events) <= MAX_EVENTS
            assert any(a["name"] == "M5a::"+w["group"]+"_step" and a["count"] == len(WINDOW)
                       for a in averages), "Missing recorded step scopes"
            rows = []
            for ev in events:
                row = dict(name=ev.name, device_type=str(ev.device_type))
                for k in (*numeric,"id","thread","device_index","is_async","is_legacy"):
                    v = getattr(ev,k,None)
                    if isinstance(v,(int,float,bool,str)):
                        row[k] = v
                tr = getattr(ev,"time_range",None)
                if tr is not None:
                    row["start_us"],row["end_us"] = tr.start,tr.end
                row["kernels"] = [dict(name=k.name,device=k.device,duration_us=k.duration)
                                  for k in getattr(ev,"kernels",())]
                rows.append(row)
            cuda_events = sum("CUDA" in v["device_type"].upper() for v in rows)
            meta["cuda_event_count"] = cuda_events
            assert cuda_events > 0, "Profiler did not return CUDA device events"
            meta["status"] = "complete"
            payload = json.dumps(dict(window=meta,events=rows),allow_nan=False,
                                 separators=(",",":"))+"\n"
            assert len(payload.encode("utf-8")) <= MAX_BYTES
            name.write_text(payload)
            summary_path.write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
            summaries.append(meta)
        return summaries

    def finish(self):
        assert self.calls["hidden"] == self.calls["eligibility"] == 2
        expected = {
            "hidden": ["hidden_entry","hidden_initialized","hidden_loop_entry",
                       "hidden_loop_complete","hidden_raw_check_entry","hidden_raw_check_accepted",
                       "hidden_synaptic_check_accepted","hidden_refractory_published",
                       "hidden_clamp_published","hidden_threshold_published","hidden_exit"],
            "eligibility": ["eligibility_entry","eligibility_state_init_entry",
                            "eligibility_loop_entry","eligibility_loop_complete",
                            "eligibility_finalized","eligibility_exit"],
        }
        if self.profile:
            assert self.calls["forward"] == 2
            expected["forward"] = ["forward_input_projection_entry","forward_input_projection_complete",
                "forward_hidden_entry","forward_readout_projection_entry",
                "forward_readout_projection_complete","forward_readout_recurrence_entry",
                "forward_readout_recurrence_complete","forward_readout_stack_entry",
                "forward_softmax_entry","forward_softmax_complete","forward_activity_entry",
                "forward_activity_accepted","forward_exit"]
            torch.cuda.synchronize()
            assert len(self.events) == len(self.rows)
        intervals = []
        for batch in (1,2):
            for group, labels in expected.items():
                indices = [i for i,row in enumerate(self.rows)
                           if row["batch"] == batch and row["group"] == group]
                assert [self.rows[i]["phase"] for i in indices] == labels
                for i,j in zip(indices,indices[1:]):
                    a,b = self.rows[i],self.rows[j]
                    row = dict(batch=batch,group=group,start=a["phase"],end=b["phase"])
                    if self.profile:
                        row.update(host_elapsed_seconds=(b["host_ns"]-a["host_ns"])/1e9,
                                   gpu_stream_elapsed_ms=self.events[i].elapsed_time(self.events[j]))
                        assert row["host_elapsed_seconds"] >= 0 and row["gpu_stream_elapsed_ms"] >= 0
                    else:
                        for k in ("allocated","reserved"):
                            row[k+"_peak_bounds"] = bounds(a,b,k)
                    intervals.append(row)
        return dict(samples=self.rows,intervals=intervals,
                    windows=self.write_profiles() if self.profile else [],
                    note="Coarse stream elapsed includes host gaps; profiler enter/exit may synchronize; no per-step explicit synchronization. Memory peaks are uninterrupted.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir",type=Path,required=True)
    parser.add_argument("--protocol",choices=("static","memory","profile"),required=True)
    parser.add_argument("--mode",choices=("bellec","frenkel"))
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.protocol == "static":
        for profile in (False,True):
            codes(args.reference_dir,profile)
            print("PASS exact source, reverse, AST and compile",profile)
        assert torch.profiler.ProfilerActivity.CPU in torch.profiler.supported_activities()
        assert torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities()
        print("PASS profiler advertises CPU and CUDA support")
        return
    assert args.mode is not None and args.out is not None
    profile = args.protocol == "profile"
    compiled = codes(args.reference_dir,profile)
    obs = Observer(profile,args.out)

    def wrapped(group,module,name):
        def invoke(*a,**kw):
            # Bind after the accepted M4b harness installs its nested wrappers.
            ns = dict(vars(module),**obs.callbacks())
            exec(compiled[group],ns)
            out = ns[name](*a,**kw)
            obs.mark(group+"_exit", a[0] if group == "hidden" else None)
            return out
        return invoke

    old_argv = sys.argv
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(nm.recurrent_layer,"compute_activity",
                wrapped("hidden",nm,"compute_activity")))
            stack.enter_context(patch.object(training,"grads_batch",
                wrapped("eligibility",training,"grads_batch")))
            if profile:
                stack.enter_context(patch.object(training,"run_snn",
                    wrapped("forward",snn,"run_snn")))
            sys.argv = [old_argv[0],"--reference",str(args.reference_dir/"baseline_m4b_train_snn.py"),
                        "--arm","candidate","--mode",args.mode,"--out",str(args.out)]
            if profile:
                sys.argv += ["--protocol","diagnostic"]
                timing_probe.main()
            else:
                memory_probe.main()
        row = json.loads(args.out.read_text())
        row["m5a"] = obs.finish()
        args.out.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    finally:
        sys.argv = old_argv
        obs.abort()


if __name__ == "__main__":
    main()
