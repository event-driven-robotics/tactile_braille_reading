"""Independent M5a evidence gate: exact accepted M4b science before each next arm."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

MODES = ("bellec","frenkel")
PROTOCOLS = ("lightweight","memory","profile")
ARCHIVE_SHA = "fefd56a2865c6bb643940ba8308e69e6dcb8ea4238e8f81539059c4d0ab5b423"
MEMORY_SHA = {
    "bellec":"5d7d3bd634694d4fc1767c184465fa07c80cb640369eae73a6e326cd424fc250",
    "frenkel":"879529aa078e17fa1d2443eaf2d4aa54a95c98a849432012fc6b3428dd582b2d",
}
WINDOW = list(range(1024,1056))
MAX_BYTES = 32*1024*1024
MAX_EVENTS = 250000
K = 1048576
LABELS = {
    "hidden": ["hidden_entry","hidden_initialized","hidden_loop_entry",
               "hidden_loop_complete","hidden_raw_check_entry","hidden_raw_check_accepted",
               "hidden_synaptic_check_accepted","hidden_refractory_published",
               "hidden_clamp_published","hidden_threshold_published","hidden_exit"],
    "eligibility": ["eligibility_entry","eligibility_state_init_entry",
                    "eligibility_loop_entry","eligibility_loop_complete",
                    "eligibility_finalized","eligibility_exit"],
    "forward": ["forward_input_projection_entry","forward_input_projection_complete",
                "forward_hidden_entry","forward_readout_projection_entry",
                "forward_readout_projection_complete","forward_readout_recurrence_entry",
                "forward_readout_recurrence_complete","forward_readout_stack_entry",
                "forward_softmax_entry","forward_softmax_complete","forward_activity_entry",
                "forward_activity_accepted","forward_exit"],
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def extract(archive,out):
    assert digest(archive.read_bytes()) == ARCHIVE_SHA, "Wrong accepted M4b archive"
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        members = {n.removeprefix("./"):n for n in z.namelist()}
        assert len(members) == len(z.namelist()) == 62
        raw = z.read(members["SHA256SUMS"])
        manifest = {}
        for line in raw.decode().splitlines():
            sha,name = line.split(None,1)
            name = name.removeprefix("*").removeprefix("./")
            assert name not in manifest and name in members
            assert len(sha) == 64 and digest(z.read(members[name])) == sha
            manifest[name] = sha
        assert len(manifest) == 61 and set(manifest) == set(members)-{"SHA256SUMS"}
        for mode in MODES:
            name = f"memory_{mode}_candidate.json"
            data = z.read(members[name])
            assert digest(data) == MEMORY_SHA[mode]
            (out/f"accepted_{name}").write_bytes(data)
        assert z.read(members["exit_status.txt"]).strip() == b"0"
        (out/"accepted_m4b_SHA256SUMS.txt").write_bytes(raw)
    (out/"accepted_m4b_archive_identity.txt").write_text(
        f"{ARCHIVE_SHA}  {archive.name}\n61/61 unique manifest entries verified\n")
    print("PASS accepted M4b archive identity, CRC and 61/61 hashes")


def finite(x):
    return isinstance(x,(int,float)) and math.isfinite(x)


def timing(row):
    t = row["timing"]
    assert finite(t["train_wall_seconds"]) and t["train_wall_seconds"] > 0
    assert finite(t["train_cpu_seconds"]) and t["train_cpu_seconds"] > 0
    assert finite(t["builder_wall_seconds"]) and t["builder_wall_seconds"] > 0
    assert len(t["raw_batch_seconds"]) == 1 and len(t["raw_batch_seconds"][0]) == 2
    assert all(finite(v) and v > 0 for v in t["raw_batch_seconds"][0])
    assert t["raw_native_metrics"]["timing_batch_count"] == [2]
    assert t["samples_per_second"] == 256/t["train_wall_seconds"]
    return t


def local_intervals(m5,profile):
    samples = m5["samples"]
    groups = ("hidden","eligibility","forward") if profile else ("hidden","eligibility")
    assert len(samples) == (60 if profile else 34)
    assert len(m5["intervals"]) == (54 if profile else 30)
    assert all(s["group"] in groups and s["batch"] in (1,2) for s in samples)
    if profile:
        assert all(b["host_ns"] >= a["host_ns"] for a,b in zip(samples,samples[1:]))
    else:
        for a,b in zip(samples,samples[1:]):
            for k in ("allocated","reserved"):
                assert b["peak_"+k] >= a["peak_"+k]
    pairs = []
    for batch in (1,2):
        for group in groups:
            seq = [s for s in samples if s["batch"]==batch and s["group"]==group]
            assert [s["phase"] for s in seq] == LABELS[group]
            pairs.extend((a,b) for a,b in zip(seq,seq[1:]))
    for (a,b),i in zip(pairs,m5["intervals"]):
        assert (i["batch"],i["group"],i["start"],i["end"]) == (
            a["batch"],a["group"],a["phase"],b["phase"])
        if profile:
            assert i["host_elapsed_seconds"] == (b["host_ns"]-a["host_ns"])/1e9
            assert finite(i["gpu_stream_elapsed_ms"]) and i["gpu_stream_elapsed_ms"] >= 0
        else:
            for k in ("allocated","reserved"):
                peak = "peak_"+k
                assert a[peak] >= a[k] and b[peak] >= b[k] and b[peak] >= a[peak]
                upper = b[peak]
                lower = upper if upper > a[peak] else max(a[k],b[k])
                assert i[k+"_peak_bounds"] == dict(lower=lower,upper=upper,exact=lower==upper)
    return pairs


def check_memory(row,ref):
    assert row["scientific"] == ref["scientific"]
    assert len(row["batches"]) == len(ref["batches"]) == 2
    for batch,old in zip(row["batches"],ref["batches"]):
        assert batch["logical_bytes"] == old["logical_bytes"]
        assert batch["distinct_storage_bytes"] == old["distinct_storage_bytes"] == 68198400
        assert batch["hidden_writes"] == old["hidden_writes"] == 7400
        assert batch["prior_alive"] == old["prior_alive"]
        for calls in (batch["network_predicates"],batch["returned_activity"]["predicates"]):
            assert len(calls) == 7
            large = [c for c in calls if c["n"] > K]
            assert sorted(c["n"] for c in large) == [2841600,2841600,5683200,5683200]
            assert all(c["regions"] == [[i,min(K,c["n"]-i)] for i in range(0,c["n"],K)]
                       for c in large)
            assert all(c["regions"] == [[0,c["n"]]] for c in calls if c["n"] <= K)
    assert row["batches"][1]["prior_alive"] == [False]*4
    assert len(row["input_aliases"]) == 2
    assert all(v["same_object"] and v["same_storage"] and v["logical_bytes"] == 45465600
               for v in row["input_aliases"])
    assert len(row["transaction"]) == 68 and len(row["transaction_bounds"]) == 67
    for batch in (1,2):
        marks = {v["phase"]:v for v in row["transaction"] if v["batch"]==batch}
        assert marks["returned_activity_accepted"]["last_forward_alive"] == [True]*4
        assert marks["history_unpack_complete"]["last_forward_alive"] == [True,True,True,False]
        assert marks["handoff_cleanup_complete"]["last_forward_alive"] == [False,False,True,False]
        assert not marks["handoff_cleanup_complete"]["input_alive"]
        assert marks["m1_cleanup_complete"]["last_forward_alive"] == [False]*4
    m5 = row["m5a"]
    pairs = local_intervals(m5,False)
    assert not m5["windows"]
    samples = m5["samples"]
    exit = row["measurements"]["train_exit"]
    for s in samples:
        for k in ("allocated","reserved"):
            assert 0 <= s[k] <= s["peak_"+k] <= exit["peak_"+k]
    for batch in (1,2):
        hidden = {v["phase"]:v for v in samples if v["batch"]==batch and v["group"]=="hidden"}
        rec = hidden["hidden_loop_complete"]["loop_records"]
        for name,logical in (("integrity_flags",3700),("synaptic_flags",3700),
                             ("refractory_steps",5683200),("clamp_steps",5683200)):
            assert rec[name]["cuda:0"]["tensors"] == 3700
            assert rec[name]["cuda:0"]["logical_bytes"] == logical
        assert rec["threshold_steps"]["cpu"]["tensors"] == 3700
        assert rec["threshold_steps"]["cpu"]["logical_bytes"] == 14800
        for name in ("membrane","spikes"):
            assert rec[name]["cuda:0"]["tensors"] == 1
            assert rec[name]["cuda:0"]["logical_bytes"] == 22732800
        if batch == 2:
            for label in LABELS["hidden"][:7]:
                assert all(hidden[label]["previous_still_attribute"].values())
            assert hidden["hidden_refractory_published"]["previous_still_attribute"] == {
                "refractory_rec":False,"clamp_rec":True,"threshold_rec":True}
            assert hidden["hidden_clamp_published"]["previous_still_attribute"] == {
                "refractory_rec":False,"clamp_rec":False,"threshold_rec":True}
            assert not any(hidden["hidden_threshold_published"]["previous_still_attribute"].values())
    whole = exit["peak_allocated"]
    intervals = [i for (a,b),i in zip(pairs,m5["intervals"])
                 if a["peak_allocated"] < whole == b["peak_allocated"]]
    return dict(scientific_exact=True,train_peak_allocated=whole,
                train_peak_reserved=exit["peak_reserved"],
                reproduces_m4b_peaks=(whole==156176896 and exit["peak_reserved"]==169869312),
                first_final_peak_intervals=intervals,localization=m5,
                native_timing_diagnostic_only=row["raw_native_timing"])


def check_profile(row,out):
    t = timing(row)
    assert len(row["phase_timing"]) == 65
    m5 = row["m5a"]
    local_intervals(m5,True)
    windows = m5["windows"]
    assert [w["group"] for w in windows] == ["hidden","eligibility"]
    result = []
    for w in windows:
        assert w["batch"] == 2 and w["timesteps"] == WINDOW and w["status"] == "complete"
        assert w["enter_host_ns"] >= 0 and w["exit_host_ns"] >= 0
        path = out/w["raw_event_file"]
        assert path.parent == out and path.stat().st_size <= MAX_BYTES
        raw = read(path)
        assert raw["window"] == w
        assert 0 < len(raw["events"]) == w["event_count"] <= MAX_EVENTS
        assert sum("CUDA" in v["device_type"].upper() for v in raw["events"]) == w["cuda_event_count"] > 0
        assert any(v["name"]=="M5a::"+w["group"]+"_step" and v["count"]==32
                   for v in w["operator_averages"])
        summary_path = path.with_name(path.stem+"_summary.json")
        assert read(summary_path) == w
        result.append(dict(group=w["group"],batch=2,timesteps=w["timesteps"],
                           event_count=w["event_count"],cuda_event_count=w["cuda_event_count"],
                           raw_event_file=path.name,raw_event_sha256=digest(path.read_bytes()),
                           operator_averages=w["operator_averages"],
                           enter_host_ns=w["enter_host_ns"],exit_host_ns=w["exit_host_ns"]))
    return dict(final_science_exact=True,timing_diagnostic_only=t,
                outer_phase_timing=row["phase_timing"],localization=m5,profiles=result)


def check(out,mode,protocol):
    ref = read(out/f"accepted_memory_{mode}_candidate.json")
    assert digest((out/f"accepted_memory_{mode}_candidate.json").read_bytes()) == MEMORY_SHA[mode]
    row = read(out/f"{protocol}_{mode}.json")
    assert row["mode"] == mode and row["arm"] == "candidate"
    if protocol == "memory":
        result = check_memory(row,ref)
    else:
        final = {k:v for k,v in ref["scientific"].items() if k not in ("forwards","steps")}
        assert row["scientific_final"] == final, (mode,protocol,"final science mismatch")
        if protocol == "lightweight":
            assert row["protocol"] == "lightweight" and not row["phase_timing"]
            assert "m5a" not in row
            result = dict(final_science_exact=True,primary_timing=timing(row))
        else:
            assert row["protocol"] == "diagnostic"
            result = check_profile(row,out)
    print("PASS",mode,protocol,"accepted M4b science and protocol evidence")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--accepted-archive",type=Path)
    parser.add_argument("--mode",choices=MODES)
    parser.add_argument("--protocol",choices=PROTOCOLS)
    parser.add_argument("--final",action="store_true")
    args = parser.parse_args()
    if args.accepted_archive is not None:
        extract(args.accepted_archive,args.out)
    elif args.final:
        modes = {m:{p:check(args.out,m,p) for p in PROTOCOLS} for m in MODES}
        summary = dict(modes=modes,arms=6,profile_windows=4,steps_per_window=32,
                       accepted_m4b_archive_sha256=ARCHIVE_SHA,
                       disposition="Evidence review required; no production candidate, no practical screen, no runtime effect claim.")
        (args.out/"m5a_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
        for mode,v in modes.items():
            print(mode,"whole allocated/reserved",v["memory"]["train_peak_allocated"],
                  v["memory"]["train_peak_reserved"],"reproduced",v["memory"]["reproduces_m4b_peaks"],
                  "lightweight seconds",v["lightweight"]["primary_timing"]["train_wall_seconds"])
        print("PASS all six arms, four bounded windows; stop at evidence review")
    else:
        assert args.mode is not None and args.protocol is not None
        check(args.out,args.mode,args.protocol)


if __name__ == "__main__":
    main()
