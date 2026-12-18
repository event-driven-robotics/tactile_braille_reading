#!/usr/bin/env python3
"""RI exact-first acceptance: short synthetic CPU/CUDA captures, no campaigns."""
import argparse
import ast
from contextlib import ExitStack
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import traceback
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import rsnn_n1_validation as n1

p4, d, a, ROOT = n1.p4, n1.d, n1.a, n1.ROOT
BASE = "bb3f1d4dc67944a10761acd9b858e237a98a2367"
RESEARCH = "19981c385272f195758cd03a7fcde4805242720d"
PROBE = "scripts/research/rsnn_research_integration_validation.py"
DEVICES = ("cpu", "cuda:0")
BUDGET = dict(pairs=64, executions=100, updates=300)
BASELINE_TESTS = 1935
# E2: operator-local baseline qualification on HomeStation, accepted 2026-12-18.
HOME_ENV_HASHES = {
    "pyproject.toml": "4a82d5d6157c9f1887676e61a3491f0d9b8034eae3c6298802ce80358f774ffc",
    "poetry.lock": "c218f70f0589378f769c8d401ec74822c843e652c8bef595c4226741e6041328",
    "environment.txt": "a916eb51a49d72e96d79791bb0ea73249e56ed0ecb0daee17cf744097f22b26d",
}
HOME_QUALIFICATION_SHA = "d5d11e25382642f4ca9a98e6f862421f45ef3df5ad34229a19310164cfa179a8"
HOME_BASELINE_IDS_SHA = "046eea7ac4a52d8cb20f731dcce3d4afb5dc1c7be0abf265a748f0adbe029abc"
PROTECTED = (
    "utils/snn.py", "utils/neuron_models.py", "utils/rsnn_rng.py",
    "utils/rsnn_integrity.py", "utils/rsnn_checkpoint.py",
    "utils/rsnn_connectivity.py", "utils/rsnn_trace.py",
    "utils/encoding_provenance.py", ".github/workflows/health-check.yml",
    ".github/scripts/check_clamp_boundary.py", "poetry.lock", "requirements.txt",
    "pyproject.toml", "pytest.ini",
)
SAMPLE = (
    "linear_binary_filtered", "bptt_linear_float64",
    "exponential_unquantized_filtered", "bptt_exponential_float64",
    "bellec_float32", "bellec_c2", "frenkel_float32", "frenkel_c4",
)
GRADIENT = SAMPLE[:4]
COMBINED = ("bptt_linear_float64", "exponential_unquantized_filtered")
VARIANTS = {"off": None, "sample": SAMPLE, "gradient": GRADIENT, "combined": COMBINED}
OLD_GRADS_KEYWORDS = {"x", "yo", "yt", "thr", "v", "z", "w_in", "w_rec", "w_out"}


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def cases():
    rows = {name: dict(config, metric="expected_accuracy")
            for name, config in n1.cases().items()}
    require(len(rows) == 18, "Unexpected N1 fixture matrix")
    require(set(SAMPLE) <= rows.keys() and set(COMBINED) <= set(GRADIENT),
            "Unknown instrumentation case")
    require({(rows[k]["mode"], rows[k]["dtype"]) for k in SAMPLE} ==
            {(mode, dtype) for mode in p4.MODES for dtype in ("float32", "float64")},
            "Incomplete four-mode precision capture matrix")
    return rows


def variant_cases(variant):
    configs = cases()
    return configs if variant == "off" else {k: configs[k] for k in VARIANTS[variant]}


def git_bytes(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def tracked(rev):
    entries = {}
    for entry in git_bytes("ls-tree", "-r", "-z", rev).split(b"\0"):
        if entry:
            header, name = entry.split(b"\t", 1)
            mode, kind, blob = header.split()
            require(kind == b"blob", "Unexpected non-blob tracked entry")
            entries[os.fsdecode(name)] = (mode, blob.decode())
    return entries


def verify_tree(root, entries):
    result = {}
    for name, (mode, blob) in entries.items():
        path = root / name
        raw = os.fsencode(os.readlink(path)) if mode == b"120000" else path.read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        require(actual == blob, "Tracked blob mismatch: " + name)
        result[name] = hashlib.sha256(raw).hexdigest()
    return result


def export(rev, folder):
    folder.mkdir()
    with subprocess.Popen(["git", "-C", str(ROOT), "archive", "--format=tar", rev],
                          stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            archive.extractall(folder, filter="data")
        require(proc.wait() == 0, "Pinned archive failed")
    return verify_tree(folder, tracked(rev))


def baseline_ids_sha(ids):
    require(len(ids) == len(set(ids)) == BASELINE_TESTS,
            "Baseline test count or uniqueness differs")
    return hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode("utf-8")).hexdigest()


def qualified_environment(directory, archive):
    """Require the exact accepted E2 inputs and live installed environment."""
    directory, archive = directory.resolve(), archive.resolve()
    require(Path(sys.prefix).resolve() == (directory / ".venv").resolve(),
            "Use the qualified Poetry virtualenv interpreter")
    require(sys.version_info[:3] == (3, 11, 15), "Qualified Python version differs")
    require(p4.file_hash(archive) == HOME_QUALIFICATION_SHA,
            "E2 qualification archive differs")
    for name, digest in HOME_ENV_HASHES.items():
        require(p4.file_hash(directory / name) == digest,
                "Qualified environment file differs: " + name)
    live = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"])
    require(hashlib.sha256(live).hexdigest() == HOME_ENV_HASHES["environment.txt"],
            "Installed dependencies differ from qualified manifest")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    from collections import Counter
    from importlib.metadata import distributions
    import re
    names = Counter(re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
                    for dist in distributions() if dist.metadata.get("Name"))
    require(all(count == 1 for count in names.values()), "Duplicate installed distributions")
    return dict(profile="HomeStation-E2", directory=str(directory), archive=str(archive),
                qualification_sha256=HOME_QUALIFICATION_SHA, files=HOME_ENV_HASHES,
                baseline_ids_sha256=HOME_BASELINE_IDS_SHA)


def identity(expected, environment_dir=None, qualification_archive=None):
    require(p4.git("branch", "--show-current") == "integration/rsnn-research-followup",
            "Expected integration branch")
    head = p4.git("rev-parse", "HEAD")
    require(head == expected, "HEAD differs from explicit approved candidate")
    require(not p4.git("status", "--porcelain", "--untracked-files=all"),
            "Clean checkout required; preserve local work")
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", BASE, head],
                   check=True)
    require(p4.git("rev-parse", "refs/remotes/origin/main") == BASE,
            "Fetched main differs from approved base; review before execution")
    require(p4.git("rev-parse", "refs/remotes/origin/feature/rsnn-research-followup") == RESEARCH,
            "Research source changed")
    require(p4.git("rev-parse", "refs/remotes/origin/integration/rsnn-research-followup") == head,
            "Local candidate differs from fetched integration head")
    require((environment_dir is None) == (qualification_archive is None),
            "Qualified environment and E2 archive must be supplied together")
    if environment_dir is None:
        lock_sha = p4.file_hash(ROOT / "poetry.lock")
        require(lock_sha == n1.historical.LOCK_SHA, "Accepted Poetry lock changed")
        qualification = dict(profile="historical", lock_sha256=lock_sha)
    else:
        qualification = qualified_environment(environment_dir, qualification_archive)
        lock_sha = qualification["files"]["poetry.lock"]
    changed = p4.git("diff", "--name-only", "--no-renames", BASE, head).splitlines()
    require(not set(changed).intersection(PROTECTED), "Protected source changed")
    require(not p4.git("diff", "--name-only", BASE, head, "--",
                       *n1.historical.SHARED, n1.PROBE,
                       "scripts/research/rsnn_noise_probe.py",
                       "scripts/research/rsnn_noise_replay.py",
                       "scripts/research/rsnn_realistic_profile.py"),
            "Historical capture helper changed")
    return dict(head=head, base=BASE, research=RESEARCH,
                tree=p4.git("rev-parse", "HEAD^{tree}"), clean=True,
                lock_sha256=lock_sha, qualification=qualification, changed=changed)


def tree_ast(path):
    return ast.parse(path.read_bytes(), filename=str(path))


def definitions(tree):
    return {node.name: node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def dump(node):
    return ast.dump(node, include_attributes=False)


def call_name(call):
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def static_audit(base, candidate, changed):
    allowed = {
        "utils/train_snn.py": {"build_and_train", "train"},
        "utils/validate_snn.py": {"compute_classification_accuracy", "_evaluate_classification"},
        "utils/data_loader.py": {"load_and_extract"},
        "utils/classification_metrics.py": {"ClassificationMetrics", "runtime_metadata", "epoch_jsonl_writer"},
    }
    audited = {}
    for name in changed:
        path = candidate / name
        if not name.endswith(".py"):
            continue
        require(path.is_file(), "Deleted Python file: " + name)
        new_tree = tree_ast(path)
        # Compilation catches errors not rejected by ast.parse alone.
        compile(path.read_bytes(), str(path), "exec")
        for node in ast.walk(new_tree):
            if isinstance(node, ast.Call) and call_name(node) == "grads_batch":
                require(not OLD_GRADS_KEYWORDS.intersection(k.arg for k in node.keywords),
                        "Obsolete N1 grads_batch keyword: " + name)
        if name in allowed:
            old_defs = definitions(tree_ast(base / name))
            new_defs = definitions(new_tree)
            require(old_defs.keys() == new_defs.keys(), "Top-level definitions changed: " + name)
            delta = sorted(k for k in old_defs if dump(old_defs[k]) != dump(new_defs[k]))
            require(set(delta) <= allowed[name], "Unexpected changed definition: " + name)
            audited[name] = delta
            if name == "utils/train_snn.py":
                core_calls = {"run_snn", "grads_batch", "hidden_spike_regularizers",
                              "temporal_sum", "check_update_inputs", "check_masters",
                              "check_optimizer", "backward", "step"}
                def calls(fn):
                    return sorted(dump(n) for n in ast.walk(fn)
                                  if isinstance(n, ast.Call) and call_name(n) in core_calls)
                require(calls(old_defs["train"]) == calls(new_defs["train"]),
                        "Scientific call expressions changed")
            if name == "utils/data_loader.py":
                # The sole data-loader delta must be record-only source-row attachment.
                fn = copy.deepcopy(new_defs["load_and_extract"])
                matches = [node for node in fn.body if isinstance(node, ast.If)
                           and dump(node.test) == dump(ast.parse(
                               'params.get("validation_samples") and ds_validation is not None',
                               mode="eval").body)]
                require(len(matches) == 1, "Source-row attachment anchor changed")
                fn.body.remove(matches[0])
                require(dump(fn) == dump(old_defs["load_and_extract"]),
                        "Data preprocessing/split arithmetic changed")
    return audited


def validate_gradient(row, config):
    metrics = row["result"]["scientific"]["metrics"]
    updates = row["result"]["capture"]["updates"]
    expected = [epoch == 1 or epoch % 3 == 0 or epoch == config["epochs"]
                for epoch in range(1, config["epochs"]+1)]
    require(metrics["gradient_sampled"] == expected, "Wrong gradient sampling cadence")
    per_epoch = math.ceil(config["samples"]/config["batch"])
    for epoch, enabled in enumerate(expected):
        require(metrics["gradient_batch_index"][epoch] == (1 if enabled else None),
                "Wrong gradient batch index")
        require(metrics["gradient_batch_size"][epoch] ==
                (min(config["samples"], config["batch"]) if enabled else None),
                "Wrong gradient batch size")
        require(metrics["gradient_measurement_seconds"][epoch] >= 0,
                "Invalid gradient duration")
        if not enabled:
            require(metrics["gradient_measurement_seconds"][epoch] == 0,
                    "Unexpected measurement on skipped epoch")
        for i, family in enumerate(("input", "recurrent", "output")):
            prefix = "gradient_" + family + "_"
            vals = {k[len(prefix):]: v[epoch] for k, v in metrics.items()
                    if k.startswith(prefix)}
            require(len(vals) == 8, "Missing component fields")
            if not enabled or not config["flags"][i]:
                require(all(v is None for v in vals.values()), "Frozen/skipped gradient not missing")
                continue
            norms = [vals[k+"_l2_norm"] for k in ("classification", "l1", "l2")]
            total = vals["total_l2_norm"]
            require(all(v is not None and math.isfinite(v) and v >= 0
                        for v in [*norms, total, vals["sum_residual_l2_norm"]]), "Invalid norms")
            actual = p4.np.asarray(updates[epoch*per_epoch]["gradients"][i]["values"], dtype="float64")
            require(math.isclose(float(p4.np.linalg.norm(actual)), total, rel_tol=1e-12, abs_tol=1e-12),
                    "Reported total norm differs from actual optimizer gradient")
            # Prospective diagnostic bound only; actual optimizer trajectories remain exact.
            # Separate backprop traversals accumulate in different native arithmetic orders.
            floor, rel = (1e-6, 1e-4) if config["dtype"] == "float32" else (1e-10, 1e-8)
            require(vals["sum_residual_l2_norm"] <= floor + rel*sum(norms),
                    "Component-sum residual outside prospective bound")
            if family == "output" or config["l1"] == 0:
                require(norms[1] == 0, "Disconnected/zero L1 gradient")
            if family == "output" or config["l2"] == 0:
                require(norms[2] == 0, "Disconnected/zero L2 gradient")
            for key, x, y in (("classification_l1_cosine", 0, 1),
                              ("classification_l2_cosine", 0, 2), ("l1_l2_cosine", 1, 2)):
                v = vals[key]
                require((v is None if norms[x]*norms[y] == 0 else
                         v is not None and -1 <= v <= 1), "Incorrect cosine missingness")


def run_case(config, device, variant, dest):
    """Reuse the accepted native optimization capture, adding validation snapshots."""
    torch, training, validation = p4.torch, p4.training, p4.validation
    data = p4.synthetic(config)
    val_config = dict(config, samples=7, seed=config["seed"]+1000)
    val_data = p4.synthetic(val_config)
    val = p4.TensorDataset(*val_data)
    # Synthetic source rows are disjoint, deterministic and not real acquisition IDs.
    val.validation_source_rows = tuple(range(100, 107))
    ordered = {"train": list(range(config["samples"])), "validation": list(val.validation_source_rows)}
    from utils.data_loader import _identity
    dataset_hash = _identity({"train": [p4.sha(t) for t in data], "validation": [p4.sha(t) for t in val_data]})
    preproc_hash = _identity(dict(synthetic=True, width=24, steps=config["steps"], copies=config["input_copies"]))
    split = "ordered-source-membership-v2:" + _identity(dict(dataset=dataset_hash, classes=config["letters"], ordered=ordered))
    selection, current = [], []
    original_train = training.train
    original_eval = training.compute_classification_accuracy
    original_forward = validation.run_snn
    original_update = validation.ClassificationMetrics.update
    enabled_samples = variant in ("sample", "combined")
    enabled_gradient = variant in ("gradient", "combined")
    journal = dest / "validation_samples.jsonl"

    def evaluate(*args, **kw):
        require(not args and kw["dataset"] is val, "Unexpected non-selection evaluation")
        require(kw["params"].get("rng_evaluation_purpose") == "selection",
                "Wrong evaluation purpose")
        require(kw.get("return_predictions") is False, "Selection requested predictions")
        row = dict(forwards=[], score_batches=[])
        current.append(row)
        try:
            result = original_eval(*args, **kw)
            row["accuracy"] = result[0]
            row["metrics"] = p4.json_safe(kw["diagnostics"])
            selection.append(row)
            return result
        finally:
            current.pop()

    def forward(*args, **kw):
        require(len(current) == 1, "Unexpected evaluation forward")
        noise = p4.current_generator("noise")
        before = p4.snap(noise.get_state()) if noise is not None else None
        out, recs = original_forward(*args, **kw)
        layers = kw["layers"]
        current[0]["forwards"].append(dict(
            input=p4.snap(kw["inputs"], True), output=p4.snap(out, True),
            histories=[p4.snap(t, True) for t in recs],
            thresholds=[p4.snap(getattr(l, "threshold_rec", None), True) for l in layers],
            refractory=[p4.snap(getattr(l, "refractory_rec", None), True) for l in layers],
            clamp=[p4.snap(getattr(l, "clamp_rec", None), True) for l in layers],
            noise_before=before, noise_after=p4.snap(noise.get_state()) if noise is not None else None))
        return out, recs

    def update(collector, scores, targets, hidden):
        result = original_update(collector, scores, targets, hidden)
        if current:
            current[0]["score_batches"].append(dict(
                scores=scores.detach().cpu().tolist(), targets=targets.detach().cpu().tolist(),
                expected_correctness=result.detach().cpu().tolist()))
        return result

    def loader(*args, **kw):
        kw.update(num_workers=0, pin_memory=False)
        return p4.DataLoader(*args, **kw)

    def train(params, dataset, layers, **kw):
        params.update(validation=True, dataset_identifier="sha256:"+dataset_hash,
                      preprocessing_identifier=preproc_hash, split_source_rows=ordered,
                      split_fingerprint=split, repetition_seed=config["seed"])
        kw["dataset_validation"] = val
        if enabled_gradient:
            params["gradient_sample_interval"] = 3
        if enabled_samples:
            from utils.validation_samples import validation_sample_writer
            params["validation_samples"] = True
            kw["validation_sample_callback"] = validation_sample_writer(journal, val, params, 1)
        return original_train(params, dataset, layers, **kw)

    with ExitStack() as stack:
        stack.enter_context(patch.object(training, "train", train))
        stack.enter_context(patch.object(training, "compute_classification_accuracy", evaluate))
        stack.enter_context(patch.object(validation, "run_snn", forward))
        stack.enter_context(patch.object(validation.ClassificationMetrics, "update", update))
        stack.enter_context(patch.object(validation, "DataLoader", loader))
        if config["input_copies"] > 1:
            stack.enter_context(patch.object(p4, "make_layers", d.width_aware_factory()))
        result = p4.train_arm(config, device, data, capture=True)
    require(len(selection) == config["epochs"], "Wrong validation call count")
    for epoch in selection:
        require(len(epoch["forwards"]) == len(epoch["score_batches"]) ==
                math.ceil(7/config["batch"]), "Extra or missing validation forward")
    row = dict(status="COMPLETE", config=config, variant=variant,
               input_sha256=p4.sha(data[0]), labels_sha256=p4.sha(data[1]),
               validation_sha256=[p4.sha(t) for t in val_data], split_fingerprint=split,
               result=result, selection=p4.json_safe(selection))
    if enabled_gradient:
        validate_gradient(row, config)
    else:
        require(not any(k.startswith("gradient_") for k in result["scientific"]["metrics"]),
                "Disabled gradient emitted fields")
    if enabled_samples:
        records = [json.loads(line) for line in journal.read_text().splitlines()]
        require(len(records) == config["epochs"], "Incomplete sample journal")
        for epoch, record in zip(selection, records):
            require(record["sample_schema_version"] == 2 and
                    record["sample_ids"] == list(val.validation_source_rows) and
                    record["split_fingerprint"] == split and
                    record["dataset_identifier"] == "sha256:"+dataset_hash and
                    record["preprocessing_identifier"] == preproc_hash, "Sample identity mismatch")
            require(record["classification_window_steps"] == (config["K"] or 0),
                    "Wrong recorded supervision window")
            require(record["score_type"] == ("summed_membrane_softmax" if config["mode"] in
                    ("bellec","frenkel") else "output_spike_count"), "Wrong score semantics")
            for key in ("scores", "targets", "expected_correctness"):
                actual = [v for batch in epoch["score_batches"] for v in batch[key]]
                p4.require_exact(actual, record[key])
            p4.require_exact(float(p4.np.mean(record["expected_correctness"])), epoch["accuracy"])
        row["sample_records"] = records
    else:
        require(not journal.exists(), "Disabled sample journal exists")
    return row


def exact(left, right):
    """Only new diagnostic fields are removed from the scientific comparator."""
    l, r = copy.deepcopy(left), copy.deepcopy(right)
    for row in (l, r):
        metrics = row["result"]["scientific"]["metrics"]
        for key in list(metrics):
            if key.startswith("gradient_"):
                del metrics[key]
    a.exact(l, r, capture=True)
    for key in ("selection", "validation_sha256", "split_fingerprint"):
        p4.require_exact(l[key], r[key])
    if "sample_records" in l and "sample_records" in r:
        p4.require_exact(l["sample_records"], r["sample_records"])


def worker(args):
    p4.load_modules()
    p4.configure()
    device = p4.torch.device(args.device)
    if device.type == "cuda":
        require(p4.torch.cuda.is_available(), "CUDA unavailable; no fallback")
        p4.torch.cuda.set_device(device)
    require(str(p4.torch.__version__).split("+",1)[0] == "2.13.0", "CI01 torch pin differs")
    state = dict(status="RUNNING", role=args.role, variant=args.variant,
                 device=args.device, root=str(ROOT), environment=p4.environment(), cases={})
    try:
        # Worker never imports modules from the other exported revision.
        imports = {}
        for name, module in tuple(sys.modules.items()):
            if name == "utils" or name.startswith(("utils.", "rsnn_")):
                file = getattr(module, "__file__", None)
                if file:
                    file = Path(file).resolve()
                    require(file.is_relative_to(ROOT), "Cross-revision import: "+str(file))
                    imports[name] = str(file.relative_to(ROOT))
        state["imports"] = imports
        configs = variant_cases(args.variant)
        if args.case:
            configs = {args.case: configs[args.case]}
        for name, config in configs.items():
            dest = args.output / name
            dest.mkdir()
            try:
                row = run_case(config, device, args.variant, dest)
                require(row["result"]["updates_expected"] ==
                        config["epochs"]*math.ceil(config["samples"]/config["batch"]),
                        "Wrong optimizer update count")
                p4.save(dest/"capture.json", row)
                state["cases"][name] = name+"/capture.json"
            except BaseException:
                p4.save(dest/"failure.json", dict(status="FAILED", error=traceback.format_exc()))
                raise
        state["environment_end"] = p4.environment()
        p4.require_exact(a.stable_environment(state["environment"]),
                         a.stable_environment(state["environment_end"]))
        state["status"] = "COMPLETE"
    except BaseException:
        state.update(status="FAILED", error=traceback.format_exc())
        raise
    finally:
        p4.save(args.output/"worker.json", state)


def pytest_worker(args):
    import pytest
    class Records:
        def __init__(self):
            self.ids, self.results = [], {}
        def pytest_collection_finish(self, session):
            self.ids = [item.nodeid for item in session.items]
        def pytest_runtest_logreport(self, report):
            self.results.setdefault(report.nodeid, {})[report.when] = report.outcome
    record = Records()
    command = ["scripts/tests", "-q", "-p", "no:cacheprovider"]
    if args.test_mode == "collect":
        command.append("--collect-only")
    else:
        command.append("--junitxml="+str(args.output/"full.xml"))
    rc = pytest.main(command, plugins=[record])
    p4.save(args.output/"test_identities.json", dict(returncode=int(rc),
            nodeids=record.ids, results=record.results))
    return int(rc)


def controller(args):
    base_dir = ROOT / "results/rsnn_research_integration/validation"
    base_dir.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run_", dir=base_dir))
    report = dict(status="RUNNING", disposition="PENDING", budget=BUDGET,
                  executed=dict(pairs=0, executions=0, updates=0), comparisons={})
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    def save():
        p4.save(out/"comparison.json", report)
    def launch(root, dest, *opts):
        dest.mkdir(parents=True, exist_ok=False)
        cmd = [sys.executable, str(root/PROBE), *opts, "--output", str(dest)]
        print("Execute:", dest.relative_to(out), flush=True)
        with (dest/"console.log").open("x") as log:
            subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    rc = 1
    print("Evidence directory:", out, flush=True)
    try:
        report["source"] = identity(args.expected_head, args.environment_dir,
                                    args.qualification_archive)
        if args.environment_dir is not None:
            evidence = out / "qualified_environment"
            evidence.mkdir()
            for name in HOME_ENV_HASHES:
                shutil.copyfile(args.environment_dir / name, evidence / name)
                require(p4.file_hash(evidence / name) == HOME_ENV_HASHES[name],
                        "Copied environment evidence differs")
            shutil.copyfile(args.qualification_archive, evidence / "qualification.zip")
            require(p4.file_hash(evidence / "qualification.zip") == HOME_QUALIFICATION_SHA,
                    "Copied E2 archive differs")
        p4.load_modules()
        p4.configure()
        require(p4.torch.cuda.is_available(), "Workstation CPU and CUDA required")
        require(str(p4.torch.__version__).split("+",1)[0] == "2.13.0", "Use accepted PyTorch 2.13.0")
        if args.environment_dir is not None:
            require(str(p4.torch.__version__) == "2.13.0+cu130" and
                    p4.torch.version.cuda == "13.0" and p4.np.__version__ == "2.4.6",
                    "Qualified numerical runtime differs")
            require(p4.torch.cuda.device_count() == 1 and
                    p4.torch.cuda.get_device_name(0) == "NVIDIA GeForce RTX 3070" and
                    p4.torch.cuda.get_device_capability(0) == (8, 6),
                    "Qualified CUDA device differs")
        report["environment"] = p4.environment()
        with (out/"clamp_probe.log").open("x") as log:
            subprocess.run([sys.executable, ".github/scripts/check_clamp_boundary.py",
                            "--version","2.13.0","--require-accepted"], cwd=ROOT, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        report["case_matrix"] = cases()
        report["instrumentation_cases"] = {k: list(v) for k,v in VARIANTS.items() if v}
        save()
        with tempfile.TemporaryDirectory(prefix="rsnn_ri_") as folder:
            roots = {role: Path(folder)/role for role in ("main","candidate")}
            pins = {"main": BASE, "candidate": args.expected_head}
            hashes = {role: export(pins[role], root) for role,root in roots.items()}
            report["exported_sha256"] = hashes
            report["static_ast"] = static_audit(roots["main"],roots["candidate"],report["source"]["changed"])
            # New runner is the only intentional overlay on the reference archive.
            shutil.copyfile(ROOT/PROBE, roots["main"]/PROBE)
            report["runner_sha256"] = p4.file_hash(ROOT/PROBE)
            save()
            collected = {}
            for role,root in roots.items():
                dest = out/"collection"/role
                launch(root,dest,"--test-mode","collect")
                row = json.loads((dest/"test_identities.json").read_text())
                ids = row["nodeids"]
                require(row["returncode"] == 0 and len(ids) == len(set(ids)), "Collection/identity failure")
                collected[role] = set(ids)
            require(len(collected["main"]) == BASELINE_TESTS,
                    "Baseline test count differs from accepted 1935 identities")
            baseline_digest = baseline_ids_sha(list(collected["main"]))
            if args.environment_dir is not None:
                require(baseline_digest == HOME_BASELINE_IDS_SHA,
                        "Baseline identities differ from accepted E2")
            require(collected["main"] <= collected["candidate"], "Accepted test identities missing")
            report["test_collection"] = dict(main=len(collected["main"]), candidate=len(collected["candidate"]),
                                            baseline_ids_sha256=baseline_digest,
                                            added=sorted(collected["candidate"]-collected["main"]))
            save()
            def capture(role, device, variant):
                dest = out/"raw"/device.replace(":","")/role/variant
                launch(roots[role],dest,"--worker","--role",role,"--device",device,"--variant",variant)
                state = json.loads((dest/"worker.json").read_text())
                require(state["status"] == "COMPLETE" and state["root"] == str(roots[role]) and
                        state["role"] == role and state["variant"] == variant and state["device"] == device,
                        "Worker identity mismatch")
                for key in ("environment","environment_end"):
                    p4.require_exact(a.stable_environment(state[key]), a.stable_environment(report["environment"]))
                configs = variant_cases(variant)
                require(set(state["cases"]) == set(configs), "Incomplete capture matrix")
                rows = {k:json.loads((dest/v).read_text()) for k,v in state["cases"].items()}
                for k,row in rows.items():
                    p4.require_exact(row["config"],configs[k])
                    require(row["status"] == "COMPLETE" and row["variant"] == variant, "Incomplete capture")
                report["executed"]["executions"] += len(rows)
                report["executed"]["updates"] += sum(row["result"]["updates_expected"] for row in rows.values())
                save()
                return rows
            for device in DEVICES:
                old = capture("main",device,"off")
                off = capture("candidate",device,"off")
                for k in cases():
                    exact(old[k],off[k])
                    report["comparisons"][f"{device}/disabled/{k}"] = "EXACT"
                    report["executed"]["pairs"] += 1
                    save()
                enabled = {}
                for variant in ("sample","gradient","combined"):
                    enabled[variant] = capture("candidate",device,variant)
                    for k,row in enabled[variant].items():
                        exact(off[k],row)
                        if variant == "combined":
                            exact(enabled["sample"][k],row)
                        report["comparisons"][f"{device}/{variant}/{k}"] = "EXACT"
                        report["executed"]["pairs"] += 1
                        save()
            p4.require_exact(report["executed"],BUDGET)
            for role,root in roots.items():
                p4.require_exact(verify_tree(root,tracked(pins[role])),hashes[role])
            report["scientific_capture_gate"] = "PASS"
            save()
            dest = out/"regression"
            launch(ROOT,dest,"--test-mode","full")
            raw = (dest/"full.xml").read_bytes()
            junit = ET.fromstring(raw)
            suites = [junit] if junit.tag == "testsuite" else junit.findall("testsuite")
            counts = {k:sum(int(s.get(k,0)) for s in suites)
                      for k in ("tests","failures","errors","skipped")}
            row = json.loads((dest/"test_identities.json").read_text())
            ids = row["nodeids"]
            require(set(ids) == collected["candidate"] and len(ids) == len(set(ids)),
                    "Executed test identities differ from collection")
            require(row["returncode"] == 0 and set(row["results"]) == set(ids),
                    "Missing regression outcomes")
            require(all(x == {"setup":"passed","call":"passed","teardown":"passed"}
                        for x in row["results"].values()), "Non-passing test phase")
            require(counts == dict(tests=len(ids),failures=0,errors=0,skipped=0),
                    "Unexpected JUnit outcomes")
            require(len(list(junit.iter("testcase"))) == len(ids), "Incomplete JUnit records")
            report["regression"] = dict(counts=counts,junit_sha256=hashlib.sha256(raw).hexdigest(),
                                        baseline_ids_preserved=True)
        p4.require_exact(identity(args.expected_head, args.environment_dir,
                                  args.qualification_archive), report["source"])
        report["environment_end"] = p4.environment()
        p4.require_exact(a.stable_environment(report["environment"]),
                         a.stable_environment(report["environment_end"]))
        report.update(status="COMPLETE",disposition="READY_FOR_REVIEW")
        rc = 0
    except BaseException:
        report.update(status="FAILED",disposition="FAILED_OR_GATE_NOT_MET",error=traceback.format_exc())
        print(report["error"],file=sys.stderr)
    finally:
        save()
        (out/"exit_status.txt").write_text(str(rc)+"\n")
        archive = out.with_suffix(".zip")
        with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
            for file in sorted(out.rglob("*")):
                if file.is_file():
                    z.write(file,file.relative_to(out))
        with zipfile.ZipFile(archive) as z:
            require(z.testzip() is None,"Evidence archive CRC failure")
        archive.with_suffix(".zip.sha256").write_text(p4.file_hash(archive)+"  "+archive.name+"\n")
        print("Evidence archive:",archive,flush=True)
        print("Exit status:",rc,flush=True)
    return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-head")
    parser.add_argument("--environment-dir", type=Path)
    parser.add_argument("--qualification-archive", type=Path)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--role",choices=("main","candidate"))
    parser.add_argument("--device",choices=DEVICES)
    parser.add_argument("--variant",choices=tuple(VARIANTS))
    parser.add_argument("--case",choices=tuple(cases()))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--test-mode",choices=("collect","full"))
    args = parser.parse_args()
    if args.worker or args.test_mode:
        require(args.environment_dir is None and args.qualification_archive is None,
                "Environment selection is controller-only")
    if args.worker:
        require(args.output and args.role and args.device and args.variant,"Incomplete worker arguments")
        require(args.role != "main" or args.variant == "off","Reference cannot enable instrumentation")
        worker(args)
        return 0
    if args.test_mode:
        require(args.output,"Test worker needs output directory")
        return pytest_worker(args)
    require(args.expected_head and not any((args.role,args.device,args.variant,args.case,args.output)),
            "Controller requires explicit --expected-head and no worker options")
    require((args.environment_dir is None) == (args.qualification_archive is None),
            "Supply both qualified environment options or neither")
    return controller(args)


if __name__ == "__main__":
    sys.exit(main())
