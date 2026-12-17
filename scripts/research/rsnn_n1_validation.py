#!/usr/bin/env python3
"""N1 exact-first validation against accepted P5; no timing campaign."""
import argparse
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
from types import SimpleNamespace
import zipfile

import rsnn_p5_cumulative_probe as historical

p4, d, a, ROOT = historical.p4, historical.d, historical.a, historical.ROOT
P5 = "bf71ca9397a97c00e30552bf85658324b04344da"
CANDIDATE = "802c237bcb6ebb146d28eb0417038035d4bf228b"
PROBE = "scripts/research/rsnn_n1_validation.py"
PROTOCOL = "docs/rsnn_n1_validation_protocol.md"
PINS = {"p5": P5, "n1": CANDIDATE}
DEVICES = ("cpu", "cuda:0")
EXPECTED = dict(pairs=36, executions=72, updates=216)
COUNTS = dict(tests=1935, failures=0, errors=0, skipped=0)
EXTRAS = ("bellec_c2", "frenkel_c4", "bptt_exp_c2", "bptt_linear_c4")


def cases():
    rows = dict(p4.cases_w1())
    multi = d.cases()
    rows.update({name: multi[name] for name in EXTRAS})
    if len(rows) != 18:
        raise AssertionError("Unexpected fixed matrix")
    return rows


def manifest(root):
    return {str(p.relative_to(root)): p4.file_hash(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def identity():
    if p4.git("branch", "--show-current") != "research/rsnn-performance":
        raise RuntimeError("Expected research/rsnn-performance branch")
    dirty = p4.git("status", "--porcelain", "--untracked-files=all")
    if dirty:
        raise RuntimeError("Clean checkout required; preserve local work:\n" + dirty)
    head = p4.git("rev-parse", "HEAD")
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor",
                    CANDIDATE, head], check=True)
    changed = p4.git("diff", "--name-only", "--no-renames", CANDIDATE, head).splitlines()
    if set(changed) != {PROBE, PROTOCOL}:
        raise RuntimeError("Unexpected delta from static-verified N1: " + str(changed))
    lock = p4.file_hash(ROOT / "poetry.lock")
    if lock != historical.LOCK_SHA:
        raise RuntimeError("Environment lock differs from accepted P5; review first")
    if d.CANDIDATE != P5 or p4.PIN != "e49821cb75b5a862a5d229a7efc80fb40e5a36eb":
        raise RuntimeError("Historical reference pins differ")
    return dict(head=head, tree=p4.git("rev-parse", "HEAD^{tree}"),
                pins=PINS, trees={role: p4.git("rev-parse", rev + "^{tree}")
                                 for role, rev in PINS.items()},
                clean=True, lock_sha256=lock,
                shared_sha256=d.hashes(ROOT, historical.SHARED),
                harness_sha256=d.hashes(ROOT, (PROBE, PROTOCOL)),
                approved_delta=changed)


def worker(args):
    # Reuse the immutable capture implementation. Only its case selector
    # is replaced in this isolated worker; no historical file is modified.
    def selected(stage):
        if stage != "W1":
            raise ValueError("N1 only authorizes the short capture matrix")
        return cases()

    historical.configs = selected
    historical.worker(SimpleNamespace(output=args.output, role=args.role,
                                      device=args.device, stage="W1",
                                      kind="capture", case=None, fixture=None))


def run():
    base = ROOT / "results/rsnn_performance/n1"
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run_", dir=base))
    report = dict(status="RUNNING", disposition="PENDING", budget=EXPECTED,
                  cases={}, executed=dict(pairs=0, executions=0, updates=0))
    comparison = out / "comparison.json"
    print("Permanent evidence:", out, flush=True)

    def save():
        p4.save(comparison, report)

    rc = 1
    try:
        report["source"] = identity()
        p4.load_modules()
        p4.configure()
        if not p4.torch.cuda.is_available():
            raise RuntimeError("CPU and CUDA required; no silent fallback")
        report["environment"] = p4.environment()
        configs = cases()
        save()

        with tempfile.TemporaryDirectory(prefix="rsnn_n1_") as folder:
            roots = {role: Path(folder) / role for role in PINS}
            # Existing export helper verifies every tracked exported blob
            # before copying the explicitly shared capture helpers.
            report["verified_blobs"] = {
                role: d.export(rev, roots[role]) for role, rev in PINS.items()
            }
            for root in roots.values():
                for path in (d.PROBE, historical.PROBE, PROBE):
                    shutil.copyfile(ROOT / path, root / path)
            manifests = {role: manifest(root) for role, root in roots.items()}
            report["exported_files_sha256"] = manifests
            report["exported_production_sha256"] = {
                role: d.hashes(root, d.PRODUCTION) for role, root in roots.items()
            }
            # Check every candidate utils file against the clean checkout.
            for path, digest in manifests["n1"].items():
                if path.startswith("utils/"):
                    p4.require_exact(digest, p4.file_hash(ROOT / path))
            save()

            def launch(role, device):
                root = roots[role]
                dest = out / "raw" / device.replace(":", "") / role
                dest.mkdir(parents=True, exist_ok=False)
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
                env.pop("PYTHONPATH", None)
                print("Capture:", device, role, flush=True)
                cmd = [sys.executable, str(root / PROBE), "--worker",
                       "--role", role, "--device", device, "--output", str(dest)]
                with (dest / "console.log").open("x") as log:
                    subprocess.run(cmd, cwd=root, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                state = json.loads((dest / "worker.json").read_text())
                for key, value in dict(status="COMPLETE", root=str(root), role=role,
                                       device=device, stage="W1", kind="capture").items():
                    p4.require_exact(state[key], value)
                p4.require_exact(state["production_sha256"],
                                 report["exported_production_sha256"][role])
                p4.require_exact(state["shared_sha256"], report["source"]["shared_sha256"])
                for key in ("environment", "environment_end"):
                    p4.require_exact(a.stable_environment(state[key]),
                                     a.stable_environment(report["environment"]))
                if set(state["cases"]) != set(configs):
                    raise AssertionError("Incomplete worker case matrix")
                rows = {name: json.loads((dest / filename).read_text())
                        for name, filename in state["cases"].items()}
                for name, row in rows.items():
                    p4.require_exact(row["status"], "COMPLETE")
                    p4.require_exact(row["config"], configs[name])
                    expected = configs[name]["epochs"] * math.ceil(
                        configs[name]["samples"] / configs[name]["batch"])
                    if row["result"]["updates_expected"] != expected or "capture" not in row["result"]:
                        raise AssertionError("Wrong update count or missing capture")
                report["executed"]["executions"] += len(rows)
                report["executed"]["updates"] += sum(
                    row["result"]["updates_expected"] for row in rows.values())
                save()
                return rows

            for device in DEVICES:
                old = launch("p5", device)
                new = launch("n1", device)
                report["cases"][device] = {}
                for name in configs:
                    a.exact(old[name], new[name], capture=True)
                    report["cases"][device][name] = dict(
                        exact=True, config=configs[name],
                        updates=old[name]["result"]["updates_expected"],
                        input_sha256=old[name]["input_sha256"],
                        labels_sha256=old[name]["labels_sha256"])
                    report["executed"]["pairs"] += 1
                    save()
                    print("PASS exact:", device, name, flush=True)

            p4.require_exact(report["executed"], EXPECTED)
            p4.require_exact(manifests, {role: manifest(root) for role, root in roots.items()})
            report["exported_files_end_verified"] = True

        p4.require_exact(report["source"], identity())
        report["scientific_capture_gate"] = "PASS"
        save()
        print("Exact captures passed; one fresh full regression.", flush=True)
        with (out / "full_suite.log").open("x") as log:
            proc = subprocess.run([sys.executable, "-m", "pytest", "scripts/tests", "-ra", "-q",
                                   "--junitxml=" + str(out / "full.xml")],
                                  cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        report["regression_returncode"] = proc.returncode
        if proc.returncode:
            raise RuntimeError("Full regression failed; inspect full_suite.log and JUnit")
        xml = (out / "full.xml").read_bytes()
        counts = historical.check_junit(xml)
        p4.require_exact(counts, COUNTS)
        report["regression"] = dict(method="fresh_full_suite", counts=counts,
                                    junit_sha256=hashlib.sha256(xml).hexdigest())
        report["source_end"] = identity()
        p4.require_exact(report["source"], report["source_end"])
        report["environment_end"] = p4.environment()
        p4.require_exact(a.stable_environment(report["environment"]),
                         a.stable_environment(report["environment_end"]))
        report.update(status="COMPLETE", disposition="READY_FOR_REVIEW")
        rc = 0
    except BaseException:
        report.update(status="FAILED", disposition="FAILED_OR_GATE_NOT_MET",
                      error=traceback.format_exc())
        print(report["error"], file=sys.stderr)
    finally:
        save()
        (out / "exit_status.txt").write_text(str(rc) + "\n")
        lines = ["# N1 exact-first validation", "", "Status: " + report["status"],
                 "Disposition: " + report["disposition"],
                 "Executed: " + str(report["executed"]),
                 "Regression: " + str(report.get("regression", "not passed")),
                 "", "Synthetic captures only; no timing or memory claims, no held-out data.",
                 "Review raw records and JUnit before acceptance; no automatic retry."]
        if "error" in report:
            lines += ["", "Failure:", "```", report["error"], "```"]
        (out / "report.md").write_text("\n".join(lines) + "\n")
        archive = out.with_suffix(".zip")
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for file in sorted(out.rglob("*")):
                if file.is_file():
                    z.write(file, file.relative_to(out))
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise RuntimeError("Evidence archive CRC failed")
        archive.with_suffix(".zip.sha256").write_text(
            p4.file_hash(archive) + "  " + archive.name + "\n")
        print("Evidence archive:", archive, flush=True)
        print("Exit status:", rc, flush=True)
    return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--role", choices=tuple(PINS))
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        if not (args.role and args.device and args.output):
            parser.error("Worker requires role, device and output")
        worker(args)
    else:
        if any((args.role, args.device, args.output)):
            parser.error("Controller takes no worker arguments")
        raise SystemExit(run())


if __name__ == "__main__":
    main()
