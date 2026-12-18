#!/usr/bin/env python3
"""CI02f focused checks only. No matched training, timing or full regression."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
import xml.etree.ElementTree as ET

import torch

from rsnn_ci02_primitive_probe import BASE, TREE, ENV_HASHES

ROOT = Path(__file__).resolve().parents[2]
BRANCH = "research/rsnn-ci02-clamp-contract"
PRODUCTION = "f34fda34877c93f649cefa29a8b5612a5b9bccc6"
PROTECTED = {
    "utils/neuron_models.py": "eb69f863221ff937ca9bcbb70b5c350ee37df642",
    "scripts/research/rsnn_ci02_primitive_probe.py": "f40eaaa260e38467b8bd5f53a7ba3c0b0adb51a4",
    "scripts/tests/test_rsnn_ci02_clamp.py": "674e897b845fc25cc312c29f2593f8d6d1273f41",
}
EXPECTED_DELTA = {
    "A\tdocs/rsnn_ci02_clamp_contract.md",
    "A\tscripts/research/rsnn_ci02_primitive_probe.py",
    "A\tscripts/research/rsnn_ci02_focused_validation.py",
    "A\tscripts/tests/test_rsnn_ci02_clamp.py",
    "M\tutils/neuron_models.py",
}
TEST = "scripts/tests/test_rsnn_ci02_clamp.py"
GROUPS = {
    "production_primitive": (28, [
        TEST + "::test_production_primitive_matrix",
        TEST + "::test_independent_inclusive_backward",
    ]),
    "experimental_bypass": (24, [
        TEST + "::test_experimental_bypass_matrix",
    ]),
    "existing_oracles": (608, [
        "scripts/tests/test_noisy_neuron_dynamics.py::test_noisy_state_and_tangent",
        "scripts/tests/test_saturating_linear_decay.py::test_signed_leak_values_and_derivatives",
        "scripts/tests/test_saturating_linear_decay.py::test_independent_state_and_tangent_oracle",
        "scripts/tests/test_corrected_eprop.py::test_actual_forward_and_independent_local_gradient",
        "scripts/tests/test_corrected_eprop.py::test_clamp_equality_and_gate_including_direct_input",
        "scripts/tests/test_corrected_eprop.py::test_late_supervision_keeps_all_three_early_histories",
        "scripts/tests/test_corrected_eprop.py::test_actual_manual_training_no_graph_and_frozen_optimizer",
        "scripts/tests/test_rsnn_autapses.py::test_single_neuron_delayed_self_feedback_bptt",
        "scripts/tests/test_rsnn_autapses.py::test_autaptic_local_gradient_against_finite_sum",
        "scripts/tests/test_rsnn_autapses.py::test_autaptic_gradients_nonzero_and_frozen_feedback",
        "scripts/tests/test_rsnn_integrity.py::test_negative_overflow_cannot_be_hidden_by_clamp",
        "scripts/tests/test_rsnn_integrity.py::test_real_forward_master_dtype_and_binary_nan_guard",
    ]),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(args, log, env=None):
    with log.open("x") as f:
        proc = subprocess.run(args, cwd=ROOT, env=env, stdout=f,
                              stderr=subprocess.STDOUT)
    return proc.returncode


def preflight(output, expected_head):
    require(git("branch", "--show-current") == BRANCH, "Unexpected branch")
    require(git("rev-parse", "HEAD") == expected_head, "Unexpected HEAD")
    require(not git("status", "--porcelain", "--untracked-files=all"), "Dirty checkout")
    require(git("rev-parse", BASE + "^{tree}") == TREE, "Unexpected baseline tree")
    subprocess.run(["git", "merge-base", "--is-ancestor", PRODUCTION, "HEAD"],
                   cwd=ROOT, check=True)
    require(set(git("diff", "--name-status", "--no-renames", BASE, "HEAD").splitlines())
            == EXPECTED_DELTA, "Unexpected production/test delta")
    for path, blob in PROTECTED.items():
        require(git("rev-parse", "HEAD:" + path) == blob, "Unexpected blob: " + path)
    envdir = Path.home() / ".local/share/rsnn-envs/integration-ri-qualified"
    require(Path(sys.executable).absolute() == envdir / ".venv/bin/python",
            "Wrong interpreter")
    require(platform.python_version() == "3.11.15" and
            str(torch.__version__) == "2.13.0+cu130" and torch.version.cuda == "13.0",
            "Unexpected Python/PyTorch/CUDA build")
    hashes = {name: sha(envdir / name) for name in ENV_HASHES}
    require(hashes == ENV_HASHES, "Manifest mismatch")
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"])
    (output / "live_freeze.txt").write_bytes(freeze)
    require(freeze == (envdir / "environment.txt").read_bytes(),
            "Live freeze differs from qualified inventory")
    require(command([sys.executable, "-m", "pip", "check"],
                    output / "pip_check.txt") == 0, "pip check failed")
    require(torch.cuda.is_available(), "CUDA required, no fallback")
    require(command([sys.executable, ".github/scripts/check_clamp_boundary.py",
                     "--version", "2.13.0", "--require-accepted"],
                    output / "native_control.log") == 0, "Native control failed")
    return dict(base=BASE, baseline_tree=TREE, production=PRODUCTION,
                head=expected_head, tree=git("rev-parse", "HEAD^{tree}"),
                protected=PROTECTED, manifests=hashes, python=sys.executable,
                torch=str(torch.__version__), cuda_build=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0), platform=platform.platform(),
                probe_sha256=sha(Path(__file__)), delta=sorted(EXPECTED_DELTA))


def run_group(name, output, env):
    count, tests = GROUPS[name]
    common = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q"]
    folder = output / name
    folder.mkdir()
    collect_log = folder / "collection.log"
    rc = command(common + ["--collect-only"] + tests, collect_log, env)
    ids = [line.strip() for line in collect_log.read_text().splitlines()
           if line.startswith("scripts/tests/") and "::" in line]
    (folder / "nodeids.txt").write_text("\n".join(sorted(ids)) + "\n")
    result = dict(expected=count, collected=len(ids), collection_exit=rc,
                  collection_sha256=sha(folder / "nodeids.txt"), passed=False)
    if rc or len(ids) != count or len(set(ids)) != count:
        result["failure"] = "Unexpected collection identity/count"
        return result
    junit = folder / "junit.xml"
    rc = command(common + ["-o", "junit_family=xunit1", "--junitxml", str(junit)] + tests,
                 folder / "execution.log", env)
    result["exit_code"] = rc
    if not junit.exists():
        result["failure"] = "Missing JUnit"
        return result
    cases = ET.parse(junit).getroot().findall(".//testcase")
    executed = [case.get("file", "") + "::" + case.get("name", "") for case in cases]
    outcomes = {key: sum(case.find(key) is not None for case in cases)
                for key in ("failure", "error", "skipped")}
    result.update(executed=len(cases), outcomes=outcomes,
                  exact_nodeids=sorted(executed) == sorted(ids),
                  junit_sha256=sha(junit))
    result["passed"] = (rc == 0 and len(cases) == count and
                        result["exact_nodeids"] and not any(outcomes.values()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    require(not output.is_relative_to(ROOT), "Evidence must be outside CI02 worktree")
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "FAILED", "groups": {}}
    try:
        report["provenance"] = preflight(output, args.expected_head)
        env = dict(os.environ, PYTHONHASHSEED="0", MPLBACKEND="Agg",
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH", None)
        env.pop("PYTEST_ADDOPTS", None)
        for name in GROUPS:
            if name == "existing_oracles" and not report["groups"]["production_primitive"]["passed"]:
                report["groups"][name] = {"status": "NOT_RUN_PRODUCTION_PRIMITIVE_FAILED"}
                break
            print("Focused group:", name, flush=True)
            result = run_group(name, output, env)
            report["groups"][name] = result
            print(json.dumps(result, indent=2), flush=True)
        require(git("rev-parse", "HEAD") == args.expected_head and
                not git("status", "--porcelain", "--untracked-files=all"),
                "Source changed during validation")
        if not all(report["groups"].get(name, {}).get("passed", False) for name in GROUPS):
            raise RuntimeError("One or more focused groups did not pass; review evidence")
        report["status"] = "COMPLETE_READY_FOR_REVIEW"
    except Exception:
        report["failure"] = traceback.format_exc()
        raise
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("FOCUSED STATUS:", report["status"], flush=True)


if __name__ == "__main__":
    main()
