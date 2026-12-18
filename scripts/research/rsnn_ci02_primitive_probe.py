#!/usr/bin/env python3
"""CI02e primitive comparison only; no model imports, training or timings."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

import torch

BASE = "8625e93571400c11997c74fce067e4779760f0e3"
TREE = "022b0e09e2c47ba34f37f0233175fdbef4c36f52"
ENV_HASHES = {
    "pyproject.toml": "4a82d5d6157c9f1887676e61a3491f0d9b8034eae3c6298802ce80358f774ffc",
    "poetry.lock": "c218f70f0589378f769c8d401ec74822c843e652c8bef595c4226741e6041328",
    "environment.txt": "a916eb51a49d72e96d79791bb0ea73249e56ed0ecb0daee17cf744097f22b26d",
}
ROOT = Path(__file__).resolve().parents[2]
ALLOWED = {
    "docs/rsnn_ci02_clamp_contract.md",
    "scripts/research/rsnn_ci02_primitive_probe.py",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native(x, bound):
    return torch.clamp_min(x, bound)


def conditional(x, bound):
    return torch.where(x < bound, bound, x)


class ExplicitClamp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bound):
        ctx.save_for_backward(x)
        ctx.bound = bound
        return torch.clamp_min(x, bound)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return torch.where(x >= ctx.bound, grad, 0.0), None


def custom(x, bound):
    return ExplicitClamp.apply(x, bound)


def refined(x, bound):
    if not torch.is_grad_enabled() or not x.requires_grad:
        return native(x, bound)
    return conditional(x, bound)


OPS = dict(native=native, conditional=conditional,
           custom=custom, refined=refined)


def snapshot(x):
    y = x.detach().cpu().contiguous().reshape(-1)
    bits = y.view(torch.int32 if y.dtype == torch.float32 else torch.int64)
    width = y.element_size() * 8
    return {
        "shape": list(x.shape), "dtype": str(x.dtype),
        "device": str(x.device), "stride": list(x.stride()),
        "values": [repr(float(v)) for v in y.tolist()],
        "bits": [format(int(v) & ((1 << width) - 1), f"0{width // 4}x")
                 for v in bits.tolist()],
    }


def equal(a, b):
    # NaN payloads are captured but not used as a scientific equivalence gate.
    if any(a[k] != b[k] for k in ("shape", "dtype", "device")):
        return False
    return all(x == y or (u == "nan" and v == "nan")
               for x, y, u, v in zip(a["bits"], b["bits"],
                                      a["values"], b["values"]))


def scalar_oracle(x, h, bound):
    # Independent host scalar selection, using the bound rounded to input dtype.
    # Preserve input bits at equality as a proposed mathematical convention;
    # native signed-zero discrepancies are separately recorded, not waived.
    b = torch.tensor(bound, dtype=x.dtype).item()
    values = x.detach().cpu().reshape(-1).tolist()
    upstream = h.detach().cpu().reshape(-1).tolist()
    y = [b if a < b else a for a in values]
    g = [v if a >= b else 0.0 for a, v in zip(values, upstream)]
    return (torch.tensor(y, dtype=x.dtype, device=x.device).reshape(x.shape),
            torch.tensor(g, dtype=x.dtype, device=x.device).reshape(x.shape))


def fixtures(dtype, device, bound):
    b = torch.tensor(bound, dtype=dtype, device=device)
    lo = torch.nextafter(b, torch.full_like(b, -math.inf))
    hi = torch.nextafter(b, torch.full_like(b, math.inf))
    x = torch.stack((lo, b, hi, b - 1, b + 1, -b,
                     torch.zeros_like(b), -torch.zeros_like(b))).reshape(2, 4)
    h = torch.tensor([2., -3., 4., -5., 0., -0., 7., -8.],
                     dtype=dtype, device=device).reshape(2, 4)
    special = torch.tensor([math.nan, -math.inf, math.inf, -0.,
                            0., bound, bound - 1., bound + 1.],
                           dtype=dtype, device=device).reshape(2, 4)
    invalid_h = torch.tensor([math.nan, math.inf, -math.inf, -0.,
                              0., math.nan, math.inf, -math.inf],
                             dtype=dtype, device=device).reshape(2, 4)
    return (("finite", x, h), ("invalid_drive", special, h),
            ("invalid_upstream", x, invalid_h))


def run_case(x, h, bound, mode):
    result = {}
    for name, op in OPS.items():
        try:
            a = x.detach().clone(memory_format=torch.preserve_format)
            a.requires_grad_(mode != "no_requires_grad")
            context = (torch.no_grad() if mode == "no_grad" else
                       torch.inference_mode() if mode == "inference" else
                       torch.enable_grad())
            with context:
                y = op(a, bound)
                g = (torch.autograd.grad(y, a, h)[0]
                     if mode == "grad" else None)
            result[name] = {
                "input": snapshot(a), "forward": snapshot(y),
                "gradient": snapshot(g) if g is not None else None,
                "requires_grad": y.requires_grad,
            }
        except Exception:
            result[name] = {"error": traceback.format_exc()}
    ey, eg = scalar_oracle(x, h, bound)
    oracle = {"forward": snapshot(ey),
              "gradient": snapshot(eg) if mode == "grad" else None}
    control = result["native"]
    for row in result.values():
        if "error" in row or "error" in control:
            continue
        row["forward_native_exact"] = equal(row["forward"], control["forward"])
        row["forward_oracle_exact"] = equal(row["forward"], oracle["forward"])
        row["gradient_native_exact"] = (None if mode != "grad" else
                                        equal(row["gradient"], control["gradient"]))
        row["gradient_oracle_exact"] = (None if mode != "grad" else
                                        equal(row["gradient"], oracle["gradient"]))
        row["graph_expected"] = row["requires_grad"] == (mode == "grad")
    return oracle, result


def preflight(output):
    if git("status", "--porcelain", "--untracked-files=all").strip():
        raise RuntimeError("Dirty checkout")
    if git("rev-parse", BASE + "^{tree}").strip() != TREE:
        raise RuntimeError("Unexpected baseline tree")
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"],
                   cwd=ROOT, check=True)
    changes = git("diff", "--name-status", BASE, "HEAD").splitlines()
    if {line.split("\t")[-1] for line in changes} != ALLOWED or any(
            not line.startswith("A\t") for line in changes):
        raise RuntimeError("Unexpected changed paths: " + repr(changes))
    env = Path.home() / ".local/share/rsnn-envs/integration-ri-qualified"
    expected_python = env / ".venv/bin/python"
    if Path(sys.executable).absolute() != expected_python:
        raise RuntimeError("Wrong interpreter")
    if platform.python_version() != "3.11.15" or str(torch.__version__) != "2.13.0+cu130":
        raise RuntimeError("Unexpected Python/PyTorch")
    hashes = {name: sha(env / name) for name in ENV_HASHES}
    if hashes != ENV_HASHES:
        raise RuntimeError("Qualified manifest mismatch")
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"])
    (output / "live_freeze.txt").write_bytes(freeze)
    if freeze != (env / "environment.txt").read_bytes():
        raise RuntimeError("Live freeze differs from qualified inventory")
    pip = subprocess.run([sys.executable, "-m", "pip", "check"],
                         capture_output=True, text=True)
    (output / "pip_check.txt").write_text(pip.stdout + pip.stderr)
    pip.check_returncode()
    # Full pinned tracked text scan. Record broad terms, not only clamp_min.
    pattern = r"clamp|lower_bound|lower-bound|compute_activity|run_snn"
    grep = subprocess.run(["git", "grep", "-n", "-I", "-E", pattern,
                           BASE, "--"], cwd=ROOT, capture_output=True, text=True)
    if grep.returncode != 0:
        raise RuntimeError("Pinned inventory grep failed: " + grep.stderr)
    (output / "pinned_tree_inventory.txt").write_text(grep.stdout)
    (output / "baseline_tree.txt").write_text(git("ls-tree", "-r", BASE))
    return dict(base=BASE, tree=TREE, head=git("rev-parse", "HEAD").strip(),
                changes=changes, environment=hashes, python=sys.executable,
                torch=str(torch.__version__), cuda_build=torch.version.cuda,
                platform=platform.platform(), probe_sha256=sha(Path(__file__)),
                inventory_lines=len(grep.stdout.splitlines()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    # Keep evidence outside the checkout so preflight is meaningful.
    if output.is_relative_to(ROOT):
        raise ValueError("Output must be outside repository")
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "FAILED", "cases": [], "summary": {}}
    try:
        report["provenance"] = preflight(output)
        torch.set_num_threads(2)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required; no silent skip")
        report["gpu"] = torch.cuda.get_device_name(0)
        for device in ("cpu", "cuda:0"):
            for dtype in (torch.float32, torch.float64):
                for bound in (-0.5, 0.5, 0.0, -0.0, -0.1, 0.1):
                    for kind, x, h in fixtures(dtype, device, bound):
                        for layout in ("contiguous", "noncontiguous"):
                            a, g = (x, h) if layout == "contiguous" else (x.T, h.T)
                            for mode in ("grad", "no_grad", "no_requires_grad", "inference"):
                                # Nonfinite incoming gradients matter only for reverse AD.
                                if kind == "invalid_upstream" and mode != "grad":
                                    continue
                                oracle, rows = run_case(a, g, bound, mode)
                                report["cases"].append(dict(
                                    device=device, dtype=str(dtype), bound=repr(bound),
                                    kind=kind, layout=layout, mode=mode,
                                    upstream=snapshot(g), oracle=oracle, results=rows))
        native_errors = []
        for name in OPS:
            counts = dict(cases=0, errors=0, finite_forward_native_diff=0,
                          finite_gradient_native_diff=0, finite_forward_oracle_diff=0,
                          finite_gradient_oracle_diff=0, diagnostic_forward_diff=0,
                          diagnostic_gradient_diff=0, graph_diff=0)
            for i, case in enumerate(report["cases"]):
                row = case["results"][name]
                counts["cases"] += 1
                if "error" in row:
                    counts["errors"] += 1
                    if name == "native":
                        native_errors.append(i)
                    continue
                if not row.get("graph_expected", False):
                    counts["graph_diff"] += 1
                if case["kind"] == "finite":
                    for field in ("forward_native", "gradient_native",
                                  "forward_oracle", "gradient_oracle"):
                        if row.get(field + "_exact") is False:
                            counts["finite_" + field + "_diff"] += 1
                    # Signed zero differences are reported separately by exact
                    # oracle flags; numerical finite native contract must hold.
                    if name == "native":
                        for key in ("forward", "gradient"):
                            ref = case["oracle"][key]
                            if ref is not None and row[key]["values"] != ref["values"]:
                                if any(float(a) != float(b) for a, b in
                                       zip(row[key]["values"], ref["values"])):
                                    native_errors.append(i)
                else:
                    for key in ("forward", "gradient"):
                        if row.get(key + "_native_exact") is False:
                            counts["diagnostic_" + key + "_diff"] += 1
            report["summary"][name] = counts
        report["native_contract_failures"] = sorted(set(native_errors))
        if native_errors or report["summary"]["native"]["graph_diff"]:
            raise AssertionError("Native accepted finite contract failed")
        if git("status", "--porcelain", "--untracked-files=all").strip():
            raise RuntimeError("Checkout changed")
        report["status"] = "COMPLETE_READY_FOR_REVIEW"
    except Exception:
        report["failure"] = traceback.format_exc()
        raise
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"status": report["status"], "cases": len(report["cases"]),
                          "summary": report["summary"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
