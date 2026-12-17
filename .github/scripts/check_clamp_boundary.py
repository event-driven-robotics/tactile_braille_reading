"""CI-only CPU diagnostic for the approved clamp boundary convention."""
import argparse
import platform

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--require-accepted", action="store_true")
    args = parser.parse_args()
    print("Python:", platform.python_version(), flush=True)
    print("PyTorch:", torch.__version__, flush=True)
    print("CUDA build:", torch.version.cuda, flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    if str(torch.__version__).split("+", 1)[0] != args.version:
        raise RuntimeError("Unexpected PyTorch version")

    accepted = [0.0, 1.0, 1.0]
    suspected = [0.0, 0.0, 1.0]
    observed = {}
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor(
            [-0.75, -0.5, -0.25], dtype=dtype,
            device="cpu", requires_grad=True,
        )
        y = torch.clamp_min(x, -0.5)
        y.sum().backward()
        forward, gradient = y.tolist(), x.grad.tolist()
        observed[str(dtype)] = gradient
        print(f"{dtype}: forward={forward}, gradient={gradient}", flush=True)
        if forward != [-0.5, -0.5, -0.25]:
            raise AssertionError("Unexpected clamp forward values")
    if all(g == accepted for g in observed.values()):
        print("BOUNDARY RESULT: ACCEPTED_GE", flush=True)
    elif all(g == suspected for g in observed.values()):
        print("BOUNDARY RESULT: STRICT_GT", flush=True)
    else:
        print("BOUNDARY RESULT: OTHER_OR_DTYPE_DEPENDENT", flush=True)
    if args.require_accepted and any(g != accepted for g in observed.values()):
        raise AssertionError("Accepted clamp boundary gradient not preserved")


if __name__ == "__main__":
    main()
