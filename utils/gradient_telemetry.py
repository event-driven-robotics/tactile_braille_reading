"""Sparse BPTT component-gradient measurements; never replace the optimizer gradient."""
import torch

MATRICES = ("input", "recurrent", "output")
COMPONENTS = ("classification", "l1", "l2")
SUFFIXES = (
    "classification_l2_norm", "l1_l2_norm", "l2_l2_norm", "total_l2_norm",
    "classification_l1_cosine", "classification_l2_cosine", "l1_l2_cosine",
    "sum_residual_l2_norm",
)


def validate_gradient_interval(params):
    interval = params.get('gradient_sample_interval', 0)
    if type(interval) is not int or interval < 0:
        raise ValueError('Gradient sample interval must be a nonnegative integer.')
    if interval and (params.get('eprop') or params.get('inference_only')):
        raise ValueError('Gradient telemetry requires BPTT training, not e-prop or inference-only.')
    return interval


def sample_epoch(epoch, budget, interval):
    return interval > 0 and (epoch == 1 or epoch % interval == 0 or epoch == budget)


def empty_gradient_record():
    return {
        "gradient_sampled": False, "gradient_batch_index": float("nan"),
        "gradient_batch_size": float("nan"), "gradient_measurement_seconds": 0.0,
        **{f"gradient_{m}_{s}": float("nan") for m in MATRICES for s in SUFFIXES},
    }


def component_gradients(losses, weights, coefficients):
    """Use the current graph and actual trainable master tensors, not proxies.

    A disconnected component or zero coefficient is exactly zero on a
    trainable matrix. Frozen matrices are omitted, not treated as zeros.
    Keep the graph for the original total-loss backward.
    """
    active = tuple(w for w in weights if w.requires_grad)
    if not active:
        raise ValueError('Gradient telemetry requires at least one trainable master.')
    results = []
    for loss, coefficient in zip(losses, coefficients):
        if coefficient == 0 or not loss.requires_grad:
            values = (None,) * len(active)
        else:
            values = torch.autograd.grad(loss, active, retain_graph=True,
                                         create_graph=False, allow_unused=True)
        results.append(tuple(torch.zeros_like(w) if g is None else g.detach()
                             for w, g in zip(active, values)))
    return tuple(results)


@torch.no_grad()
def summarize_gradients(weights, components):
    """Compare component sum against the actual total backward, in float64."""
    names, values = [], []
    active_index = 0
    for name, weight in zip(MATRICES, weights):
        if not weight.requires_grad:
            continue
        if weight.grad is None:
            raise RuntimeError("Missing total gradient on sampled trainable matrix.")
        a, b, c = (part[active_index].reshape(-1).to(torch.float64) for part in components)
        total = weight.grad.detach().reshape(-1).to(torch.float64)
        active_index += 1
        na, nb, nc, nt = (torch.linalg.vector_norm(x) for x in (a, b, c, total))

        def cosine(x, y, nx, ny):
            return torch.where((nx > 0) & (ny > 0),
                               (torch.dot(x, y) / (nx * ny)).clamp(-1, 1),
                               torch.full_like(nx, float("nan")))

        names.extend(f"gradient_{name}_{suffix}" for suffix in SUFFIXES)
        values.extend((na, nb, nc, nt, cosine(a, b, na, nb), cosine(a, c, na, nc),
                       cosine(b, c, nb, nc), torch.linalg.vector_norm(a + b + c - total)))
        # Check actual vector entries, including disconnected/zero terms.
        names.append(f"_finite_{name}")
        values.append(torch.stack([torch.isfinite(x).all() for x in (a,b,c,total)]).all().to(torch.float64))
    if not values:
        raise ValueError('Gradient telemetry requires at least one trainable master.')
    observed = dict(zip(names, torch.stack(values).cpu().tolist()))
    import math
    for key, value in observed.items():
        if key.startswith("_finite_"):
            if value != 1:
                raise FloatingPointError("Non-finite sampled gradient.")
        elif not key.endswith("_cosine") and not math.isfinite(value):
            raise FloatingPointError("Non-finite sampled gradient norm.")
    return {k:v for k,v in observed.items() if not k.startswith("_finite_")}
