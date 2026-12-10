"""Opt-in detached master and effective forward-weight epoch changes.

Uses the actual fixed-grid STE quantizer. Comparing effective weights, not
nominal integer codes, also handles finite-precision high-bit grids correctly.
"""
import torch
from .neuron_models import normalize_quantization_bits, quantize_weight


class WeightTelemetry:
    """Keep only the previous epoch's master and quantized representation."""
    def __init__(self, layers, bits):
        self.bits = normalize_quantization_bits(bits)
        self.previous = self.snapshot(layers)

    @torch.no_grad()
    def snapshot(self, layers):
        weights = {"input": layers[0].ff_weights, "recurrent": layers[0].rec_weights,
                   "output": layers[1].ff_weights}
        masters = {name: value.detach().clone() for name, value in weights.items()}
        effective = ({name: quantize_weight(value, self.bits).detach()
                      for name, value in masters.items()} if self.bits is not None else {})
        return masters, effective

    @torch.no_grad()
    def measure(self, layers):
        """Compare epoch-end weights to previous epoch-end (initial weights at epoch 1)."""
        masters, effective = self.snapshot(layers)
        prev_master, prev_effective = self.previous
        names, values = [], []
        for name, weight in masters.items():
            previous = prev_master[name]
            delta = weight - previous
            denominator = torch.linalg.vector_norm(previous)
            numerator = torch.linalg.vector_norm(delta)
            relative = torch.where(denominator > 0, numerator / denominator,
                                   torch.full_like(denominator, float("nan")))
            prefix = f"weight_{name}_"
            names.extend([prefix+"master_relative_l2_change", prefix+"master_mean_abs_change",
                          prefix+"effective_changed_fraction", prefix+"effective_mean_abs_change"])
            values.extend([relative, delta.abs().mean()])
            if self.bits is None:
                values.extend([torch.full_like(relative, float("nan"))]*2)
            else:
                qdelta = effective[name] - prev_effective[name]
                values.extend([(qdelta != 0).to(weight.dtype).mean(), qdelta.abs().mean()])
        self.previous = (masters, effective)
        # One small host transfer per enabled epoch; no extra inference or RNG.
        return dict(zip(names, torch.stack(values).cpu().tolist()))
