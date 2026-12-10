"""Offline-only, causal stopping research. No torch or training-loop dependency."""
from dataclasses import dataclass
from math import isfinite, log
from statistics import median


@dataclass(frozen=True)
class Observation:
    epoch: int
    accuracy: float
    nll: float | None = None
    margin: float | None = None
    tie: float | None = None
    entropy: float | None = None
    hidden: float | None = None
    silence: float | None = None
    train_accuracy: float | None = None
    macro: float | None = None
    per_class: tuple[float | None, ...] | None = None
    seconds: float | None = None

    def __post_init__(self):
        if self.epoch < 1:
            raise ValueError("Invalid epoch")
        for key in ("accuracy", "tie", "entropy", "silence", "train_accuracy", "macro"):
            value = getattr(self, key)
            if value is not None and (not isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"Invalid {key}: {value}")
        if self.accuracy is None:
            raise ValueError("Missing validation accuracy")
        for key in ("nll", "margin", "hidden", "seconds"):
            value = getattr(self, key)
            if value is not None and (not isfinite(value) or (key != "margin" and value < 0)):
                raise ValueError(f"Invalid {key}: {value}")
        if self.per_class is not None and any(
            x is not None and (not isfinite(x) or not 0 <= x <= 1) for x in self.per_class
        ):
            raise ValueError("Invalid per-class accuracy")


@dataclass(frozen=True)
class Policy:
    kind: str = "full"
    warmup: int = 20
    patience: int = 8
    window: int = 3
    accuracy_delta: float = 0.0
    nll_delta: float = .01  # absolute change in NLL / ln(C)
    margin_delta: float = 0.0  # native score units; within-run only
    guard: int = 25
    accumulate: bool = True
    legacy_threshold: float = .05
    uniform_tolerance: float = .01
    hidden_delta: float = 0.0

    def __post_init__(self):
        if self.kind not in {"full", "fixed", "legacy", "patience", "dual", "margin", "uniform"}:
            raise ValueError("Unknown policy")
        if min(self.warmup, self.patience, self.window, self.guard) < 1:
            raise ValueError("Epoch parameters must be positive")
        for key in ("accuracy_delta", "nll_delta", "margin_delta", "legacy_threshold",
                    "uniform_tolerance", "hidden_delta"):
            value = getattr(self, key)
            if not isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key}")


@dataclass(frozen=True)
class Decision:
    stop: bool
    reason: str


def trend(history, field, window):
    """Recent median minus prior median; None if evidence is missing."""
    values = [getattr(row, field) for row in history[-2 * window:]]
    if len(values) != 2 * window or any(v is None for v in values):
        return None
    return median(values[window:]) - median(values[:window])


def decide(history, policy, classes, *, score_type, metric):
    """Evaluate an observed prefix only. Epochs are one-based and contiguous.

    No checkpoint selection here. Missing diagnostics protect against a stop.
    The legacy rule is a historical comparator, not a supported expected-mode rule.
    """
    if classes < 2 or not history or any(r.epoch != i for i, r in enumerate(history, 1)):
        raise ValueError("Invalid class count or noncontiguous prefix")
    p, t = policy, history[-1].epoch
    def no(reason):
        return Decision(False, reason)

    if p.kind == "full":
        return no("disabled")
    if p.kind == "legacy" and metric != "legacy_accuracy":
        return no("legacy_inapplicable")
    if t < p.warmup:
        return no("warmup")
    if p.kind == "fixed":
        return Decision(True, "fixed_budget")
    if p.kind == "legacy":
        a = history[-1].train_accuracy
        return Decision(t == p.warmup and a is not None and a < 1/classes+p.legacy_threshold,
                        "legacy_chance_check")
    # Keep meaningful improvement reference separate from exact checkpoint maximum.
    reference, last = history[0].accuracy, 1
    for row in history[1:]:
        gain = row.accuracy - reference
        if gain > 0 and gain + 1e-12 >= p.accuracy_delta:
            reference, last = row.accuracy, row.epoch
    if not p.accumulate:
        last = max(last, p.warmup)
    if t-last < p.patience:
        return no("accuracy_progress")
    if p.kind == "patience":
        return Decision(True, "accuracy_plateau")
    if metric != "expected_accuracy":
        return no("diagnostic_policy_requires_expected_accuracy")
    delta = trend(history, "nll", p.window)
    if delta is None:
        return no("missing_nll")
    if -delta/log(classes) > p.nll_delta:
        return no("nll_progress")
    if p.kind == "dual":
        return Decision(True, "accuracy_nll_plateau")
    delta = trend(history, "margin", p.window)
    if delta is None:
        return no("missing_margin")
    if delta > p.margin_delta:
        return no("margin_progress")
    if p.kind == "margin":
        return Decision(True, "accuracy_nll_margin_plateau")
    # Uniform policy is deliberately stricter than margin policy.
    if t < p.guard:
        return no("uniform_guard")
    recent = history[-p.window:]
    if len(recent) != p.window:
        return no("missing_uniform_history")
    for r in recent:
        if any(v is None for v in (r.tie, r.entropy, r.nll, r.margin, r.hidden)):
            return no("missing_uniform_diagnostics")
        if not (r.tie >= 1-p.uniform_tolerance and
                r.entropy >= 1-p.uniform_tolerance and
                abs(r.nll/log(classes)-1) <= p.uniform_tolerance and
                abs(r.accuracy-1/classes) <= p.uniform_tolerance):
            return no("not_uniform")
    hidden = trend(history, "hidden", p.window)
    if hidden is None or abs(hidden) > p.hidden_delta:
        return no("hidden_activity_changing_or_missing")
    # Do not require physical output silence for e-prop. Uniform is not proof of death.
    if score_type == "output_spike_count" and any(r.silence is None for r in recent):
        return no("missing_bptt_silence")
    return Decision(True, "persistent_uniform_plateau")


def replay(history, policy, classes, *, score_type, metric):
    """Return one-based stop epoch and reason; never alter the source history."""
    if not history:
        raise ValueError("Empty trajectory")
    for i in range(1, len(history)+1):
        decision = decide(history[:i], policy, classes, score_type=score_type, metric=metric)
        if decision.stop and i < len(history):
            return i, decision.reason
    return len(history), "full_budget"
