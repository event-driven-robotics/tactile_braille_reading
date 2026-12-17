"""Fast checks of the RI acceptance harness; no real data or CUDA launch."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "scripts/research/rsnn_research_integration_validation.py"


def test_matrix_contract(monkeypatch):
    monkeypatch.syspath_prepend(str(PROBE.parent))
    import rsnn_research_integration_validation as runner
    rows = runner.cases()
    assert len(rows) == 18
    assert {v["metric"] for v in rows.values()} == {"expected_accuracy"}
    assert len(runner.SAMPLE) == 8
    assert len(runner.GRADIENT) == 4
    assert len(runner.COMBINED) == 2
    assert runner.BUDGET == dict(pairs=64, executions=100, updates=300)
    assert sum(v["epochs"] * ((v["samples"]+v["batch"]-1)//v["batch"])
               for v in rows.values()) == 54
    assert sum(rows[k]["epochs"] * ((rows[k]["samples"]+rows[k]["batch"]-1)//rows[k]["batch"])
               for variant in (runner.SAMPLE, runner.GRADIENT, runner.COMBINED) for k in variant) == 42


@pytest.mark.parametrize("case,variant", [("bptt_linear_float64", "combined"),
                                          ("bellec_c2", "sample")])
def test_cpu_acceptance_harness_smoke(tmp_path, monkeypatch, case, variant):
    """Two tiny isolated candidate arms; validates the harness, not final RI acceptance."""
    monkeypatch.syspath_prepend(str(PROBE.parent))
    import rsnn_research_integration_validation as runner
    env = dict(os.environ, PYTHONHASHSEED="0", MPLBACKEND="Agg",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    arms = []
    for mode in ("off", variant):
        dest = tmp_path / mode
        dest.mkdir()
        proc = subprocess.run([sys.executable, str(PROBE), "--worker",
                               "--role", "candidate", "--device", "cpu",
                               "--variant", mode, "--case", case, "--output", str(dest)],
                              cwd=ROOT, env=env, text=True, capture_output=True)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        state = json.loads((dest/"worker.json").read_text())
        assert state["status"] == "COMPLETE" and set(state["cases"]) == {case}
        arms.append(json.loads((dest/state["cases"][case]).read_text()))
    runner.exact(*arms)
    assert "sample_records" not in arms[0] and "sample_records" in arms[1]
