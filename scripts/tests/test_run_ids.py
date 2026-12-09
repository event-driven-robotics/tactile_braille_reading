"""Regression tests for independent artifact directories in parallel runs."""

from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from utils.run_ids import create_run_directories, generate_run_id


@pytest.fixture
def roots(tmp_path):
    return {
        "fig_path": str(tmp_path / "figures"),
        "model_path": str(tmp_path / "models"),
        "results_path": str(tmp_path / "results"),
        "log_path": str(tmp_path / "logs"),
    }


def test_run_id_contains_microseconds_and_pid():
    timestamp = datetime(2026, 12, 9, 11, 55, 30, 123456)
    with patch("utils.run_ids.datetime") as clock, patch("utils.run_ids.os.getpid", return_value=27184):
        clock.now.return_value = timestamp
        assert generate_run_id() == "20261209_115530_123456_27184"


def test_same_instant_different_processes_have_independent_outputs(roots):
    timestamp = datetime(2026, 12, 9, 11, 55, 30, 123456)
    with patch("utils.run_ids.datetime") as clock, patch("utils.run_ids.os.getpid", side_effect=[1001, 1002, 1003]):
        clock.now.return_value = timestamp
        runs = [create_run_directories(roots) for _ in range(3)]

    assert len({run[0] for run in runs}) == 3
    for run in runs:
        assert all(Path(directory).is_dir() for directory in run[1:])
        assert all(Path(directory).name == run[0] for directory in run[1:])
        (Path(run[3]) / "experiment_parameters.json").write_text(run[0])
    for run in runs:
        assert (Path(run[3]) / "experiment_parameters.json").read_text() == run[0]


def test_same_process_different_microseconds_have_different_ids():
    with patch("utils.run_ids.datetime") as clock, patch("utils.run_ids.os.getpid", return_value=1001):
        clock.now.side_effect = [
            datetime(2026, 12, 9, 11, 55, 30, 123456),
            datetime(2026, 12, 9, 11, 55, 30, 123457),
        ]
        assert generate_run_id() != generate_run_id()


def test_automatic_collision_does_not_overwrite_results(roots):
    with patch("utils.run_ids.generate_run_id", return_value="fixed_id"):
        first = create_run_directories(roots)
        marker = Path(first[3]) / "experiment_parameters.json"
        marker.write_text("original")
        with pytest.raises(FileExistsError):
            create_run_directories(roots)
        assert marker.read_text() == "original"


def test_explicit_nni_id_is_preserved(roots):
    with patch("utils.run_ids.generate_run_id") as generate:
        run = create_run_directories(roots, run_id="nni_trial_1")
        assert run[0] == "nni_trial_1"
        assert all(Path(directory).name == "nni_trial_1" for directory in run[1:])
        assert create_run_directories(roots, run_id="nni_trial_1") == run
        generate.assert_not_called()
