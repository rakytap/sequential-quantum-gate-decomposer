"""Pytest hooks for the SQUANDER test tree.

Includes density-matrix regression-lane markers and optional CI per-test
start/finish timing logs (enabled when the CI environment variable is set).
"""

import os
import time
from pathlib import Path

import pytest


_ci_terminal = None
_ci_test_starts = {}


def pytest_configure(config):
    """Enable a live per-test clock only on CI runners.

    A job-level timeout kills pytest before its normal duration summary is
    produced.  Flushed start/finish records leave the active test visible in
    the log even when GitHub terminates the process.
    """
    global _ci_terminal
    if os.environ.get("CI"):
        _ci_terminal = config.pluginmanager.get_plugin("terminalreporter")


def pytest_sessionstart(session):
    """Initialize after the tests-level conftest has certainly been loaded."""
    global _ci_terminal
    if os.environ.get("CI"):
        _ci_terminal = session.config.pluginmanager.get_plugin("terminalreporter")


def pytest_runtest_logstart(nodeid, location):
    if _ci_terminal is None:
        return
    _ci_test_starts[nodeid] = time.perf_counter()
    _ci_terminal.write_line(f"CI TEST START  {nodeid}", flush=True)


def pytest_runtest_logfinish(nodeid, location):
    if _ci_terminal is None:
        return
    started = _ci_test_starts.pop(nodeid, None)
    elapsed = 0.0 if started is None else time.perf_counter() - started
    _ci_terminal.write_line(
        f"CI TEST FINISH {nodeid} ({elapsed:.3f} s)",
        flush=True,
    )


# Paths relative to tests/ that belong to the density-matrix project regression lane.
_DENSITY_MATRIX_INCLUDE_PREFIXES = (
    "density_matrix/",
    "partitioning/",
    "VQE/test_VQE.py",
)

# Under tests/; excluded from the density_matrix marker (general upstream tests).
_DENSITY_MATRIX_EXCLUDE_RELATIVE = frozenset(
    {
        "partitioning/test_partition.py",
        "VQE/test_shot_noise_measurement.py",
    }
)


def _relative_test_path(item: pytest.Item) -> str | None:
    """Return path under tests/ using forward slashes, or None if not under tests/."""
    try:
        path = Path(str(item.fspath))
    except AttributeError:
        path = Path(item.path)
    parts = path.parts
    if "tests" not in parts:
        return None
    idx = parts.index("tests")
    return "/".join(parts[idx + 1 :])


def _is_density_matrix_regression_test(relative: str) -> bool:
    if relative in _DENSITY_MATRIX_EXCLUDE_RELATIVE:
        return False
    return any(
        relative == prefix or relative.startswith(prefix)
        for prefix in _DENSITY_MATRIX_INCLUDE_PREFIXES
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Auto-apply density_matrix marker to tests in the density-matrix project track."""
    marker = pytest.mark.density_matrix
    for item in items:
        relative = _relative_test_path(item)
        if relative is None:
            continue
        if _is_density_matrix_regression_test(relative):
            item.add_marker(marker)
