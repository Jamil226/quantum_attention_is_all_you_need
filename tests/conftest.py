"""Pytest configuration, sys.path setup, and automated inequality violation logger."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List

import pytest

IMPL_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = IMPL_DIR
RESULTS_LOG_DIR = WORKSPACE_DIR / "results" / "logs"

if str(IMPL_DIR) not in sys.path:
    sys.path.insert(0, str(IMPL_DIR))

_INEQUALITY_RECORDS: List[Dict[str, object]] = []


def record_inequality(
    test_name: str,
    lhs: float,
    rhs: float,
    tol: float,
    passed: bool,
) -> None:
    """Append inequality verification telemetry without altering assertions."""
    _INEQUALITY_RECORDS.append(
        {
            "test_name": test_name,
            "lhs": f"{lhs:.12g}",
            "rhs": f"{rhs:.12g}",
            "violation": f"{lhs - rhs:.6e}",
            "tolerance": f"{tol:.3e}",
            "status": "PASS" if passed else "FAIL",
        }
    )


@pytest.fixture
def inequality_recorder():
    """Fixture providing the inequality audit logger."""
    return record_inequality


def pytest_sessionfinish(session, exitstatus):
    """Persist recorded LHS/RHS/tolerance inequality summary after pytest run."""
    if not _INEQUALITY_RECORDS:
        return
    RESULTS_LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_LOG_DIR / "pytest_inequality_audit.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["test_name", "lhs", "rhs", "violation", "tolerance", "status"],
        )
        writer.writeheader()
        writer.writerows(_INEQUALITY_RECORDS)
