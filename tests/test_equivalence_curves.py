"""Tests for the recall-surface aggregation helpers in
:mod:`analysis.equivalence_curves`.

Runnable both with ``pytest`` and directly via ``python tests/test_equivalence_curves.py``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.equivalence_curves import (  # noqa: E402
    aggregate_recall_surfaces,
    build_recall_surface,
    fit_isorecall_curves,
    fit_isorecall_curves_per_method,
)


def _toy_records(method: str = "prefix", dataset: str = "ds0", k: int = 10):
    """Tiny grid of (retention_pct, qb) combinations that gives a non-trivial recall surface."""
    rows = []
    for p in (50.0, 100.0):
        for qb in (1, 4, 8):
            recall = 0.4 + 0.05 * qb + 0.002 * p
            rows.append(
                {
                    "dataset": dataset,
                    "slicing_method": method,
                    "retention_pct": p,
                    "quantization_bits": qb,
                    "k": k,
                    "recall": recall,
                    "recall_mean": recall,
                    "memory_bits_per_vec": 768.0 * (p / 100.0) * qb,
                }
            )
    return rows


def test_build_recall_surface_pivot_shape():
    df = pd.DataFrame.from_records(_toy_records())
    surface = build_recall_surface(df, dataset="ds0", slicing_method="prefix", k=10)
    assert not surface.empty
    assert list(surface.index) == [50.0, 100.0]
    assert list(surface.columns) == [1, 4, 8]
    assert surface.shape == (2, 3)
    # Sanity: monotonic increase with qb on each retention row.
    for row in surface.to_numpy():
        assert np.all(np.diff(row) > 0)


def test_build_recall_surface_uses_recall_when_no_recall_mean():
    rows = _toy_records()
    for r in rows:
        r.pop("recall_mean")
    df = pd.DataFrame.from_records(rows)
    surface = build_recall_surface(df, dataset="ds0", slicing_method="prefix", k=10)
    assert not surface.empty
    assert surface.shape == (2, 3)


def test_build_recall_surface_returns_empty_for_missing_slice():
    df = pd.DataFrame.from_records(_toy_records())
    surface = build_recall_surface(df, dataset="missing", slicing_method="prefix", k=10)
    assert surface.empty


def test_aggregate_recall_surfaces_full_dim_normalization():
    s1 = build_recall_surface(
        pd.DataFrame.from_records(_toy_records(dataset="ds0")),
        dataset="ds0",
        slicing_method="prefix",
        k=10,
    )
    s2 = build_recall_surface(
        pd.DataFrame.from_records(_toy_records(dataset="ds1")),
        dataset="ds1",
        slicing_method="prefix",
        k=10,
    )
    aggregated = aggregate_recall_surfaces([s1, s2], normalize="full_dim")
    assert not aggregated.empty
    assert aggregated.shape == s1.shape
    arr = aggregated.to_numpy()
    finite = arr[np.isfinite(arr)]
    assert finite.size > 0
    assert finite.min() >= 0.0
    assert finite.max() <= 1.05
    # The reference cell (largest qb, largest retention) must equal 1 after normalization.
    assert math.isclose(float(aggregated.iloc[-1, -1]), 1.0, rel_tol=1e-9, abs_tol=1e-9)


def test_aggregate_recall_surfaces_handles_misaligned_axes():
    base = pd.DataFrame.from_records(_toy_records(dataset="ds0"))
    s1 = build_recall_surface(base, dataset="ds0", slicing_method="prefix", k=10)
    # s2 is missing the qb=4 column to exercise reindex/NaN-merge behavior.
    rows2 = [r for r in _toy_records(dataset="ds1") if r["quantization_bits"] != 4]
    s2 = build_recall_surface(
        pd.DataFrame.from_records(rows2), dataset="ds1", slicing_method="prefix", k=10
    )
    aggregated = aggregate_recall_surfaces([s1, s2], normalize="none")
    assert not aggregated.empty
    assert set(aggregated.columns) == {1, 4, 8}
    # qb=4 must have a value (only present in s1; aggregated to that single value).
    col4 = aggregated[4].to_numpy()
    assert np.all(np.isfinite(col4))


def test_aggregate_recall_surfaces_empty_input():
    assert aggregate_recall_surfaces([], normalize="full_dim").empty
    assert aggregate_recall_surfaces([pd.DataFrame()], normalize="full_dim").empty


def test_fit_isorecall_curves_per_method_matches_legacy_for_single_method():
    records = _toy_records(method="prefix")
    targets = [0.5, 0.6, 0.7]
    legacy = fit_isorecall_curves(records, targets=targets, k=10)
    grouped = fit_isorecall_curves_per_method(records, targets=targets, k=10)
    assert "prefix" in grouped
    assert set(grouped["prefix"].keys()) == set(legacy.keys())
    for t in legacy:
        assert grouped["prefix"][t] == legacy[t]


def test_fit_isorecall_curves_per_method_separates_methods():
    records = _toy_records(method="prefix") + _toy_records(method="random")
    grouped = fit_isorecall_curves_per_method(records, targets=[0.6], k=10)
    assert set(grouped.keys()) == {"prefix", "random"}
    for method, curves in grouped.items():
        assert "0.6" in curves


def _run_all_tests() -> int:
    failures = 0
    for name, obj in list(globals().items()):
        if name.startswith("test_") and callable(obj):
            try:
                obj()
                print(f"PASS  {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL  {name}: {exc!r}")
    return failures


if __name__ == "__main__":
    sys.exit(_run_all_tests())
