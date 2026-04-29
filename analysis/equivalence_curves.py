from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from sklearn.isotonic import IsotonicRegression


def _to_df(records: List[Dict]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    return pd.DataFrame.from_records(records)


def fit_isorecall_curves(records: List[Dict], targets: List[float], k: int = 10) -> Dict[str, List[Dict]]:
    df = _to_df(records)
    if df.empty:
        return {}
    df = df[df["k"] == k].copy()
    curves: Dict[str, List[Dict]] = {}

    for target in targets:
        eligible = df[df["recall"] >= target]
        if eligible.empty:
            curves[str(target)] = []
            continue
        # Best (smallest qb) configuration for each retention that still meets target.
        agg = eligible.groupby("retention_pct", as_index=False)["quantization_bits"].min()
        x = agg["retention_pct"].to_numpy()
        y = agg["quantization_bits"].to_numpy()
        order = np.argsort(x)
        x = x[order]
        y = y[order]
        iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
        y_fit = iso.fit_transform(x, y)
        if len(x) >= 4:
            spline = UnivariateSpline(x, y_fit, k=3, s=0.5)
            xs = np.linspace(float(x.min()), float(x.max()), 100)
            ys = spline(xs)
        else:
            xs = x
            ys = y_fit
        curves[str(target)] = [
            {"retention_pct": float(px), "quantization_bits": float(py)} for px, py in zip(xs, ys, strict=False)
        ]
    return curves


def pareto_frontier_mask(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    maximize_y: bool = True,
) -> "pd.Series":
    """Boolean mask: True for points on the lower-left envelope (min x / max y Pareto frontier)."""
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return pd.Series([False] * len(df), index=df.index, dtype=bool)
    x = df[x_col].to_numpy(dtype=float, copy=False)
    y = df[y_col].to_numpy(dtype=float, copy=False)
    # np.lexsort: last key is primary → sort by x asc, then y desc (maximize recall at equal memory)
    if maximize_y:
        order = np.lexsort((-y, x))
    else:
        order = np.lexsort((y, x))
    best = -np.inf if maximize_y else np.inf
    is_front = np.zeros(len(df), dtype=bool)
    for j in order:
        yj = float(y[j])
        improves = (yj > best) if maximize_y else (yj < best)
        if improves:
            best = yj
            is_front[j] = True
    return pd.Series(is_front, index=df.index, dtype=bool)


def pareto_frontier(
    records: List[Dict],
    x_col: str,
    y_col: str,
    maximize_y: bool = True,
) -> List[Dict]:
    df = _to_df(records)
    if df.empty:
        return []
    m = pareto_frontier_mask(df, x_col, y_col, maximize_y=maximize_y)
    front = df.loc[m].copy()
    if front.empty:
        return []
    # Stable presentation order: sort by x, then y (desc if maximizing)
    x = front[x_col].to_numpy(dtype=float, copy=False)
    yf = front[y_col].to_numpy(dtype=float, copy=False)
    order = np.lexsort((-yf, x) if maximize_y else (yf, x))
    return front.iloc[order].to_dict(orient="records")
