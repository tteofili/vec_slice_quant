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


def pareto_frontier(
    records: List[Dict],
    x_col: str,
    y_col: str,
    maximize_y: bool = True,
) -> List[Dict]:
    df = _to_df(records)
    if df.empty:
        return []
    df = df.sort_values(x_col, ascending=True).reset_index(drop=True)
    best_y = -np.inf if maximize_y else np.inf
    frontier_idx = []
    for idx, row in df.iterrows():
        y = float(row[y_col])
        improves = y > best_y if maximize_y else y < best_y
        if improves:
            frontier_idx.append(idx)
            best_y = y
    return df.loc[frontier_idx].to_dict(orient="records")
