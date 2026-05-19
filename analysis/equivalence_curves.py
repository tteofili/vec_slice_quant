from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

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


def fit_isorecall_curves_per_method(
    records: List[Dict],
    targets: List[float],
    k: int = 10,
    *,
    methods: Optional[Sequence[str]] = None,
    method_col: str = "slicing_method",
) -> Dict[str, Dict[str, List[Dict]]]:
    """Per-method iso-recall curves.

    Returns a nested mapping ``{method: {target: [{retention_pct, quantization_bits}, ...]}}``.
    Missing methods (or methods with no eligible points) are still represented with empty
    inner dicts to make downstream small-multiples plotting straightforward.
    """
    df = _to_df(records)
    if df.empty or method_col not in df.columns:
        return {}
    if methods is None:
        method_values = sorted(df[method_col].dropna().astype(str).unique().tolist())
    else:
        method_values = [str(m) for m in methods]
    out: Dict[str, Dict[str, List[Dict]]] = {}
    for method in method_values:
        sub = df[df[method_col].astype(str) == str(method)]
        if sub.empty:
            out[method] = {str(t): [] for t in targets}
            continue
        out[method] = fit_isorecall_curves(sub.to_dict(orient="records"), targets=targets, k=k)
    return out


def build_recall_surface(
    df: pd.DataFrame,
    *,
    dataset: Optional[str] = None,
    slicing_method: Optional[str] = None,
    k: Optional[int] = None,
    metric_mean: str = "recall_mean",
    retention_col: str = "retention_pct",
    qb_col: str = "quantization_bits",
) -> pd.DataFrame:
    """Pivot an aggregated frame into a (retention_pct, quantization_bits) recall surface.

    The input is typically the output of ``_aggregate_with_uncertainty`` in
    ``analysis/figure_generation.py``: rows have ``recall_mean`` (or any
    ``metric_mean`` column), plus the grouping columns. If the frame is raw
    records, ``recall`` is also accepted as a fallback for ``metric_mean``.

    Returns an empty ``pd.DataFrame`` when the requested slice is empty or the
    columns are missing. Index is sorted ``retention_pct`` ascending and
    columns are sorted ``quantization_bits`` ascending.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    needed = {retention_col, qb_col}
    if not needed.issubset(df.columns):
        return pd.DataFrame()
    metric = metric_mean if metric_mean in df.columns else (
        "recall" if "recall" in df.columns else None
    )
    if metric is None:
        return pd.DataFrame()
    sub = df
    if dataset is not None and "dataset" in sub.columns:
        sub = sub[sub["dataset"].astype(str) == str(dataset)]
    if slicing_method is not None and "slicing_method" in sub.columns:
        sub = sub[sub["slicing_method"].astype(str) == str(slicing_method)]
    if k is not None and "k" in sub.columns:
        sub = sub[sub["k"] == int(k)]
    if sub.empty:
        return pd.DataFrame()
    sub = sub[[retention_col, qb_col, metric]].copy()
    sub[retention_col] = pd.to_numeric(sub[retention_col], errors="coerce")
    sub[qb_col] = pd.to_numeric(sub[qb_col], errors="coerce")
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    sub = sub.dropna(subset=[retention_col, qb_col])
    if sub.empty:
        return pd.DataFrame()
    pivot = sub.pivot_table(
        index=retention_col,
        columns=qb_col,
        values=metric,
        aggfunc="mean",
    )
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)
    return pivot


def _normalize_surface(surface: pd.DataFrame, *, mode: str) -> pd.DataFrame:
    """Normalize a recall surface for cross-dataset/model averaging.

    - ``mode="none"``: return as-is.
    - ``mode="full_dim"``: divide by the recall at the largest ``(qb, retention_pct)``
      cell present (typically ``qb=8, retention_pct=100``). When that cell is
      missing or non-positive, divide by the maximum value of the surface
      instead. Empty surfaces are returned unchanged.
    """
    if surface is None or surface.empty:
        return surface
    if mode == "none":
        return surface.astype(float)
    if mode != "full_dim":
        raise ValueError(f"Unknown normalize mode: {mode!r}")
    s = surface.astype(float).copy()
    # Largest qb x largest retention as the canonical "full" cell.
    try:
        ref = float(s.iloc[-1, -1])
    except (IndexError, ValueError):
        ref = float("nan")
    if not np.isfinite(ref) or ref <= 0.0:
        ref_candidate = float(np.nanmax(s.to_numpy())) if s.size else float("nan")
        ref = ref_candidate if np.isfinite(ref_candidate) and ref_candidate > 0.0 else 1.0
    return s / ref


def aggregate_recall_surfaces(
    surfaces: Iterable[pd.DataFrame],
    *,
    normalize: str = "full_dim",
) -> pd.DataFrame:
    """Average a list of recall surfaces into a single (retention_pct, qb) surface.

    Each surface is normalized via :func:`_normalize_surface` before averaging
    so that datasets/models with different absolute recall ranges contribute
    comparably. Cells missing in some surfaces are averaged across the
    surfaces where they are present (mean ignoring NaNs); cells missing
    everywhere remain ``NaN``.
    """
    frames: List[pd.DataFrame] = []
    for s in surfaces:
        if s is None or s.empty:
            continue
        frames.append(_normalize_surface(s, mode=normalize))
    if not frames:
        return pd.DataFrame()
    all_rows = sorted(set().union(*[set(f.index.tolist()) for f in frames]))
    all_cols = sorted(set().union(*[set(f.columns.tolist()) for f in frames]))
    aligned = [f.reindex(index=all_rows, columns=all_cols) for f in frames]
    stack = np.stack([f.to_numpy(dtype=float) for f in aligned], axis=0)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(stack, axis=0)
    return pd.DataFrame(mean, index=all_rows, columns=all_cols)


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
