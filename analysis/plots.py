from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Set

import numpy as np
import matplotlib

# Non-interactive backend for CLI/script environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from analysis.equivalence_curves import pareto_frontier_mask


def _ensure_parent(out_path: str) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _coerce_df(records_or_df) -> pd.DataFrame:
    if isinstance(records_or_df, pd.DataFrame):
        return records_or_df.copy()
    if not records_or_df:
        return pd.DataFrame()
    return pd.DataFrame.from_records(records_or_df)


def _marker_cycle():
    return ["o", "s", "^", "D", "P", "X", "v", "<", ">"]


def _distinct_colors_for_values(values: List[str], cmap_name: str = "tab20") -> Dict[str, object]:
    if not values:
        return {}
    cmap = plt.get_cmap(cmap_name)
    return {v: cmap(i % cmap.N) for i, v in enumerate(values)}

def plot_recall_vs_memory(records: List[Dict], out_path: str, title: str) -> None:
    if not records:
        return
    out = _ensure_parent(out_path)
    df = pd.DataFrame.from_records(records)
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, sub in df.groupby("slicing_method"):
        ax.scatter(sub["memory_bits_per_vec"], sub["recall"], s=20, alpha=0.75, label=method)
    ax.set_xlabel("Memory bits per vector")
    ax.set_ylabel("Recall@k")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _dodge_map(hue_order: List[str], x_span: float) -> Dict[str, float]:
    n = max(len(hue_order), 1)
    unit = 0.012 * x_span if x_span > 0 else 1.0
    return {h: (i - (n - 1) / 2.0) * unit for i, h in enumerate(hue_order)}


def _retention_size_points(
    r: "pd.Series",
    s_min: float = 22.0,
    s_max: float = 90.0,
) -> "pd.Series":
    s = pd.to_numeric(r, errors="coerce")
    lo, hi = float(s.min()), float(s.max())
    if not (hi > lo) or s.isna().all():
        return pd.Series([44.0] * len(s), index=s.index, dtype=float)
    t = (s - lo) / (hi - lo)
    return s_min + t * (s_max - s_min)


def _plot_tradeoff_single_axis(
    ax: plt.Axes,
    main_df: pd.DataFrame,
    base_df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    yerr_col: str | None,
    xerr_col: str | None,
    hue_col: str,
    style_col: str | None,
    facet_subtitle: str | None,
    dodge_by_hue: bool,
    size_col: str | None,
    hue_offset_map: Dict[str, float],
    color_map: Dict[str, object],
) -> None:
    """Draw tradeoff on one axes (baseline stars have no label; legend is built separately)."""
    markers = _marker_cycle()
    style_values = [None]
    if style_col and style_col in main_df.columns:
        style_values = sorted(main_df[style_col].dropna().astype(str).unique().tolist()) or [None]

    hue_values = (
        sorted(main_df[hue_col].dropna().astype(str).unique().tolist()) if hue_col in main_df.columns else ["all"]
    )
    if not main_df.empty and (x_col in main_df.columns):
        sub_x = pd.to_numeric(main_df[x_col], errors="coerce")
        x_lo, x_hi = float(sub_x.min()), float(sub_x.max())
        x_span = max(x_hi - x_lo, 1.0)
        dodge: Dict[str, float] = hue_offset_map
        if dodge_by_hue and hue_col in main_df.columns and not main_df.empty:
            dodge = _dodge_map(sorted(main_df[hue_col].dropna().astype(str).unique().tolist()), x_span)
        has_sizes = size_col and size_col in main_df.columns
        legended: Set[Tuple[str, str]] = set()
        for _hi, hue in enumerate(hue_values):
            sub_h = main_df[main_df[hue_col].astype(str) == hue] if hue_col in main_df.columns else main_df
            for si, style in enumerate(style_values):
                if style is None:
                    sub = sub_h
                    label = hue
                else:
                    sub = sub_h[sub_h[style_col].astype(str) == style]
                    label = f"{hue} | {style}"
                if sub.empty:
                    continue
                sk = (str(hue), str(style) if style is not None else "")
                marker = markers[si % len(markers)]
                color = color_map.get(str(hue), None)
                x_raw = sub[x_col].to_numpy(dtype=float)
                dh = float(dodge.get(str(hue), 0.0)) if dodge_by_hue else 0.0
                x_pl = x_raw + dh
                y_pl = sub[y_col].to_numpy(dtype=float)
                yerr = sub[yerr_col].to_numpy() if yerr_col and yerr_col in sub.columns else None
                xerr = sub[xerr_col].to_numpy() if xerr_col and xerr_col in sub.columns else None
                if has_sizes:
                    s_pts = _retention_size_points(sub[size_col]).to_numpy()
                    for j in range(len(x_pl)):
                        do_label: str | None
                        if sk not in legended:
                            do_label = label
                            legended.add(sk)
                        else:
                            do_label = None
                        y_e = yerr[j] if yerr is not None and len(yerr) > j else None
                        x_e = xerr[j] if xerr is not None and len(xerr) > j else None
                        # Marker size in points; scale down large values for errorbar
                        msize = min(10.0, max(2.5, s_pts[j] * 0.12))
                        ax.errorbar(
                            [x_pl[j]],
                            [y_pl[j]],
                            yerr=y_e,
                            xerr=x_e,
                            fmt=marker,
                            ms=msize,
                            capsize=2.0,
                            alpha=0.88,
                            linestyle="none",
                            label=do_label,
                            color=color,
                            mfc=color,
                            ecolor="0.35" if color is None else color,
                            mec="0.25" if color is None else color,
                        )
                else:
                    do_label: str | None
                    if sk not in legended:
                        do_label = label
                        legended.add(sk)
                    else:
                        do_label = None
                    ax.errorbar(
                        x_pl,
                        y_pl,
                        yerr=yerr,
                        xerr=xerr,
                        fmt=marker,
                        ms=5,
                        capsize=2.5,
                        alpha=0.85,
                        linestyle="none",
                        label=do_label,
                        color=color,
                        mfc=color,
                        ecolor="0.35" if color is None else color,
                        mec="0.25" if color is None else color,
                    )
    if facet_subtitle:
        ax.set_title(facet_subtitle, fontsize=10)

    if not base_df.empty and x_col in base_df.columns:
        yerr_b = base_df[yerr_col].to_numpy() if yerr_col and yerr_col in base_df.columns else None
        xerr_b = base_df[xerr_col].to_numpy() if xerr_col and xerr_col in base_df.columns else None
        ax.errorbar(
            base_df[x_col].to_numpy(),
            base_df[y_col].to_numpy(),
            yerr=yerr_b,
            xerr=xerr_b,
            fmt="*",
            color="0.1",
            ecolor="0.35",
            mfc="black",
            mec="0.1",
            ms=10,
            capsize=2.5,
            zorder=10,
            alpha=0.95,
            linestyle="none",
            label=None,
        )


def _add_tradeoff_legends(
    _fig: plt.Figure,
    ax: plt.Axes,
    main_df: pd.DataFrame,
    color_map: Dict[str, object],
    hue_col: str,
    size_col: Optional[str],
    size_legend_ticks: Optional[Sequence[float]],
    baseline_label: str,
    show_baseline: bool,
) -> None:
    """Replace auto legend with method colors, optional retention size scale, and baseline star."""
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    handles: List[Line2D] = []
    labels: List[str] = []
    for h in sorted(color_map.keys()):
        c = color_map[h]
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color=c,
                linestyle="None",
                markerfacecolor=c,
                markeredgecolor="0.25",
                markersize=6,
            )
        )
        labels.append(h)
    if size_col and size_col in main_df.columns and not main_df.empty:
        r_data = pd.to_numeric(main_df[size_col], errors="coerce").dropna()
        if not r_data.empty:
            lo, hi = float(r_data.min()), float(r_data.max())
            ticks = list(size_legend_ticks) if size_legend_ticks is not None else [50.0, 75.0, 100.0]
            for t in ticks:
                te = min(max(float(t), lo), hi) if hi > lo else lo
                srs = pd.Series([te] * 2)
                full = pd.concat([r_data, srs], ignore_index=True)
                ms_pt = float(_retention_size_points(full).iloc[-1]) * 0.12
                ms_pt = min(10.0, max(2.5, ms_pt))
                handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="0.45",
                        linestyle="None",
                        markerfacecolor="0.75",
                        markeredgecolor="0.35",
                        markersize=ms_pt,
                    )
                )
                rlab = f"{int(round(te))}%" if abs(te - round(te)) < 0.25 else f"{te:.1f}%"
                labels.append(f"retention {rlab}")
    if show_baseline:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="*",
                color="0.1",
                linestyle="None",
                markerfacecolor="black",
                markeredgecolor="0.1",
                markersize=11,
            )
        )
        labels.append(baseline_label)
    if handles:
        ax.legend(handles, labels, fontsize=8, ncols=2, loc="best", framealpha=0.95)


def plot_tradeoff_errorbar(
    records_or_df,
    out_path: str,
    title: str,
    x_col: str,
    y_col: str,
    yerr_col: str | None = None,
    xerr_col: str | None = None,
    hue_col: str = "slicing_method",
    style_col: str | None = "dataset",
    y_label: str | None = None,
    x_label: str | None = None,
    baseline_hue: str | None = "none",
    baseline_hue_label: str = "Full dimensions (none)",
    facet_col: str | None = None,
    dodge_by_hue: bool = False,
    size_col: str | None = None,
    size_legend_ticks: Optional[Sequence[float]] = None,
) -> None:
    df = _coerce_df(records_or_df)
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return
    out = _ensure_parent(out_path)

    if (
        baseline_hue is not None
        and hue_col in df.columns
        and (df[hue_col].astype(str) == str(baseline_hue)).any()
    ):
        is_b = df[hue_col].astype(str) == str(baseline_hue)
        main_df, base_df = df.loc[~is_b].copy(), df.loc[is_b].copy()
        plot_baseline_star = not base_df.empty and not main_df.empty
    else:
        main_df, base_df = df, pd.DataFrame()
        plot_baseline_star = False
    if main_df.empty and not base_df.empty:
        main_df = base_df
        base_df, plot_baseline_star = pd.DataFrame(), False

    all_hue_labels = sorted(
        set(
            main_df[hue_col].dropna().astype(str).unique().tolist()
            if (hue_col in main_df.columns and not main_df.empty)
            else []
        )
    )
    color_map = _distinct_colors_for_values(all_hue_labels, cmap_name="tab10")

    if facet_col and facet_col in df.columns and not df[facet_col].isna().all():
        fvals: List[object] = []
        s_main = main_df[facet_col].dropna() if not main_df.empty else pd.Series([], dtype=object)
        s_base = base_df[facet_col].dropna() if not base_df.empty else pd.Series([], dtype=object)
        for v in list(s_main.unique()) + list(s_base.unique()):
            if v is not None and v not in fvals and not (isinstance(v, float) and pd.isna(v)):
                fvals.append(v)
        fvals = sorted(fvals, key=lambda x: (str(type(x)), x))
        n = len(fvals)
        if n == 0:
            facet_col = None
        else:
            ncols = 2
            nrows = (n + ncols - 1) // ncols
            fig, axes = plt.subplots(nrows, ncols, figsize=(10.5, 2.6 + 2.2 * nrows), sharey=True)
            ax_flat: List[plt.Axes] = [axes] if nrows * ncols == 1 else np.ravel(axes).tolist()
            for fi, fv in enumerate(fvals):
                ax = ax_flat[fi]
                m_part = main_df[main_df[facet_col] == fv] if not main_df.empty else pd.DataFrame()
                b_part = base_df[base_df[facet_col] == fv] if not base_df.empty else pd.DataFrame()
                subt = f"{facet_col.replace('_', ' ')} = {fv}"
                _plot_tradeoff_single_axis(
                    ax,
                    m_part,
                    b_part,
                    x_col=x_col,
                    y_col=y_col,
                    yerr_col=yerr_col,
                    xerr_col=xerr_col,
                    hue_col=hue_col,
                    style_col=style_col,
                    facet_subtitle=subt,
                    dodge_by_hue=dodge_by_hue,
                    size_col=size_col,
                    hue_offset_map={},
                    color_map=color_map,
                )
                ax.grid(alpha=0.25)
            for j in range(n, len(ax_flat)):
                ax_flat[j].set_visible(False)
            first_ax = ax_flat[0]
            yfull = f"{y_label or y_col.replace('_', ' ').title()}"
            first_ax.set_ylabel(yfull)
            for r in range(nrows):
                for c in range(ncols):
                    idx = r * ncols + c
                    if idx < n and n > 0:
                        ax_flat[idx].set_xlabel(x_label or x_col.replace("_", " ").title())
            fig.suptitle(title, fontsize=11, y=1.02)
            _add_tradeoff_legends(
                fig,
                first_ax,
                main_df,
                color_map,
                hue_col,
                size_col,
                size_legend_ticks,
                baseline_hue_label,
                bool(plot_baseline_star) and not base_df.empty,
            )
            fig.tight_layout()
            fig.savefig(out, dpi=180, bbox_inches="tight")
            plt.close(fig)
            return

    # Single panel (no facet or empty facet)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    if not main_df.empty or not base_df.empty:
        _plot_tradeoff_single_axis(
            ax,
            main_df,
            base_df,
            x_col=x_col,
            y_col=y_col,
            yerr_col=yerr_col,
            xerr_col=xerr_col,
            hue_col=hue_col,
            style_col=style_col,
            facet_subtitle=None,
            dodge_by_hue=dodge_by_hue,
            size_col=size_col,
            hue_offset_map={},
            color_map=color_map,
        )
    ax.set_xlabel(x_label or x_col.replace("_", " ").title())
    ax.set_ylabel(y_label or y_col.replace("_", " ").title())
    ax.set_title(title)
    ax.grid(alpha=0.25)
    _add_tradeoff_legends(
        fig,
        ax,
        main_df,
        color_map,
        hue_col,
        size_col,
        size_legend_ticks,
        baseline_hue_label,
        plot_baseline_star and not base_df.empty,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_all_configs_recall_vs_memory(
    records_or_df,
    out_path: str,
    title: str,
    *,
    x_col: str = "memory_bits_per_vec",
    y_col: str = "recall_mean",
    yerr_col: str | None = "recall_std",
    y_label: str | None = None,
    method_col: str = "slicing_method",
    retention_col: str = "retention_pct",
    qb_col: str = "quantization_bits",
    baseline_method: str = "none",
    baseline_label: str = "Full dimensions (none)",
) -> None:
    """Single-panel recall vs memory: dominated points faded; Pareto frontier line + emphasis.

    Pareto rule: minimize memory (x), maximize recall (y). Same memory → keep highest recall.
    """
    df = _coerce_df(records_or_df)
    need = {x_col, y_col, method_col}
    if df.empty or not need.issubset(set(df.columns)):
        return
    out = _ensure_parent(out_path)

    df = df.copy()
    df["_is_pareto"] = pareto_frontier_mask(df, x_col, y_col, maximize_y=True)

    if baseline_method is not None and method_col in df.columns:
        is_base = df[method_col].astype(str) == str(baseline_method)
        main_df = df.loc[~is_base].copy()
        base_df = df.loc[is_base].copy()
    else:
        main_df = df.copy()
        base_df = pd.DataFrame()

    fig, ax = plt.subplots(figsize=(9.2, 6.0))

    # Upper envelope in (memory, recall): connect Pareto-optimal points by increasing memory.
    frontier_df = df.loc[df["_is_pareto"]].copy()
    if not frontier_df.empty:
        fx = frontier_df[x_col].to_numpy(dtype=float)
        fy = frontier_df[y_col].to_numpy(dtype=float)
        o = np.argsort(fx)
        ax.plot(
            fx[o],
            fy[o],
            color="0.2",
            lw=1.5,
            alpha=0.65,
            zorder=1,
            label="Pareto frontier (connect)",
        )
    method_values = sorted(main_df[method_col].dropna().astype(str).unique().tolist()) if not main_df.empty else []
    colors = _distinct_colors_for_values(method_values, cmap_name="tab10")

    qb_values: List[int] = []
    if qb_col in main_df.columns:
        qb_values = sorted(main_df[qb_col].dropna().astype(int).unique().tolist())
    qb_markers = {1: "o", 2: "s", 4: "^", 8: "D"}
    default_markers = _marker_cycle()
    for i, qb in enumerate(qb_values):
        qb_markers.setdefault(int(qb), default_markers[i % len(default_markers)])

    # Small deterministic horizontal dodge by method to avoid vertical piling at same memory.
    x_span = 1.0
    if not main_df.empty:
        x_num = pd.to_numeric(main_df[x_col], errors="coerce").dropna()
        if not x_num.empty:
            x_span = max(float(x_num.max() - x_num.min()), 1.0)
    dodge = _dodge_map(method_values, x_span) if method_values else {}

    has_retention = retention_col in main_df.columns
    for method in method_values:
        sub_m = main_df[main_df[method_col].astype(str) == method]
        color = colors.get(method)
        if qb_col in sub_m.columns:
            qb_iter = sorted(sub_m[qb_col].dropna().astype(int).unique().tolist())
        else:
            qb_iter = [-1]
        for qb in qb_iter:
            sub = sub_m[sub_m[qb_col].astype(int) == int(qb)] if qb_col in sub_m.columns else sub_m
            if sub.empty:
                continue
            marker = qb_markers.get(int(qb), "o") if qb_col in sub.columns else "o"
            x_vals = sub[x_col].to_numpy(dtype=float) + float(dodge.get(method, 0.0))
            y_vals = sub[y_col].to_numpy(dtype=float)
            yerr = sub[yerr_col].to_numpy() if yerr_col and yerr_col in sub.columns else None
            if has_retention:
                sz = _retention_size_points(sub[retention_col]).to_numpy()
                ms_vals = np.clip(sz * 0.11, 2.5, 10.0)
            else:
                ms_vals = np.array([5.0] * len(sub), dtype=float)
            for i in range(len(sub)):
                on = bool(sub["_is_pareto"].iloc[i])
                alpha = 0.9 if on else 0.22
                zdraw = 7 if on else 2
                mline = 1.0 if on else 0.6
                ax.errorbar(
                    [x_vals[i]],
                    [y_vals[i]],
                    yerr=(yerr[i] if yerr is not None and len(yerr) > i else None),
                    fmt=marker,
                    ms=float(ms_vals[i]) * (1.1 if on else 0.85),
                    capsize=2.0,
                    alpha=alpha,
                    linestyle="none",
                    color=color,
                    mfc=color,
                    ecolor=color,
                    mec="0.15" if on else "0.35",
                    markeredgewidth=mline,
                    zorder=zdraw,
                )

    if not base_df.empty:
        yerr_b = base_df[yerr_col].to_numpy() if yerr_col and yerr_col in base_df.columns else None
        bx = base_df[x_col].to_numpy(dtype=float)
        by = base_df[y_col].to_numpy(dtype=float)
        for i in range(len(base_df)):
            on = bool(base_df["_is_pareto"].iloc[i])
            ax.errorbar(
                [bx[i]],
                [by[i]],
                yerr=(yerr_b[i] if yerr_b is not None and len(yerr_b) > i else None),
                fmt="*",
                color="0.1",
                ecolor="0.35",
                mfc="black",
                mec="0.1" if on else "0.4",
                ms=12 if on else 8,
                capsize=2.5,
                zorder=9 if on else 3,
                alpha=0.95 if on else 0.25,
                linestyle="none",
            )

    ax.set_xlabel("Memory (bits per vector)")
    ax.set_ylabel(y_label or "Recall")
    ax.set_title(title)
    ax.grid(alpha=0.25)

    # Method colors + baseline star; first entry = Pareto polyline
    method_handles = [
        Line2D(
            [0],
            [0],
            color="0.2",
            linewidth=1.5,
            linestyle="-",
            alpha=0.75,
            label="Pareto frontier (min mem, max recall)",
        ),
    ] + [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            color=colors[m],
            markerfacecolor=colors[m],
            markeredgecolor="0.25",
            markersize=6,
            label=m,
        )
        for m in method_values
    ]
    if not base_df.empty:
        method_handles.append(
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="None",
                color="0.1",
                markerfacecolor="black",
                markeredgecolor="0.1",
                markersize=10,
                label=baseline_label,
            )
        )
    if method_handles:
        leg_methods = ax.legend(
            handles=method_handles,
            title="Method & frontier",
            fontsize=8,
            title_fontsize=9,
            loc="lower right",
            bbox_to_anchor=(1.0, 0.02),
            framealpha=0.95,
        )
        ax.add_artist(leg_methods)

    if qb_values:
        qb_handles = [
            Line2D(
                [0],
                [0],
                marker=qb_markers[int(qb)],
                linestyle="None",
                color="0.35",
                markerfacecolor="0.75",
                markeredgecolor="0.35",
                markersize=6,
                label=f"qb={int(qb)}",
            )
            for qb in qb_values
        ]
        leg_qb = ax.legend(
            handles=qb_handles,
            title="Quantization bits",
            fontsize=8,
            title_fontsize=9,
            loc="lower right",
            bbox_to_anchor=(1.0, 0.42),
            framealpha=0.95,
        )
        ax.add_artist(leg_qb)

    if has_retention:
        r_data = pd.to_numeric(main_df[retention_col], errors="coerce").dropna()
        if not r_data.empty:
            rmin, rmax = float(r_data.min()), float(r_data.max())
            ticks = [50.0, 75.0, 100.0]
            r_handles: List[Line2D] = []
            for t in ticks:
                te = min(max(float(t), rmin), rmax) if rmax > rmin else rmin
                full = pd.concat([r_data, pd.Series([te])], ignore_index=True)
                ms = float(np.clip(_retention_size_points(full).iloc[-1] * 0.11, 2.5, 10.0))
                r_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        linestyle="None",
                        color="0.45",
                        markerfacecolor="0.8",
                        markeredgecolor="0.35",
                        markersize=ms,
                        label=f"{int(round(te))}%",
                    )
                )
            leg_ret = ax.legend(
                handles=r_handles,
                title="Retention",
                fontsize=8,
                title_fontsize=9,
                loc="lower right",
                bbox_to_anchor=(1.0, 0.62),
                framealpha=0.95,
            )
            ax.add_artist(leg_ret)

    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_retention_sweep(
    records_or_df,
    out_path: str,
    title: str,
    y_col: str = "recall_mean",
    yerr_col: str = "recall_std",
    hue_col: str = "slicing_method",
    y_label: str = "Recall",
    baseline_y: float | None = None,
    baseline_yerr: float | None = None,
    baseline_label: str = "Full dimensions (none)",
) -> None:
    df = _coerce_df(records_or_df)
    if df.empty or "retention_pct" not in df.columns or y_col not in df.columns or hue_col not in df.columns:
        return
    out = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    method_order = sorted(df[hue_col].dropna().astype(str).unique().tolist())
    color_map = _distinct_colors_for_values(method_order, cmap_name="tab20")
    for method, sub in df.groupby(hue_col):
        sub = sub.sort_values("retention_pct")
        yerr = sub[yerr_col].to_numpy() if yerr_col in sub.columns else None
        color = color_map.get(str(method))
        ax.errorbar(
            sub["retention_pct"].to_numpy(),
            sub[y_col].to_numpy(),
            yerr=yerr,
            marker="o",
            capsize=2.5,
            linewidth=1.5,
            markersize=4,
            label=str(method),
            color=color,
        )
    if baseline_y is not None:
        ax.axhline(baseline_y, color="0.1", linestyle="--", linewidth=1.3, zorder=2, label=baseline_label, alpha=0.95)
        if baseline_yerr is not None and baseline_yerr > 0:
            xlo, xhi = ax.get_xlim()
            ax.fill_between(
                [xlo, xhi],
                baseline_y - baseline_yerr,
                baseline_y + baseline_yerr,
                color="0.7",
                alpha=0.25,
                zorder=1,
            )
    ax.set_xlabel("Retention percentage")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncols=2)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_recall_vs_retention_sweep(
    records_or_df,
    out_path: str,
    title: str,
    hue_col: str = "slicing_method",
) -> None:
    """Line + errorbar: mean recall@k (y) vs retention % (x), one color per `hue_col` (e.g. slicing method)."""
    plot_recall_mean_vs_retention(
        records_or_df=records_or_df,
        out_path=out_path,
        title=title,
        hue_col=hue_col,
    )


def plot_recall_mean_vs_retention(
    records_or_df,
    out_path: str,
    title: str,
    hue_col: str = "slicing_method",
    baseline_y: float | None = None,
    baseline_yerr: float | None = None,
    baseline_label: str = "Full dimensions (none)",
) -> None:
    """Same as the Phase 2A recall-vs-retention figure: `recall_mean` ± `recall_std` vs `retention_pct`."""
    plot_retention_sweep(
        records_or_df=records_or_df,
        out_path=out_path,
        title=title,
        y_col="recall_mean",
        yerr_col="recall_std",
        hue_col=hue_col,
        y_label="Mean recall@k (± run std)",
        baseline_y=baseline_y,
        baseline_yerr=baseline_yerr,
        baseline_label=baseline_label,
    )


def plot_metric_retention(
    records_or_df,
    out_path: str,
    title: str,
    y_col: str,
    yerr_col: str | None = None,
    y_label: str | None = None,
    hue_col: str = "slicing_method",
    method_colors: Dict[str, object] | None = None,
    baseline_y: float | None = None,
    baseline_yerr: float | None = None,
    baseline_label: str = "Full dimensions (none, corpus ref.)",
) -> None:
    df = _coerce_df(records_or_df)
    if df.empty or "retention_pct" not in df.columns or y_col not in df.columns:
        return
    if hue_col not in df.columns:
        return
    out = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    if method_colors is None and hue_col in df.columns:
        order = sorted(df[hue_col].dropna().astype(str).unique().tolist())
        method_colors = _distinct_colors_for_values(order, cmap_name="tab20")
    for method, sub in df.groupby(hue_col):
        sub = sub.sort_values("retention_pct")
        yerr = sub[yerr_col].to_numpy() if yerr_col and yerr_col in sub.columns else None
        c = (method_colors or {}).get(str(method)) if method_colors else None
        ax.errorbar(
            sub["retention_pct"].to_numpy(),
            sub[y_col].to_numpy(),
            yerr=yerr,
            marker="o",
            capsize=2.5,
            linewidth=1.5,
            markersize=4,
            label=str(method),
            color=c,
        )
    if baseline_y is not None:
        ax.axhline(baseline_y, color="0.1", linestyle="--", linewidth=1.3, zorder=2, label=baseline_label, alpha=0.95)
        if baseline_yerr is not None and float(baseline_yerr) > 0:
            xlo, xhi = ax.get_xlim()
            ax.fill_between(
                [xlo, xhi],
                float(baseline_y) - float(baseline_yerr),
                float(baseline_y) + float(baseline_yerr),
                color="0.7",
                alpha=0.25,
                zorder=1,
            )
    ax.set_xlabel("Retention percentage")
    ax.set_ylabel(y_label or y_col.replace("_", " ").title())
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncols=2)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_isotropy_retention(
    records_or_df,
    out_path: str,
    title: str,
    hue_col: str = "slicing_method",
    baseline_y: float | None = None,
    baseline_yerr: float | None = None,
    baseline_label: str = "Full dimensions (none, corpus ref.)",
) -> None:
    plot_metric_retention(
        records_or_df=records_or_df,
        out_path=out_path,
        title=title,
        y_col="isotropy_index_mean",
        yerr_col="isotropy_index_std",
        y_label="Isotropy index",
        hue_col=hue_col,
        baseline_y=baseline_y,
        baseline_yerr=baseline_yerr,
        baseline_label=baseline_label,
    )


def plot_iso_recall_curves(
    curves: Dict[str, List[Dict]],
    out_path: str,
    title: str = "Phase 2C Iso-Recall Equivalence Curves",
    retention_baseline_vline: float = 100.0,
) -> None:
    if not curves:
        return
    out = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    drawn = 0
    for recall_target, pts in sorted(curves.items(), key=lambda t: float(t[0])):
        if not pts:
            continue
        df = pd.DataFrame.from_records(pts)
        required = {"retention_pct", "quantization_bits"}
        if not required.issubset(set(df.columns.tolist())):
            continue
        df = df.sort_values("retention_pct")
        ax.plot(
            df["retention_pct"].to_numpy(),
            df["quantization_bits"].to_numpy(),
            linewidth=1.8,
            marker="o",
            markersize=3,
            label=f"Recall >= {recall_target}",
        )
        drawn += 1
    if drawn == 0:
        plt.close(fig)
        return
    if retention_baseline_vline is not None:
        ax.axvline(
            retention_baseline_vline,
            color="0.2",
            linestyle="--",
            linewidth=1.2,
            label="100% retention (all dims, slice-free)",
            zorder=0,
        )
    ax.set_xlabel("Retention percentage")
    ax.set_ylabel("Quantization bits")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_variance_profile(
    variance: List[float], out_path: str, title: str, y_label: str = "Variance (full-dim, no slice)"
) -> None:
    if not variance:
        return
    out = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(variance, linewidth=1.0, color="0.15", label="Per-dim variance (full dimensions)")
    ax.set_xlabel("Dimension index (full embedding)")
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _format_axis_ticks(values: Sequence[float]) -> List[str]:
    out: List[str] = []
    for v in values:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            out.append(str(v))
            continue
        if abs(fv - round(fv)) < 1e-9:
            out.append(str(int(round(fv))))
        else:
            out.append(f"{fv:g}")
    return out


def plot_recall_surface_heatmap(
    surface_df: pd.DataFrame,
    out_path: str,
    title: str,
    *,
    y_label: str = "Recall",
    annotate: bool = True,
    cmap: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    """Heatmap of recall on a (retention_pct, qb) surface.

    Rows index is ``retention_pct`` (low at the bottom), columns are
    ``quantization_bits``. NaN cells are rendered with a hatch so missing
    configurations are visually distinct from low-recall ones.
    """
    if surface_df is None or surface_df.empty:
        return
    out = _ensure_parent(out_path)
    s = surface_df.astype(float)
    # Plot with retention low at the bottom.
    s = s.sort_index(ascending=True).sort_index(axis=1, ascending=True)
    data = s.to_numpy(dtype=float)
    nrows, ncols = data.shape

    fig, ax = plt.subplots(figsize=(max(5.0, 0.9 * ncols + 3.0), max(3.5, 0.55 * nrows + 2.0)))
    masked = np.ma.masked_invalid(data)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="0.92")
    im = ax.imshow(
        masked,
        origin="lower",
        aspect="auto",
        cmap=cmap_obj,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    # Hatch missing cells so they're distinct from valid low-recall cells.
    if np.any(np.isnan(data)):
        for r in range(nrows):
            for c in range(ncols):
                if not np.isfinite(data[r, c]):
                    ax.add_patch(
                        plt.Rectangle(
                            (c - 0.5, r - 0.5),
                            1,
                            1,
                            fill=False,
                            hatch="///",
                            edgecolor="0.55",
                            linewidth=0.0,
                        )
                    )

    ax.set_xticks(np.arange(ncols))
    ax.set_yticks(np.arange(nrows))
    ax.set_xticklabels(_format_axis_ticks(list(s.columns)))
    ax.set_yticklabels(_format_axis_ticks(list(s.index)))
    ax.set_xlabel("Quantization bits (qb)")
    ax.set_ylabel("Retention percentage")
    ax.set_title(title)

    if annotate and data.size <= 64:
        finite = data[np.isfinite(data)]
        if finite.size > 0:
            lo = float(np.min(finite))
            hi = float(np.max(finite))
            mid = 0.5 * (lo + hi)
        else:
            mid = 0.0
        for r in range(nrows):
            for c in range(ncols):
                v = data[r, c]
                if not np.isfinite(v):
                    continue
                color = "white" if v < mid else "black"
                ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=8, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(y_label)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _infer_dims_from_records(df: pd.DataFrame) -> Optional[float]:
    """Recover full embedding dim from ``memory_bits_per_vec = retained_dims * qb``.

    Picks the row with the largest qb and 100% retention when available, otherwise
    falls back to any row with positive memory. Returns ``None`` when impossible.
    """
    if df is None or df.empty:
        return None
    needed = {"memory_bits_per_vec", "quantization_bits", "retention_pct"}
    if not needed.issubset(df.columns):
        return None
    sub = df[list(needed)].dropna()
    if sub.empty:
        return None
    sub = sub.copy()
    sub["memory_bits_per_vec"] = pd.to_numeric(sub["memory_bits_per_vec"], errors="coerce")
    sub["quantization_bits"] = pd.to_numeric(sub["quantization_bits"], errors="coerce")
    sub["retention_pct"] = pd.to_numeric(sub["retention_pct"], errors="coerce")
    sub = sub.dropna()
    sub = sub[(sub["quantization_bits"] > 0) & (sub["retention_pct"] > 0)]
    if sub.empty:
        return None
    sub["dims_est"] = sub["memory_bits_per_vec"] / (sub["quantization_bits"] * sub["retention_pct"] / 100.0)
    median = float(np.nanmedian(sub["dims_est"].to_numpy()))
    return median if np.isfinite(median) and median > 0 else None


def plot_recall_surface_contour(
    surface_df: pd.DataFrame,
    out_path: str,
    title: str,
    *,
    dims: Optional[float] = None,
    y_label: str = "Recall",
    levels: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
    iso_memory: bool = True,
    iso_memory_count: int = 5,
    cmap: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    """Filled contour of recall over ``(qb, retention_pct)`` with iso-recall lines.

    When ``iso_memory`` is True and ``dims`` is provided, draws dashed iso-memory
    overlays at evenly spaced memory budgets across the panel. Iso-memory uses
    the relation ``memory = dims * qb * retention_pct / 100``; on a (qb,
    retention_pct) panel an iso-memory curve is therefore ``retention_pct =
    100 * memory_bits / (dims * qb)``.
    """
    if surface_df is None or surface_df.empty:
        return
    s = surface_df.astype(float).sort_index(ascending=True).sort_index(axis=1, ascending=True)
    if s.shape[0] < 2 or s.shape[1] < 2:
        # Contour requires a 2D grid with at least 2 samples per axis; fall back to heatmap.
        plot_recall_surface_heatmap(surface_df, out_path, title, y_label=y_label, cmap=cmap, vmin=vmin, vmax=vmax)
        return
    out = _ensure_parent(out_path)
    qb_vals = np.array([float(c) for c in s.columns])
    p_vals = np.array([float(r) for r in s.index])
    Z = s.to_numpy(dtype=float)
    # ``contourf`` cannot deal with NaNs robustly; replace with an out-of-range
    # sentinel that will not show up between visible levels and mask separately.
    finite_mask = np.isfinite(Z)
    if not finite_mask.any():
        return
    z_lo = float(np.nanmin(Z))
    z_hi = float(np.nanmax(Z))
    Z_filled = np.where(finite_mask, Z, z_lo - 1.0)

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    fill_levels = np.linspace(
        vmin if vmin is not None else z_lo,
        vmax if vmax is not None else z_hi,
        20,
    )
    if not np.any(np.diff(fill_levels) > 0):
        fill_levels = None  # type: ignore[assignment]
    cf = ax.contourf(qb_vals, p_vals, Z_filled, levels=fill_levels, cmap=cmap, vmin=vmin, vmax=vmax)
    visible_levels = [lv for lv in levels if (z_lo - 1e-12) <= float(lv) <= (z_hi + 1e-12)]
    if visible_levels:
        cs = ax.contour(
            qb_vals,
            p_vals,
            Z_filled,
            levels=sorted(visible_levels),
            colors="0.15",
            linewidths=1.0,
            linestyles="-",
        )
        ax.clabel(cs, inline=True, fontsize=8, fmt="%.2f")
    if iso_memory and dims is not None and dims > 0:
        # Choose a few iso-memory budgets evenly spaced inside the visible range.
        m_min = float(qb_vals.min()) * float(p_vals.min()) / 100.0 * float(dims)
        m_max = float(qb_vals.max()) * float(p_vals.max()) / 100.0 * float(dims)
        if m_max > m_min and iso_memory_count >= 2:
            budgets = np.linspace(m_min, m_max, iso_memory_count + 2)[1:-1]
            qb_dense = np.linspace(float(qb_vals.min()), float(qb_vals.max()), 100)
            for budget in budgets:
                p_curve = 100.0 * budget / (float(dims) * qb_dense)
                inside = (p_curve >= float(p_vals.min())) & (p_curve <= float(p_vals.max()))
                if inside.any():
                    ax.plot(
                        qb_dense[inside],
                        p_curve[inside],
                        color="0.25",
                        linestyle="--",
                        linewidth=0.9,
                        alpha=0.75,
                    )
            # Add a single legend entry for the iso-memory family.
            ax.plot([], [], color="0.25", linestyle="--", linewidth=0.9, label="iso-memory")
    if not np.isfinite(Z).all():
        # Hatch missing cells.
        for ri, p in enumerate(p_vals):
            for ci, q in enumerate(qb_vals):
                if not np.isfinite(Z[ri, ci]):
                    ax.scatter([q], [p], marker="x", color="0.4", s=20)
    ax.set_xlabel("Quantization bits (qb)")
    ax.set_ylabel("Retention percentage")
    ax.set_title(title)
    ax.set_xticks(qb_vals)
    ax.set_xticklabels(_format_axis_ticks(qb_vals.tolist()))
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=8, loc="lower right", framealpha=0.9)
    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(y_label)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_iso_recall_per_method(
    curves_by_method: Dict[str, Dict[str, List[Dict]]],
    out_path: str,
    title: str = "Phase 2C Iso-Recall Curves per Method",
    *,
    retention_baseline_vline: float = 100.0,
    ncols: int = 3,
) -> None:
    """Small-multiples iso-recall curves, one panel per slicing method.

    ``curves_by_method`` is the output of
    :func:`analysis.equivalence_curves.fit_isorecall_curves_per_method`.
    """
    if not curves_by_method:
        return

    def _has_any_points(curves: Dict[str, List[Dict]]) -> bool:
        return any(bool(pts) for pts in curves.values())

    methods = sorted([m for m, c in curves_by_method.items() if _has_any_points(c)])
    if not methods:
        return
    out = _ensure_parent(out_path)
    n = len(methods)
    nc = max(1, min(ncols, n))
    nr = (n + nc - 1) // nc
    fig, axes = plt.subplots(nr, nc, figsize=(4.0 * nc, 3.2 * nr), sharex=True, sharey=True)
    ax_flat: List[plt.Axes] = (
        [axes] if (nr * nc == 1) else (list(np.ravel(axes)) if hasattr(axes, "shape") else [axes])
    )
    targets_seen: List[str] = []
    handles_for_legend: List[Line2D] = []
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", []) or ["C0", "C1", "C2"]
    for mi, method in enumerate(methods):
        ax = ax_flat[mi]
        curves = curves_by_method.get(method, {})
        drew = False
        for ti, (recall_target, pts) in enumerate(sorted(curves.items(), key=lambda t: float(t[0]))):
            if not pts:
                continue
            df = pd.DataFrame.from_records(pts)
            if not {"retention_pct", "quantization_bits"}.issubset(df.columns):
                continue
            df = df.sort_values("retention_pct")
            color = color_cycle[ti % len(color_cycle)]
            ax.plot(
                df["retention_pct"].to_numpy(),
                df["quantization_bits"].to_numpy(),
                linewidth=1.6,
                marker="o",
                markersize=3,
                color=color,
                label=f">= {recall_target}",
            )
            drew = True
            if recall_target not in targets_seen:
                targets_seen.append(recall_target)
                handles_for_legend.append(
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color=color,
                        linestyle="-",
                        markerfacecolor=color,
                        markeredgecolor=color,
                        markersize=5,
                    )
                )
        if retention_baseline_vline is not None:
            ax.axvline(retention_baseline_vline, color="0.2", linestyle="--", linewidth=1.0, zorder=0)
        ax.set_title(method, fontsize=10)
        ax.grid(alpha=0.25)
        if not drew:
            ax.text(0.5, 0.5, "no eligible points", transform=ax.transAxes, ha="center", va="center", fontsize=9, color="0.5")
    for j in range(n, len(ax_flat)):
        ax_flat[j].set_visible(False)
    for r in range(nr):
        ax_flat[r * nc].set_ylabel("Quantization bits")
    for c in range(nc):
        idx = (nr - 1) * nc + c
        if idx < n:
            ax_flat[idx].set_xlabel("Retention percentage")
    fig.suptitle(title, fontsize=11, y=1.02)
    if handles_for_legend:
        labels = [f"recall >= {t}" for t in sorted(targets_seen, key=float)]
        # Reorder handles to match sorted labels.
        order = sorted(range(len(targets_seen)), key=lambda i: float(targets_seen[i]))
        handles_sorted = [handles_for_legend[i] for i in order]
        fig.legend(handles_sorted, labels, fontsize=8, loc="upper right", ncols=min(3, len(labels)))
    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
