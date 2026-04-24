from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

# Non-interactive backend for CLI/script environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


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
) -> None:
    df = _coerce_df(records_or_df)
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return
    out = _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    markers = _marker_cycle()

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

    style_values = [None]
    if style_col and style_col in main_df.columns:
        style_values = sorted(main_df[style_col].dropna().astype(str).unique().tolist()) or [None]

    hue_values = (
        sorted(main_df[hue_col].dropna().astype(str).unique().tolist()) if hue_col in main_df.columns else ["all"]
    )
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
            marker = markers[si % len(markers)]
            yerr = sub[yerr_col].to_numpy() if yerr_col and yerr_col in sub.columns else None
            xerr = sub[xerr_col].to_numpy() if xerr_col and xerr_col in sub.columns else None
            ax.errorbar(
                sub[x_col].to_numpy(),
                sub[y_col].to_numpy(),
                yerr=yerr,
                xerr=xerr,
                fmt=marker,
                ms=5,
                capsize=2.5,
                alpha=0.85,
                linestyle="none",
                label=label,
            )

    if plot_baseline_star and not base_df.empty:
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
            ms=11,
            capsize=2.5,
            zorder=10,
            alpha=0.95,
            linestyle="none",
            label=baseline_hue_label,
        )

    ax.set_xlabel(x_label or x_col.replace("_", " ").title())
    ax.set_ylabel(y_label or y_col.replace("_", " ").title())
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncols=2)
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
