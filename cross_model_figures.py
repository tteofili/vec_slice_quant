"""
cross_model_figures.py
=======================
Generates publication-quality cross-model comparison figures for all
four embedding models (E5-small-v2, GTE-base-en-v1.5, JinaV3, Nomic-v1.5).

Figures produced:
  1. bits_vs_retention_heatmap.png   — equivalence heatmap side-by-side per model
  2. bits_vs_retention_contour.png   — equivalence iso-recall contours per model
  3. isotropy_comparison.png         — isotropy index: baseline bar + vs-retention lines
  4. qps_vs_memory.png               — QPS vs memory for each model
  5. recall_vs_memory.png            — Recall@10 vs memory for each model
  6. recall_at_key_points.png        — Grouped bar: recall at fixed (bits, retention) combos
  7. quantization_cliff.png          — 4b→2b drop per model (the "quantization cliff")
  8. dim_cost_comparison.png         — Dimension cost at each bit tier per model

Usage:
    python cross_model_figures.py [--out-dir paper/figures/cross-model]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ── Config ──────────────────────────────────────────────────────────────────

MODELS = {
    "intfloat/e5-small-v2":              {"label": "E5-small-v2",    "color": "#e15759", "dims": 384},
    "Alibaba-NLP/gte-base-en-v1.5":      {"label": "GTE-base-en-v1.5","color": "#4e79a7", "dims": 768},
    "jinaai/jina-embeddings-v3":         {"label": "JinaV3",         "color": "#f28e2b", "dims": 1024},
    "nomic-ai/nomic-embed-text-v1.5":    {"label": "Nomic-v1.5",     "color": "#9c755f", "dims": 768},
}

METHOD_ORDER   = ["none", "prefix", "suffix", "random", "variance", "pca", "attribution"]
METHOD_LABELS  = {
    "none":        "Baseline (100%)",
    "prefix":      "Prefix",
    "suffix":      "Suffix",
    "random":      "Random",
    "variance":    "Variance",
    "pca":         "PCA",
    "attribution": "Attribution",
}
METHOD_COLORS  = {
    "none":        "#333333",
    "prefix":      "#4e79a7",
    "suffix":      "#f28e2b",
    "random":      "#59a14f",
    "variance":    "#e15759",
    "pca":         "#b07aa1",
    "attribution": "#76b7b2",
}

BITS_ORDER     = [8, 4, 2, 1]
RETENTION_ORDER= [50, 60, 70, 80, 90, 95, 100]

RESULTS_DIR    = Path("results")

STYLE = {
    "figure.dpi":      150,
    "figure.facecolor":"white",
    "axes.spines.top": False,
    "axes.spines.right":False,
    "axes.grid":       True,
    "grid.alpha":      0.3,
    "font.size":       9,
    "axes.titlesize":  10,
    "axes.labelsize":  9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
}

# ── Helpers ──────────────────────────────────────────────────────────────────

def _slug(model: str) -> str:
    import re
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip()).replace("/", "__")
    return s or "model"


def _load(phase: str, model: str) -> pd.DataFrame:
    slug = _slug(model)
    candidates = [
        RESULTS_DIR / f"{phase}_{slug}.json",
        RESULTS_DIR / f"{phase}.json",
    ]
    for p in candidates:
        if p.exists():
            with open(p) as f:
                raw = json.load(f)
            records = raw if isinstance(raw, list) else raw.get("records", [])
            if records:
                return pd.DataFrame(records)
    return pd.DataFrame()


def _agg(df: pd.DataFrame, group_cols: list, metric_cols: list) -> pd.DataFrame:
    if df.empty:
        return df
    g = [c for c in group_cols if c in df.columns]
    m = [c for c in metric_cols if c in df.columns]
    if not g or not m:
        return pd.DataFrame()
    agg = df.groupby(g, dropna=False)[m].agg(["mean", "std"]).reset_index()
    agg.columns = [
        c if isinstance(c, str) else "_".join(c).strip("_")
        for c in agg.columns
    ]
    return agg


def _mean_across_datasets(df: pd.DataFrame, group_excl_dataset: list, metric: str) -> pd.DataFrame:
    """Average <metric> over all datasets, keeping other group cols."""
    if df.empty or metric not in df.columns:
        return pd.DataFrame()
    g2 = [c for c in group_excl_dataset if c in df.columns]
    return df.groupby(g2, dropna=False)[metric].mean().reset_index()


# ── Figure 1 & 2: Bits vs Retention equivalence surfaces ────────────────────

def _build_surface(df: pd.DataFrame, method: str, k: int = 10, metric: str = "recall_mean") -> pd.DataFrame:
    """Return pivot (bits × retention) of mean recall for a single method."""
    if df.empty:
        return pd.DataFrame()
    m = df.copy()
    if "slicing_method" in m.columns:
        m = m[m["slicing_method"].astype(str) == method]
    if "k" in m.columns:
        m = m[m["k"] == k]
    if m.empty or metric not in m.columns:
        return pd.DataFrame()
    # Mean across datasets
    gb = m.groupby(["quantization_bits", "retention_pct"], dropna=False)[metric].mean().reset_index()
    pivot = gb.pivot(index="quantization_bits", columns="retention_pct", values=metric)
    pivot = pivot.reindex(index=[b for b in BITS_ORDER if b in pivot.index])
    return pivot


def fig_heatmap(out_dir: Path, method: str = "random", k: int = 10):
    n_models = len(MODELS)
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 3.2), constrained_layout=True)
        fig.suptitle(
            f"Recall@{k} equivalence surface — {METHOD_LABELS.get(method, method)} slicing\n"
            f"(mean across 6 BEIR datasets, normalized to full-dim baseline)",
            fontsize=10,
        )
        vmin, vmax = 1.0, 0.0
        surfaces = {}
        for model in MODELS:
            df = _load("phase2c_equivalence", model)
            agg = _agg(df, ["dataset","slicing_method","retention_pct","quantization_bits","k"],
                       ["recall"])
            # Normalize per (dataset, quantization_bits): each cell is divided by the
            # full-dim baseline at the SAME bit width.  This guarantees values ≤ 1.0
            # because the reference point is exactly the same quantizer at 100% retention.
            if not agg.empty and "recall_mean" in agg.columns:
                bl = agg[
                    (agg["slicing_method"].astype(str) == "none") &
                    (agg["retention_pct"] == 100) &
                    (agg["k"] == k)
                ].groupby(["dataset", "quantization_bits"])["recall_mean"].mean()
                def _norm(row):
                    key = (row["dataset"], row["quantization_bits"])
                    ref = bl.get(key, None)
                    if ref is None or ref == 0:
                        return row["recall_mean"]
                    return min(row["recall_mean"] / ref, 1.0)   # clamp: noise can push marginally above 1
                agg["recall_norm"] = agg.apply(_norm, axis=1)
                surf = _build_surface(agg, method=method, k=k, metric="recall_norm")
            else:
                surf = pd.DataFrame()
            surfaces[model] = surf
            if not surf.empty:
                vmin = min(vmin, float(surf.min().min()))
                vmax = max(vmax, float(surf.max().max()))

        for ax, model in zip(axes, MODELS):
            info = MODELS[model]
            surf = surfaces[model]
            if surf.empty:
                ax.set_title(f"{info['label']}\n(no data)")
                continue
            im = ax.imshow(
                surf.values, aspect="auto", cmap="RdYlGn",
                vmin=max(0.4, vmin), vmax=1.0,
                origin="upper",
            )
            ax.set_xticks(range(len(surf.columns)))
            ax.set_xticklabels([f"{int(c)}%" for c in surf.columns], rotation=45, ha="right")
            ax.set_yticks(range(len(surf.index)))
            ax.set_yticklabels([f"{int(b)}b" for b in surf.index])
            ax.set_xlabel("Dimension retention")
            ax.set_ylabel("Quantization bits")
            ax.set_title(info["label"])
            # Annotate cells
            for i, row in enumerate(surf.values):
                for j, val in enumerate(row):
                    if not np.isnan(val):
                        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                                fontsize=6.5, color="black" if 0.45 < val < 0.95 else "white")
            plt.colorbar(im, ax=ax, shrink=0.8, label="Recall (normalized to same-bit full-dim)")

        fig.savefig(out_dir / f"bits_vs_retention_heatmap_{method}_k{k}.png", bbox_inches="tight")
        plt.close(fig)


def fig_contour(out_dir: Path, method: str = "random", k: int = 10):
    n_models = len(MODELS)
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 3.5), constrained_layout=True)
        fig.suptitle(
            f"Iso-recall contours — {METHOD_LABELS.get(method, method)} slicing, k={k}",
            fontsize=10,
        )
        for ax, model in zip(axes, MODELS):
            info = MODELS[model]
            df = _load("phase2c_equivalence", model)
            agg = _agg(df, ["dataset","slicing_method","retention_pct","quantization_bits","k"],
                       ["recall"])
            if agg.empty or "recall_mean" not in agg.columns:
                ax.set_title(f"{info['label']}\n(no data)")
                continue
            # Mean across datasets for this method
            sub = agg[(agg["slicing_method"].astype(str) == method) & (agg["k"] == k)]
            sub2 = sub.groupby(["quantization_bits","retention_pct"])["recall_mean"].mean().reset_index()
            if sub2.empty:
                ax.set_title(f"{info['label']}\n(no data)")
                continue
            pivot = sub2.pivot(index="retention_pct", columns="quantization_bits", values="recall_mean")
            # Grid for contour
            rets = np.array(sorted(pivot.index))
            bits = np.array(sorted(pivot.columns))
            Z = pivot.reindex(sorted(pivot.index)).reindex(sorted(pivot.columns), axis=1).values
            valid = ~np.all(np.isnan(Z), axis=1)
            Z = Z[valid]; rets = rets[valid]
            X, Y = np.meshgrid(bits, rets)
            levels = [0.5, 0.6, 0.7, 0.8, 0.85, 0.90, 0.95]
            cs = ax.contourf(X, Y, Z, levels=np.linspace(max(0, Z[~np.isnan(Z)].min()), 1.0, 20),
                             cmap="RdYlGn", alpha=0.8)
            ct = ax.contour(X, Y, Z, levels=levels, colors="k", linewidths=0.7, alpha=0.6)
            ax.clabel(ct, fmt="%.2f", fontsize=7, inline=True)
            plt.colorbar(cs, ax=ax, shrink=0.8, label="Recall@10")
            ax.set_xlabel("Quantization bits")
            ax.set_ylabel("Dimension retention (%)")
            ax.set_xticks(bits)
            ax.set_xticklabels([f"{int(b)}b" for b in bits])
            ax.axvline(x=4, color="gray", linestyle="--", alpha=0.4, linewidth=0.8)
            ax.set_title(f"{info['label']}")
        fig.savefig(out_dir / f"bits_vs_retention_contour_{method}_k{k}.png", bbox_inches="tight")
        plt.close(fig)


# ── Figure 3: Isotropy comparison ───────────────────────────────────────────

def fig_isotropy(out_dir: Path):
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        fig.suptitle("Embedding Isotropy Across Models", fontsize=11)

        # Left: full-dim isotropy bar per model per dataset
        ax = axes[0]
        all_iso: Dict[str, Dict[str, float]] = {}
        for model in MODELS:
            df = _load("phase2b_isotropy", model)
            if df.empty:
                continue
            bl = df[(df["slicing_method"].astype(str) == "none") & (df["retention_pct"] == 100)]
            if bl.empty:
                bl = df[df["retention_pct"] == 100]
            per_ds = bl.groupby("dataset")["isotropy_index"].mean()
            all_iso[model] = per_ds.to_dict()

        datasets_all = sorted({ds for v in all_iso.values() for ds in v})
        x = np.arange(len(datasets_all))
        width = 0.28
        offsets = np.linspace(-(len(MODELS)-1)*width/2, (len(MODELS)-1)*width/2, len(MODELS))
        for i, (model, info) in enumerate(MODELS.items()):
            vals = [all_iso.get(model, {}).get(ds, np.nan) for ds in datasets_all]
            bars = ax.bar(x + offsets[i], vals, width, label=info["label"],
                          color=info["color"], alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets_all, rotation=30, ha="right")
        ax.set_ylabel("Isotropy index I(X)")
        ax.set_title("Full-dimension isotropy by dataset")
        ax.legend(loc="upper right", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5, label="I=0.5")

        # Right: isotropy vs retention for random slicing (mean across datasets)
        ax = axes[1]
        for model, info in MODELS.items():
            df = _load("phase2b_isotropy", model)
            if df.empty:
                continue
            sub = df[df["slicing_method"].astype(str) == "random"]
            if sub.empty:
                sub = df[df["slicing_method"].astype(str).isin(["none", "random"])]
            gb = sub.groupby("retention_pct")["isotropy_index"].agg(["mean","std"]).reset_index()
            gb = gb.sort_values("retention_pct")
            ax.plot(gb["retention_pct"], gb["mean"], marker="o", markersize=4,
                    color=info["color"], label=info["label"])
            ax.fill_between(gb["retention_pct"],
                            gb["mean"] - gb["std"], gb["mean"] + gb["std"],
                            color=info["color"], alpha=0.12)
        ax.set_xlabel("Dimension retention (%)")
        ax.set_ylabel("Isotropy index I(X)")
        ax.set_title("Isotropy vs retention (random slicing, mean over datasets)")
        ax.legend(loc="lower left", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

        fig.savefig(out_dir / "isotropy_comparison.png", bbox_inches="tight")
        plt.close(fig)


# ── Figure 4: QPS vs memory ──────────────────────────────────────────────────

def fig_qps_vs_memory(out_dir: Path, k: int = 10):
    n_models = len(MODELS)
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, n_models, figsize=(4.3 * n_models, 4), constrained_layout=True)
        fig.suptitle(f"QPS vs Memory (k={k}, mean across 6 BEIR datasets)", fontsize=10)

        for ax, model in zip(axes, MODELS):
            info = MODELS[model]
            df = _load("phase1_replication", model)
            if df.empty:
                df = _load("phase2c_equivalence", model)
            if df.empty:
                ax.set_title(f"{info['label']}\n(no data)")
                continue
            if "k" in df.columns:
                df = df[df["k"] == k]
            agg = _agg(df, ["dataset","slicing_method","retention_pct","quantization_bits"],
                       ["qps","recall"])
            if agg.empty or "qps_mean" not in agg.columns:
                ax.set_title(f"{info['label']}\n(no data)")
                continue
            # Compute memory_bits_per_vec if missing
            if "memory_bits_per_vec" not in agg.columns:
                agg["memory_bits_per_vec"] = agg["quantization_bits"] * agg["retention_pct"] / 100.0 * info["dims"]
            # Mean across datasets per (method, bits, retention)
            gb_cols = ["slicing_method", "quantization_bits", "retention_pct"]
            g = [c for c in gb_cols if c in agg.columns]
            mv = agg.groupby(g + (["memory_bits_per_vec"] if "memory_bits_per_vec" in agg.columns else []))[["qps_mean","recall_mean"]].mean().reset_index()

            plotted_methods = set()
            for method in METHOD_ORDER:
                sub = mv[mv["slicing_method"].astype(str) == method] if "slicing_method" in mv.columns else mv
                if sub.empty:
                    continue
                sub = sub.sort_values("memory_bits_per_vec")
                lbl = METHOD_LABELS.get(method, method) if method not in plotted_methods else "_nolegend_"
                ax.plot(sub["memory_bits_per_vec"], sub["qps_mean"],
                        marker="o", markersize=3.5, linewidth=1.2,
                        color=METHOD_COLORS.get(method, "gray"), label=lbl, alpha=0.85)
                plotted_methods.add(method)

            ax.set_xlabel("Memory (bits/vector)")
            ax.set_ylabel("QPS")
            ax.set_title(info["label"])
            if model == list(MODELS.keys())[0]:
                ax.legend(loc="upper left", fontsize=7, ncol=2)

        fig.savefig(out_dir / f"qps_vs_memory_k{k}.png", bbox_inches="tight")
        plt.close(fig)


# ── Figure 5: Recall vs memory ───────────────────────────────────────────────

def fig_recall_vs_memory(out_dir: Path, k: int = 10):
    n_models = len(MODELS)
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, n_models, figsize=(4.3 * n_models, 4), constrained_layout=True)
        fig.suptitle(f"Recall@{k} vs Memory (mean across 6 BEIR datasets)", fontsize=10)

        for ax, model in zip(axes, MODELS):
            info = MODELS[model]
            df = _load("phase2c_equivalence", model)
            if df.empty:
                ax.set_title(f"{info['label']}\n(no data)")
                continue
            if "k" in df.columns:
                df = df[df["k"] == k]
            agg = _agg(df, ["dataset","slicing_method","retention_pct","quantization_bits","memory_bits_per_vec"],
                       ["recall"])
            if agg.empty or "recall_mean" not in agg.columns:
                ax.set_title(f"{info['label']}\n(no data)")
                continue
            # Mean across datasets
            gb = agg.groupby(["slicing_method","memory_bits_per_vec"])["recall_mean"].agg(["mean","std"]).reset_index()

            for method in METHOD_ORDER:
                sub = gb[gb["slicing_method"].astype(str) == method] if "slicing_method" in gb.columns else gb
                if sub.empty:
                    continue
                sub = sub.sort_values("memory_bits_per_vec")
                lw = 2.0 if method == "none" else 1.2
                ls = "--" if method == "none" else "-"
                ax.plot(sub["memory_bits_per_vec"], sub["mean"],
                        linewidth=lw, linestyle=ls,
                        marker="o", markersize=3 if method != "none" else 5,
                        color=METHOD_COLORS.get(method, "gray"),
                        label=METHOD_LABELS.get(method, method), alpha=0.9)
                if method != "none":
                    ax.fill_between(sub["memory_bits_per_vec"],
                                    sub["mean"] - sub["std"].fillna(0),
                                    sub["mean"] + sub["std"].fillna(0),
                                    color=METHOD_COLORS.get(method, "gray"), alpha=0.08)

            ax.set_xlabel("Memory (bits/vector)")
            ax.set_ylabel(f"Recall@{k}")
            ax.set_title(info["label"])
            ax.set_ylim(0, 1.05)
            if model == list(MODELS.keys())[0]:
                ax.legend(loc="lower right", fontsize=7, ncol=2)

        fig.savefig(out_dir / f"recall_vs_memory_k{k}.png", bbox_inches="tight")
        plt.close(fig)


# ── Figure 6: Recall at key operating points ────────────────────────────────

def fig_recall_at_key_points(out_dir: Path, k: int = 10):
    """Grouped bar chart: recall@k at a set of fixed (bits, retention) combos, per model."""
    key_points = [
        (8, 100, "8b/100%"),
        (8, 50,  "8b/50%"),
        (4, 100, "4b/100%"),
        (4, 50,  "4b/50%"),
        (2, 100, "2b/100%"),
        (2, 50,  "2b/50%"),
        (1, 100, "1b/100%"),
    ]
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
        ax.set_title(f"Recall@{k} at key (bits, retention) operating points\n"
                     f"(random slicing, mean across 6 BEIR datasets)", fontsize=10)

        n_pts = len(key_points)
        n_models = len(MODELS)
        width = 0.22
        offsets = np.linspace(-(n_models-1)*width/2, (n_models-1)*width/2, n_models)
        x = np.arange(n_pts)

        for i, (model, info) in enumerate(MODELS.items()):
            df = _load("phase2c_equivalence", model)
            if df.empty:
                continue
            if "k" in df.columns:
                df = df[df["k"] == k]
            sub = df[df["slicing_method"].astype(str).isin(["none", "random"])]
            agg = sub.groupby(["quantization_bits","retention_pct"])["recall"].mean().reset_index()

            vals = []
            for bits, ret, _ in key_points:
                row = agg[(agg["quantization_bits"] == bits) & (agg["retention_pct"] == ret)]
                vals.append(float(row["recall"].mean()) if not row.empty else np.nan)

            bars = ax.bar(x + offsets[i], vals, width,
                          label=info["label"], color=info["color"], alpha=0.85)
            for bar, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                            f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, _, lbl in key_points])
        ax.set_ylabel(f"Recall@{k}")
        ax.set_ylim(0, 1.12)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.legend(loc="upper right")

        fig.savefig(out_dir / f"recall_at_key_points_k{k}.png", bbox_inches="tight")
        plt.close(fig)


# ── Figure 7: Quantization cliff ─────────────────────────────────────────────

def fig_quantization_cliff(out_dir: Path, k: int = 10):
    """Show recall drop at each bit-tier transition per model (at full retention)."""
    transitions = [(8,4,"8b→4b"), (4,2,"4b→2b"), (2,1,"2b→1b")]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
        fig.suptitle(f"Quantization cost vs Dimension cost comparison (k={k})", fontsize=10)

        # Left: quantization bit-drop cost (full dim, random slicing)
        ax = axes[0]
        ax.set_title("Quantization bit-drop cost\n(recall pp lost, 100% retention)")
        model_list = list(MODELS.items())
        x = np.arange(len(transitions))
        width = 0.25
        offsets = np.linspace(-(len(model_list)-1)*width/2, (len(model_list)-1)*width/2, len(model_list))
        for i, (model, info) in enumerate(model_list):
            df = _load("phase2c_equivalence", model)
            if df.empty:
                continue
            if "k" in df.columns:
                df = df[df["k"] == k]
            sub = df[(df["slicing_method"].astype(str).isin(["none","random"])) &
                     (df["retention_pct"] == 100)]
            gb = sub.groupby("quantization_bits")["recall"].mean()
            drops = []
            for hi, lo, _ in transitions:
                r_hi = gb.get(hi, np.nan)
                r_lo = gb.get(lo, np.nan)
                drops.append((r_hi - r_lo) * 100 if not (np.isnan(r_hi) or np.isnan(r_lo)) else np.nan)
            bars = ax.bar(x + offsets[i], drops, width,
                          label=info["label"], color=info["color"], alpha=0.85)
            for bar, v in zip(bars, drops):
                if not np.isnan(v):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                            f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([t[2] for t in transitions])
        ax.set_ylabel("Recall drop (pp)")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

        # Right: dimension cost at each bit level (100% → 50% retention)
        ax = axes[1]
        ax.set_title("Dimension reduction cost\n(recall pp lost, 100%→50% retention)")
        bit_levels = [8, 4, 2, 1]
        x2 = np.arange(len(bit_levels))
        for i, (model, info) in enumerate(model_list):
            df = _load("phase2c_equivalence", model)
            if df.empty:
                continue
            if "k" in df.columns:
                df = df[df["k"] == k]
            sub = df[df["slicing_method"].astype(str).isin(["none","random"])]
            gb = sub.groupby(["quantization_bits","retention_pct"])["recall"].mean().reset_index()
            drops = []
            for bits in bit_levels:
                r100 = gb[(gb["quantization_bits"]==bits) & (gb["retention_pct"]==100)]["recall"]
                r50  = gb[(gb["quantization_bits"]==bits) & (gb["retention_pct"]==50) ]["recall"]
                if not r100.empty and not r50.empty:
                    drops.append((float(r100.mean()) - float(r50.mean())) * 100)
                else:
                    drops.append(np.nan)
            bars = ax.bar(x2 + offsets[i], drops, width,
                          label=info["label"], color=info["color"], alpha=0.85)
            for bar, v in zip(bars, drops):
                if not np.isnan(v):
                    ax.text(bar.get_x() + bar.get_width()/2, max(0, bar.get_height()) + 0.1,
                            f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x2)
        ax.set_xticklabels([f"{b}-bit" for b in bit_levels])
        ax.set_ylabel("Recall drop (pp)")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

        fig.savefig(out_dir / f"quantization_vs_dim_cost_k{k}.png", bbox_inches="tight")
        plt.close(fig)


# ── Figure 8: Method comparison across models ────────────────────────────────

def fig_method_comparison(out_dir: Path, bits: int = 4, ret: float = 50.0, k: int = 10):
    """Heatmap: rows = methods, cols = models, value = recall@k at (bits, ret%).

    Only methods that have data for ALL models are shown; any method missing in
    one or more models is dropped from the figure.
    """
    candidate_methods = [m for m in METHOD_ORDER if m != "none"]
    model_labels = [MODELS[m]["label"] for m in MODELS]
    n_models = len(MODELS)

    # Collect raw recall values: Z[method_idx][model_idx].
    # Primary source: phase2d_principled.  For any method still missing after
    # that, fall back per-method to phase2c_equivalence (same (bits, ret, k)
    # operating point).  This lets suffix appear even though it was not included
    # in the phase2d sweep.
    Z_full = np.full((len(candidate_methods), n_models), np.nan)
    for j, model in enumerate(MODELS):
        df_p2d = _load("phase2d_principled", model)
        df_p2c = _load("phase2c_equivalence", model)
        for df in (df_p2d, df_p2c):
            if "k" in df.columns:
                df.drop(df.index[df["k"] != k], inplace=True)

        sub_p2d = (df_p2d[(df_p2d["quantization_bits"] == bits) & (df_p2d["retention_pct"] == ret)]
                   if not df_p2d.empty else pd.DataFrame())
        sub_p2c = (df_p2c[(df_p2c["quantization_bits"] == bits) & (df_p2c["retention_pct"] == ret)]
                   if not df_p2c.empty else pd.DataFrame())

        for i, method in enumerate(candidate_methods):
            # Try phase2d first; fall back to phase2c for this method if missing
            for sub, src in [(sub_p2d, "phase2d"), (sub_p2c, "phase2c")]:
                if np.isnan(Z_full[i, j]) and not sub.empty:
                    row = sub[sub["slicing_method"].astype(str) == method]
                    if not row.empty:
                        Z_full[i, j] = row["recall"].mean()
                        if src == "phase2c":
                            print(f"    [method_model_heatmap] {MODELS[model]['label']} / {method}: "
                                  f"using phase2c fallback")

    # Drop any row (method) that still has NaN for at least one model after both sources
    complete_mask = ~np.any(np.isnan(Z_full), axis=1)
    methods = [m for m, ok in zip(candidate_methods, complete_mask) if ok]
    dropped = [m for m, ok in zip(candidate_methods, complete_mask) if not ok]
    Z = Z_full[complete_mask]

    if dropped:
        print(f"    [method_model_heatmap {bits}b/{int(ret)}%] dropped (still missing after fallback): {dropped}")

    if len(methods) == 0 or Z.size == 0:
        print(f"    [method_model_heatmap {bits}b/{int(ret)}%] no complete data, skipping")
        return

    fig_h = max(3.0, 0.6 * len(methods) + 1.5)
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(7, fig_h), constrained_layout=True)
        ax.set_title(
            f"Mean Recall@{k} by method and model\n"
            f"({bits}-bit quantization, {int(ret)}% retention, mean over 6 BEIR datasets)",
            fontsize=10,
        )
        vmin = max(0.4, float(np.nanmin(Z)) - 0.02)
        vmax = min(1.0,  float(np.nanmax(Z)) + 0.01)
        im = ax.imshow(Z, cmap="RdYlGn", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(n_models))
        ax.set_xticklabels(model_labels, rotation=15, ha="right")
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([METHOD_LABELS.get(m, m) for m in methods])
        for i in range(len(methods)):
            for j in range(n_models):
                v = Z[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                            color="black" if vmin + 0.1 < v < vmax - 0.05 else "white")
        plt.colorbar(im, ax=ax, shrink=0.8, label=f"Recall@{k}")

        fig.savefig(out_dir / f"method_model_heatmap_{bits}b_{int(ret)}pct_k{k}.png", bbox_inches="tight")
        plt.close(fig)


# ── Figure 9: Isotropy vs slicing method (per model) ─────────────────────────

def fig_isotropy_by_method(out_dir: Path):
    """For each model, show isotropy index vs retention for all slicing methods."""
    n_models = len(MODELS)
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, n_models, figsize=(4.3 * n_models, 4), constrained_layout=True)
        fig.suptitle("Isotropy index vs dimension retention by model", fontsize=10)

        methods_to_plot = [m for m in METHOD_ORDER if m != "none"]
        for ax, model in zip(axes, MODELS):
            info = MODELS[model]
            df = _load("phase2b_isotropy", model)
            if df.empty:
                ax.set_title(f"{info['label']}\n(no data)")
                continue
            # Baseline (full-dim)
            bl = df[(df["slicing_method"].astype(str) == "none") & (df["retention_pct"] == 100)]
            bl_iso = float(bl["isotropy_index"].mean()) if not bl.empty else None
            if bl_iso is not None:
                ax.axhline(bl_iso, color="black", linestyle="--", linewidth=1.0,
                           label=f"Full-dim baseline ({bl_iso:.3f})", alpha=0.7)

            gb = df.groupby(["slicing_method","retention_pct"])["isotropy_index"].agg(["mean","std"]).reset_index()
            for method in methods_to_plot:
                sub = gb[gb["slicing_method"].astype(str) == method]
                if sub.empty:
                    continue
                sub = sub.sort_values("retention_pct")
                ax.plot(sub["retention_pct"], sub["mean"],
                        marker="o", markersize=3.5, linewidth=1.2,
                        color=METHOD_COLORS.get(method, "gray"),
                        label=METHOD_LABELS.get(method, method))
                ax.fill_between(sub["retention_pct"],
                                sub["mean"] - sub["std"].fillna(0),
                                sub["mean"] + sub["std"].fillna(0),
                                color=METHOD_COLORS.get(method, "gray"), alpha=0.10)

            ax.set_xlabel("Dimension retention (%)")
            ax.set_ylabel("Isotropy index I(X)")
            ax.set_title(f"{info['label']}\n(mean over datasets)")
            ax.set_ylim(0, 1.05)
            if model == list(MODELS.keys())[0]:
                ax.legend(loc="lower left", fontsize=7)

        fig.savefig(out_dir / "isotropy_by_method_per_model.png", bbox_inches="tight")
        plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="paper/figures/cross-model")
    p.add_argument("--results-dir", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    global RESULTS_DIR
    RESULTS_DIR = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib").resolve()))
    Path(".matplotlib").mkdir(exist_ok=True)

    print("Generating cross-model comparison figures...")

    steps = [
        ("Bits vs retention heatmaps (random, k=10/50/100)",
         lambda: [fig_heatmap(out_dir, method="random", k=k) for k in [10, 50, 100]]),
        ("Bits vs retention contours (random, k=10/50/100)",
         lambda: [fig_contour(out_dir, method="random", k=k) for k in [10, 50, 100]]),
        ("Isotropy comparison (bar + vs-retention)",
         lambda: fig_isotropy(out_dir)),
        ("Isotropy by slicing method, per model",
         lambda: fig_isotropy_by_method(out_dir)),
        ("QPS vs memory (k=10)",
         lambda: fig_qps_vs_memory(out_dir, k=10)),
        ("Recall vs memory (k=10, 50, 100)",
         lambda: [fig_recall_vs_memory(out_dir, k=k) for k in [10, 50, 100]]),
        ("Recall at key operating points (k=10)",
         lambda: fig_recall_at_key_points(out_dir, k=10)),
        ("Quantization vs dimension cost (k=10)",
         lambda: fig_quantization_cliff(out_dir, k=10)),
        ("Method × model heatmap (4b, 50%, k=10)",
         lambda: fig_method_comparison(out_dir, bits=4, ret=50.0, k=10)),
        ("Method × model heatmap (4b, 90%, k=10)",
         lambda: fig_method_comparison(out_dir, bits=4, ret=90.0, k=10)),
    ]

    for name, fn in steps:
        print(f"  → {name} ...", end=" ", flush=True)
        try:
            fn()
            print("done")
        except Exception as e:
            print(f"ERROR: {e}")
            import traceback; traceback.print_exc()

    produced = sorted(out_dir.glob("*.png"))
    print(f"\nDone. {len(produced)} figures written to {out_dir}/")
    for p in produced:
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
