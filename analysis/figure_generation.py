from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from analysis.equivalence_curves import (
    aggregate_recall_surfaces,
    build_recall_surface,
    fit_isorecall_curves_per_method,
)
from analysis.plots import (
    plot_all_configs_recall_vs_memory,
    plot_iso_recall_curves,
    plot_iso_recall_per_method,
    plot_isotropy_retention,
    plot_metric_retention,
    plot_recall_mean_vs_retention,
    plot_recall_surface_contour,
    plot_recall_surface_heatmap,
    plot_tradeoff_errorbar,
    plot_variance_profile,
)


EXPERIMENT_TO_OUTPUT = {
    "replication_baselines": "baseline_replication.json",
    "method_sweep_multi_k": "ksweep.json",
    "isotropy_diagnostics": "isotropy.json",
    "equivalence_curves": "equivalence.json",
    "principled_method_comparison": "method_comparison.json",
}
# Legacy aliases kept for backward compatibility with existing CLI invocations
EXPERIMENT_ALIASES = {
    "phase1": "replication_baselines",
    "phase2a": "method_sweep_multi_k",
    "phase2b": "isotropy_diagnostics",
    "phase2c": "equivalence_curves",
    "phase2d": "principled_method_comparison",
}

DEFAULT_KS = (10, 50, 100)
BASELINE_METHOD = "none"
BASELINE_RETENTION = 100.0


def _model_slug(model: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip())
    s = s.replace("/", "__")
    return s or "model"


def _experiment_result_filename(phase: str, model: str | None = None) -> str:
    base = EXPERIMENT_TO_OUTPUT[phase]
    if model is None:
        return base
    p = Path(base)
    slug = _model_slug(model)
    if f"_{slug}" in p.stem:
        return str(p)
    return str(p.with_name(f"{p.stem}_{slug}{p.suffix}"))


def _load_json(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_records(payload) -> List[Dict]:
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "records" in payload:
        return payload["records"]
    return []


def _to_dataframe(payload) -> pd.DataFrame:
    records = _safe_records(payload)
    if not records:
        return pd.DataFrame()
    return pd.DataFrame.from_records(records)


def _aggregate_with_uncertainty(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    existing_group = [c for c in group_cols if c in df.columns]
    existing_metrics = [c for c in metric_cols if c in df.columns]
    if not existing_group or not existing_metrics:
        return pd.DataFrame()

    grouped = (
        df.groupby(existing_group, dropna=False)[existing_metrics]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    grouped.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else str(col) for col in grouped.columns
    ]
    rename = {}
    for metric in existing_metrics:
        rename[f"{metric}_mean"] = f"{metric}_mean"
        rename[f"{metric}_std"] = f"{metric}_std"
        rename[f"{metric}_count"] = "n_runs" if metric == existing_metrics[0] else f"{metric}_n"
    grouped = grouped.rename(columns=rename)
    for metric in existing_metrics:
        std_col = f"{metric}_std"
        if std_col in grouped.columns:
            grouped[std_col] = grouped[std_col].fillna(0.0)
    if "n_runs" in grouped.columns:
        grouped["n_runs"] = grouped["n_runs"].fillna(1).astype(int)
    return grouped


def _tradeoff_group_cols(df: pd.DataFrame) -> List[str]:
    preferred = [
        "dataset",
        "slicing_method",
        "retention_pct",
        "quantization_bits",
        "k",
        "memory_bits_per_vec",
        "quantization_mode",
        "qb_query",
    ]
    return [c for c in preferred if c in df.columns]


def _isotropy_group_cols(df: pd.DataFrame) -> List[str]:
    preferred = ["dataset", "slicing_method", "retention_pct"]
    return [c for c in preferred if c in df.columns]


def _ksweep_recall_retention_group_cols(df: pd.DataFrame) -> List[str]:
    """Averages across runs (and a single `memory_bits_per_vec` if duplicated) for recall-vs-retention sweeps."""
    preferred = [
        "dataset",
        "slicing_method",
        "retention_pct",
        "quantization_bits",
        "k",
        "quantization_mode",
        "qb_query",
    ]
    return [c for c in preferred if c in df.columns]


def _filter_k(df: pd.DataFrame, k: int) -> pd.DataFrame:
    if "k" not in df.columns:
        return df
    return df[df["k"] == k].copy()


def _mask_baseline_full_dim(
    df: pd.DataFrame,
) -> Optional[pd.Series]:
    if df.empty or "slicing_method" not in df.columns or "retention_pct" not in df.columns:
        return None
    rp = pd.to_numeric(df["retention_pct"], errors="coerce")
    m = (df["slicing_method"].astype(str) == BASELINE_METHOD) & (rp == float(BASELINE_RETENTION))
    if not m.any():
        return None
    return m


def _row_baseline(
    df: pd.DataFrame,
    *,
    dataset: Optional[str] = None,
    k: Optional[int] = None,
    quantization_bits: Optional[int] = None,
) -> Optional[pd.Series]:
    m = _mask_baseline_full_dim(df)
    if m is None or not m.any():
        return None
    m = m.copy()
    if dataset is not None and "dataset" in df.columns:
        m &= df["dataset"].astype(str) == str(dataset)
    if k is not None and "k" in df.columns:
        m &= df["k"] == k
    if quantization_bits is not None and "quantization_bits" in df.columns:
        m &= df["quantization_bits"] == int(quantization_bits)
    if not m.any():
        return None
    return df.loc[m].iloc[0]


def _recall_baseline(
    df: pd.DataFrame,
    *,
    dataset: Optional[str],
    k: int,
    qb: int,
) -> tuple[Optional[float], Optional[float]]:
    r = _row_baseline(df, dataset=dataset, k=k, quantization_bits=qb)
    if r is None:
        return None, None
    rm, rs = r.get("recall_mean"), r.get("recall_std")
    if rs is not None and pd.isna(rs):
        rs = 0.0
    return (float(rm) if rm is not None else None, float(rs) if rs is not None else 0.0)


def _isotropy_corpus_baseline(
    df: pd.DataFrame,
    *,
    dataset: str,
    y_mean: str,
    y_std: str,
) -> tuple[Optional[float], Optional[float]]:
    m = (df["dataset"].astype(str) == str(dataset)) if "dataset" in df.columns else pd.Series([True] * len(df), index=df.index)
    if "slicing_method" in df.columns:
        m &= df["slicing_method"].astype(str) == BASELINE_METHOD
    if "retention_pct" in df.columns:
        m &= pd.to_numeric(df["retention_pct"], errors="coerce") == float(BASELINE_RETENTION)
    sub = df.loc[m]
    if sub.empty or y_mean not in sub.columns:
        return None, None
    row0 = sub.iloc[0]
    s = row0.get(y_std)
    if s is not None and pd.isna(s):
        s = 0.0
    return (float(row0[y_mean]) if row0.get(y_mean) is not None else None, float(s) if s is not None else 0.0)


def _tradeoff_plot_kwargs(tradeoff_layout: str, ds: pd.DataFrame) -> Dict[str, Any]:
    """Extra plot_tradeoff_errorbar args: faceting, dodge, retention marker sizes (not a giant per-config legend)."""
    if tradeoff_layout == "legacy":
        return {}
    if ds.empty:
        return {}
    kw: Dict[str, Any] = {"dodge_by_hue": True}
    if "retention_pct" in ds.columns:
        kw["size_col"] = "retention_pct"
        kw["size_legend_ticks"] = (50.0, 75.0, 100.0)
    if "quantization_bits" in ds.columns:
        kw["facet_col"] = "quantization_bits"
    if "quantization_mode" in ds.columns and ds["quantization_mode"].dropna().astype(str).nunique() > 1:
        kw["style_col"] = "quantization_mode"
    elif "qb_query" in ds.columns and ds["qb_query"].dropna().nunique() > 1:
        kw["style_col"] = "qb_query"
    return kw


def _tradeoff_metric_columns(df: pd.DataFrame) -> List[str]:
    """Metrics to aggregate for tradeoff plots (ANN + optional BEIR + QPS)."""
    cols = ["recall", "qps"]
    if "recall_beir_qrels" in df.columns:
        cols.append("recall_beir_qrels")
    return [c for c in cols if c in df.columns]


def _dataset_splits(df: pd.DataFrame) -> List[tuple[str, pd.DataFrame]]:
    if df.empty:
        return []
    if "dataset" not in df.columns:
        return [("all", df)]
    names = sorted(df["dataset"].dropna().astype(str).unique().tolist())
    splits = []
    for name in names:
        subset = df[df["dataset"].astype(str) == name].copy()
        if not subset.empty:
            splits.append((name, subset))
    return splits


def _recall_surface_metric_columns(df: pd.DataFrame) -> List[tuple[str, str, str]]:
    """Return (metric_mean_col, file_token, label) tuples for surface plotting.

    Always includes ANN fidelity (``recall_mean``); appends the BEIR variant when
    ``recall_beir_qrels_mean`` is present and has at least one finite value.
    """
    out: List[tuple[str, str, str]] = []
    if "recall_mean" in df.columns:
        out.append(("recall_mean", "ann", "ANN recall"))
    if "recall_beir_qrels_mean" in df.columns and df["recall_beir_qrels_mean"].notna().any():
        out.append(("recall_beir_qrels_mean", "beir", "BEIR relevance recall"))
    return out


def _emit_equivalence_surface_figures(
    *,
    agg: pd.DataFrame,
    raw_df: pd.DataFrame,
    out_dir: Path,
    ks: Sequence[int],
    model_slug: str = "",
) -> None:
    """Emit per-(dataset, method) and aggregate recall surface heatmaps + contours."""
    if agg is None or agg.empty:
        return
    metric_cols = _recall_surface_metric_columns(agg)
    if not metric_cols:
        return

    method_col = "slicing_method"
    if method_col not in agg.columns or "dataset" not in agg.columns or "k" not in agg.columns:
        return

    methods = [
        m
        for m in sorted(agg[method_col].dropna().astype(str).unique().tolist())
        if str(m) != BASELINE_METHOD
    ]
    datasets = sorted(agg["dataset"].dropna().astype(str).unique().tolist())

    dims_estimate = _infer_dims(raw_df)
    msuffix = f"_{model_slug}" if model_slug else ""

    for k in ks:
        agg_k = _filter_k(agg, k=int(k))
        if agg_k.empty:
            continue
        per_method_normalized: Dict[str, List[pd.DataFrame]] = {m: [] for m in methods}
        all_normalized: List[pd.DataFrame] = []
        for metric_mean, metric_token, metric_label in metric_cols:
            for dataset in datasets:
                for method in methods:
                    surface = build_recall_surface(
                        agg_k,
                        dataset=dataset,
                        slicing_method=method,
                        k=int(k),
                        metric_mean=metric_mean,
                    )
                    if surface.empty:
                        continue
                    title_base = (
                        f"Equivalence {metric_label}@{k} surface — {dataset} / {method}"
                    )
                    # Plan filenames: ANN = ``heatmap_{dataset}_{method}_k{k}.png``;
                    # BEIR = ``heatmap_beir_{dataset}_{method}_k{k}.png``.
                    name_mid = (
                        f"{dataset}_{method}"
                        if metric_token == "ann"
                        else f"{metric_token}_{dataset}_{method}"
                    )
                    plot_recall_surface_heatmap(
                        surface,
                        out_path=str(
                            out_dir / f"equivalence_equivalence_surface_heatmap_{name_mid}_k{k}{msuffix}.png"
                        ),
                        title=title_base,
                        y_label=f"{metric_label}@{k}",
                    )
                    plot_recall_surface_contour(
                        surface,
                        out_path=str(
                            out_dir / f"equivalence_equivalence_surface_contour_{name_mid}_k{k}{msuffix}.png"
                        ),
                        title=title_base,
                        dims=dims_estimate,
                        y_label=f"{metric_label}@{k}",
                    )
                    if metric_token == "ann":
                        per_method_normalized[method].append(surface)
                        all_normalized.append(surface)
            # BEIR: per-method aggregate across datasets (full-dim normalized), when at
            # least two datasets contribute surfaces for that method.
            if metric_token == "beir":
                beir_surfaces_by_method: Dict[str, List[pd.DataFrame]] = {m: [] for m in methods}
                for dataset in datasets:
                    for method in methods:
                        s = build_recall_surface(
                            agg_k,
                            dataset=dataset,
                            slicing_method=method,
                            k=int(k),
                            metric_mean=metric_mean,
                        )
                        if not s.empty:
                            beir_surfaces_by_method[method].append(s)
                for method, frames in beir_surfaces_by_method.items():
                    if len(frames) < 2:
                        continue
                    aggregated = aggregate_recall_surfaces(frames, normalize="full_dim")
                    if aggregated.empty:
                        continue
                    title_agg = (
                        f"Equivalence {metric_label}@{k} aggregate surface — {method} "
                        "(mean across datasets, full-dim normalized)"
                    )
                    plot_recall_surface_heatmap(
                        aggregated,
                        out_path=str(
                            out_dir
                            / f"equivalence_equivalence_surface_heatmap_aggregate_{metric_token}_{method}_k{k}{msuffix}.png"
                        ),
                        title=title_agg,
                        y_label=f"{metric_label}@{k} (normalized)",
                    )
                    plot_recall_surface_contour(
                        aggregated,
                        out_path=str(
                            out_dir
                            / f"equivalence_equivalence_surface_contour_aggregate_{metric_token}_{method}_k{k}{msuffix}.png"
                        ),
                        title=title_agg,
                        dims=dims_estimate,
                        y_label=f"{metric_label}@{k} (normalized)",
                    )
        # ANN per-method aggregates and grand "all" aggregate.
        for method, frames in per_method_normalized.items():
            if len(frames) < 2:
                continue
            aggregated = aggregate_recall_surfaces(frames, normalize="full_dim")
            if aggregated.empty:
                continue
            title_agg = (
                f"Equivalence ANN recall@{k} aggregate surface — {method} "
                "(mean across datasets, full-dim normalized)"
            )
            plot_recall_surface_heatmap(
                aggregated,
                out_path=str(
                    out_dir / f"equivalence_equivalence_surface_heatmap_aggregate_{method}_k{k}{msuffix}.png"
                ),
                title=title_agg,
                y_label=f"ANN recall@{k} (normalized)",
            )
            plot_recall_surface_contour(
                aggregated,
                out_path=str(
                    out_dir / f"equivalence_equivalence_surface_contour_aggregate_{method}_k{k}{msuffix}.png"
                ),
                title=title_agg,
                dims=dims_estimate,
                y_label=f"ANN recall@{k} (normalized)",
            )
        if len(all_normalized) >= 2:
            grand = aggregate_recall_surfaces(all_normalized, normalize="full_dim")
            if not grand.empty:
                title_all = (
                    f"Equivalence ANN recall@{k} aggregate surface — all methods × datasets "
                    "(full-dim normalized)"
                )
                plot_recall_surface_heatmap(
                    grand,
                    out_path=str(out_dir / f"equivalence_equivalence_surface_heatmap_aggregate_all_k{k}{msuffix}.png"),
                    title=title_all,
                    y_label=f"ANN recall@{k} (normalized)",
                )
                plot_recall_surface_contour(
                    grand,
                    out_path=str(out_dir / f"equivalence_equivalence_surface_contour_aggregate_all_k{k}{msuffix}.png"),
                    title=title_all,
                    dims=dims_estimate,
                    y_label=f"ANN recall@{k} (normalized)",
                )


def generate_cross_model_equivalence_aggregate(
    *,
    results_dir: str,
    output_dir: str,
    models: Sequence[str],
    ks: Sequence[int] = DEFAULT_KS,
    metric_mean: str = "recall_mean",
    metric_token: str = "ann",
    metric_label: str = "ANN recall",
) -> None:
    """Emit recall-surface aggregates across multiple models (equivalence study).

    For each ``k``, loads ``equivalence_<slug>.json`` for each model,
    aggregates per-dataset surfaces into a per-model surface (``normalize="full_dim"``),
    then averages the per-model surfaces (``normalize="full_dim"`` again so models
    on different absolute scales are comparable). Emits a heatmap and a contour
    PNG to ``output_dir``.
    """
    if not models:
        return
    results_path = Path(results_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_k_per_model_surfaces: Dict[int, List[pd.DataFrame]] = {int(k): [] for k in ks}
    dims_estimate: Optional[float] = None
    for model in models:
        payload = _load_json(
            results_path / _experiment_result_filename("equivalence_curves", model=model)
        )
        df = _to_dataframe(payload)
        if df.empty:
            continue
        agg = _aggregate_with_uncertainty(
            df=df,
            group_cols=_tradeoff_group_cols(df),
            metric_cols=_tradeoff_metric_columns(df),
        )
        if agg.empty:
            continue
        if dims_estimate is None:
            dims_estimate = _infer_dims(df)
        if "slicing_method" not in agg.columns or "dataset" not in agg.columns:
            continue
        methods = [
            m
            for m in sorted(agg["slicing_method"].dropna().astype(str).unique().tolist())
            if str(m) != BASELINE_METHOD
        ]
        datasets = sorted(agg["dataset"].dropna().astype(str).unique().tolist())
        for k in ks:
            agg_k = _filter_k(agg, k=int(k))
            if agg_k.empty:
                continue
            per_dataset_method_surfaces: List[pd.DataFrame] = []
            for dataset in datasets:
                for method in methods:
                    s = build_recall_surface(
                        agg_k,
                        dataset=dataset,
                        slicing_method=method,
                        k=int(k),
                        metric_mean=metric_mean,
                    )
                    if not s.empty:
                        per_dataset_method_surfaces.append(s)
            if per_dataset_method_surfaces:
                model_surface = aggregate_recall_surfaces(
                    per_dataset_method_surfaces, normalize="full_dim"
                )
                if not model_surface.empty:
                    per_k_per_model_surfaces[int(k)].append(model_surface)

    for k, frames in per_k_per_model_surfaces.items():
        if len(frames) < 2:
            continue
        grand = aggregate_recall_surfaces(frames, normalize="full_dim")
        if grand.empty:
            continue
        title = (
            f"Equivalence {metric_label}@{k} aggregate surface — all models × datasets × methods "
            "(full-dim normalized)"
        )
        models_suffix = (
            f"k{k}.png"
            if metric_token == "ann"
            else f"{metric_token}_k{k}.png"
        )
        plot_recall_surface_heatmap(
            grand,
            out_path=str(
                out_dir / f"equivalence_equivalence_surface_heatmap_aggregate_all_models_{models_suffix}"
            ),
            title=title,
            y_label=f"{metric_label}@{k} (normalized)",
        )
        plot_recall_surface_contour(
            grand,
            out_path=str(
                out_dir / f"equivalence_equivalence_surface_contour_aggregate_all_models_{models_suffix}"
            ),
            title=title,
            dims=dims_estimate,
            y_label=f"{metric_label}@{k} (normalized)",
        )


def _infer_dims(raw_df: pd.DataFrame) -> Optional[float]:
    """Recover full embedding dim from the raw records using ``memory_bits_per_vec``."""
    if raw_df is None or raw_df.empty:
        return None
    needed = {"memory_bits_per_vec", "quantization_bits", "retention_pct"}
    if not needed.issubset(raw_df.columns):
        return None
    sub = raw_df[list(needed)].copy()
    for c in needed:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna()
    sub = sub[(sub["quantization_bits"] > 0) & (sub["retention_pct"] > 0)]
    if sub.empty:
        return None
    dims_est = sub["memory_bits_per_vec"] / (sub["quantization_bits"] * sub["retention_pct"] / 100.0)
    median = float(dims_est.median())
    return median if median > 0 else None


def generate_figures(
    results_dir: str = "results",
    output_dir: str = "paper/figures",
    phases: Sequence[str] = (
        "replication_baselines",
        "method_sweep_multi_k",
        "isotropy_diagnostics",
        "equivalence_curves",
        "principled_method_comparison",
    ),
    model: str | None = None,
    ks: Sequence[int] = DEFAULT_KS,
    max_plots_per_phase: int = 64,
    tradeoff_layout: str = "faceted",
) -> None:
    results_path = Path(results_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Model slug appended to every output filename so figures are unambiguously
    # identified by the model that produced them.
    mslug = _model_slug(model) if model else ""
    msuffix = f"_{mslug}" if mslug else ""

    def fp(name: str) -> str:
        """Insert model suffix before the .png extension."""
        stem, ext = name.rsplit(".", 1)
        return str(out_dir / f"{stem}{msuffix}.{ext}")

    normalized_phases = []
    for p in phases:
        canonical = EXPERIMENT_ALIASES.get(str(p), str(p))
        if canonical not in normalized_phases:
            normalized_phases.append(canonical)

    if "replication_baselines" in normalized_phases:
        payload = _load_json(results_path / _experiment_result_filename("replication_baselines", model=model))
        df = _to_dataframe(payload)
        agg = _aggregate_with_uncertainty(
            df=df,
            group_cols=_tradeoff_group_cols(df),
            metric_cols=_tradeoff_metric_columns(df),
        )
        k = 10
        subset = _filter_k(agg, k=k)
        if not subset.empty:
            for dataset, ds in _dataset_splits(subset):
                tkw = _tradeoff_plot_kwargs(tradeoff_layout, ds).copy()
                sty = tkw.pop("style_col", None)
                plot_tradeoff_errorbar(
                    ds,
                    out_path=fp(f"baseline_recall_vs_memory_errorbar_k10_{dataset}.png"),
                    title=(
                        f"Baseline ANN recall@10 (vs exact IP) vs Memory "
                        f"({dataset}, mean +/- std)"
                    ),
                    x_col="memory_bits_per_vec",
                    y_col="recall_mean",
                    yerr_col="recall_std",
                    hue_col="slicing_method",
                    style_col=sty,
                    y_label="ANN recall@10",
                    baseline_hue=BASELINE_METHOD,
                    **tkw,
                )
                if (
                    "recall_beir_qrels_mean" in ds.columns
                    and ds["recall_beir_qrels_mean"].notna().any()
                ):
                    plot_tradeoff_errorbar(
                        ds,
                        out_path=fp(f"baseline_beir_recall_vs_memory_errorbar_k10_{dataset}.png"),
                        title=(
                            f"Baseline BEIR relevance recall@10 vs Memory "
                            f"({dataset}, mean +/- std)"
                        ),
                        x_col="memory_bits_per_vec",
                        y_col="recall_beir_qrels_mean",
                        yerr_col="recall_beir_qrels_std",
                        hue_col="slicing_method",
                        style_col=sty,
                        y_label="BEIR relevance recall@10",
                        baseline_hue=BASELINE_METHOD,
                        **tkw,
                    )
                plot_tradeoff_errorbar(
                    ds,
                    out_path=fp(f"baseline_qps_vs_memory_errorbar_k10_{dataset}.png"),
                    title=f"Baseline QPS vs Memory ({dataset}, mean +/- std)",
                    x_col="memory_bits_per_vec",
                    y_col="qps_mean",
                    yerr_col="qps_std",
                    hue_col="slicing_method",
                    style_col=sty,
                    y_label="QPS",
                    baseline_hue=BASELINE_METHOD,
                    **tkw,
                )
    if "method_sweep_multi_k" in normalized_phases:
        payload = _load_json(results_path / _experiment_result_filename("method_sweep_multi_k", model=model))
        df = _to_dataframe(payload)
        agg = _aggregate_with_uncertainty(
            df=df,
            group_cols=_tradeoff_group_cols(df),
            metric_cols=_tradeoff_metric_columns(df),
        )
        # Recall-vs-retention: aggregate only over (dataset, method, retention, qb, k) so
        # each line is a single time series across retention_pct for that method.
        sweep_df = _aggregate_with_uncertainty(
            df=df,
            group_cols=_ksweep_recall_retention_group_cols(df),
            metric_cols=_tradeoff_metric_columns(df),
        )
        for k in ks:
            subset = _filter_k(agg, k=k)
            if subset.empty:
                continue
            for dataset, ds in _dataset_splits(subset):
                tkw = _tradeoff_plot_kwargs(tradeoff_layout, ds).copy()
                sty = tkw.pop("style_col", None)
                plot_tradeoff_errorbar(
                    ds,
                    out_path=fp(f"ksweep_recall_vs_memory_errorbar_k{k}_{dataset}.png"),
                    title=(
                        f"K-sweep ANN recall@{k} (vs exact IP) vs Memory "
                        f"({dataset}, mean +/- std)"
                    ),
                    x_col="memory_bits_per_vec",
                    y_col="recall_mean",
                    yerr_col="recall_std",
                    hue_col="slicing_method",
                    style_col=sty,
                    y_label=f"ANN recall@{k}",
                    baseline_hue=BASELINE_METHOD,
                    **tkw,
                )
                if (
                    "recall_beir_qrels_mean" in ds.columns
                    and ds["recall_beir_qrels_mean"].notna().any()
                ):
                    plot_tradeoff_errorbar(
                        ds,
                        out_path=fp(f"ksweep_beir_recall_vs_memory_errorbar_k{k}_{dataset}.png"),
                        title=(
                            f"K-sweep BEIR relevance recall@{k} vs Memory "
                            f"({dataset}, mean +/- std)"
                        ),
                        x_col="memory_bits_per_vec",
                        y_col="recall_beir_qrels_mean",
                        yerr_col="recall_beir_qrels_std",
                        hue_col="slicing_method",
                        style_col=sty,
                        y_label=f"BEIR relevance recall@{k}",
                        baseline_hue=BASELINE_METHOD,
                        **tkw,
                    )
        # Single-panel "all configurations" (k=10): method color + qb marker + retention size.
        all_cfg_k = 10
        all_cfg = _filter_k(agg, k=all_cfg_k)
        if not all_cfg.empty:
            for dataset, ds in _dataset_splits(all_cfg):
                plot_all_configs_recall_vs_memory(
                    ds,
                    out_path=fp(f"all_configs_recall_vs_memory_k{all_cfg_k}_{dataset}.png"),
                    title=f"Memory vs Recall@{all_cfg_k} — Pareto frontier ({dataset})",
                    y_label=f"Recall@{all_cfg_k}",
                )
        sweep_count = 0
        if not sweep_df.empty and all(c in sweep_df.columns for c in ["dataset", "quantization_bits", "k"]):
            datasets = sorted(sweep_df["dataset"].dropna().unique().tolist())
            qbits = sorted(sweep_df["quantization_bits"].dropna().astype(int).unique().tolist())
            for dataset in datasets:
                ds = sweep_df[sweep_df["dataset"] == dataset]
                for qb in qbits:
                    for k in ks:
                        if sweep_count >= max_plots_per_phase:
                            break
                        subset = ds[(ds["quantization_bits"] == qb) & (ds["k"] == k)]
                        if subset.empty:
                            continue
                        b_y, b_e = _recall_baseline(sweep_df, dataset=dataset, k=int(k), qb=int(qb))
                        line_sub = subset[subset["slicing_method"].astype(str) != BASELINE_METHOD]
                        if line_sub.empty:
                            line_sub = subset
                        plot_recall_mean_vs_retention(
                            line_sub,
                            out_path=fp(f"ksweep_recall_vs_retention_{dataset}_qb{qb}_k{k}.png"),
                            title=f"K-sweep Mean Recall vs Retention ({dataset}, qb={qb}, k={k}, mean±std over runs)",
                            hue_col="slicing_method",
                            baseline_y=b_y,
                            baseline_yerr=(b_e if b_e and b_e > 0 else None) if b_y is not None else None,
                        )
                        sweep_count += 1
    if "equivalence_curves" in normalized_phases:
        payload = _load_json(results_path / _experiment_result_filename("equivalence_curves", model=model))
        df = _to_dataframe(payload)
        agg = _aggregate_with_uncertainty(
            df=df,
            group_cols=_tradeoff_group_cols(df),
            metric_cols=_tradeoff_metric_columns(df),
        )
        for k in ks:
            subset = _filter_k(agg, k=k)
            if subset.empty:
                continue
            for dataset, ds in _dataset_splits(subset):
                tkw = _tradeoff_plot_kwargs(tradeoff_layout, ds).copy()
                sty = tkw.pop("style_col", None)
                plot_tradeoff_errorbar(
                    ds,
                    out_path=fp(f"equivalence_recall_vs_memory_errorbar_k{k}_{dataset}.png"),
                    title=(
                        f"Equivalence ANN recall@{k} (vs exact IP) vs Memory "
                        f"({dataset}, mean +/- std)"
                    ),
                    x_col="memory_bits_per_vec",
                    y_col="recall_mean",
                    yerr_col="recall_std",
                    hue_col="slicing_method",
                    style_col=sty,
                    y_label=f"ANN recall@{k}",
                    baseline_hue=BASELINE_METHOD,
                    **tkw,
                )
                if (
                    "recall_beir_qrels_mean" in ds.columns
                    and ds["recall_beir_qrels_mean"].notna().any()
                ):
                    plot_tradeoff_errorbar(
                        ds,
                        out_path=fp(f"equivalence_beir_recall_vs_memory_errorbar_k{k}_{dataset}.png"),
                        title=(
                            f"Equivalence BEIR relevance recall@{k} vs Memory "
                            f"({dataset}, mean +/- std)"
                        ),
                        x_col="memory_bits_per_vec",
                        y_col="recall_beir_qrels_mean",
                        yerr_col="recall_beir_qrels_std",
                        hue_col="slicing_method",
                        style_col=sty,
                        y_label=f"BEIR relevance recall@{k}",
                        baseline_hue=BASELINE_METHOD,
                        **tkw,
                    )
        if isinstance(payload, dict) and isinstance(payload.get("iso_recall_curves"), dict):
            plot_iso_recall_curves(
                payload["iso_recall_curves"],
                out_path=fp("equivalence_iso_recall_curves.png"),
            )
        _emit_equivalence_surface_figures(
            agg=agg,
            raw_df=df,
            out_dir=out_dir,
            ks=ks,
            model_slug=mslug,
        )
        records = _safe_records(payload)
        if records:
            for k in ks:
                curves_by_method = fit_isorecall_curves_per_method(
                    records,
                    targets=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
                    k=int(k),
                )
                if curves_by_method:
                    # Exclude the "none" (baseline) method — it has data only at
                    # 100% retention so its subplot would be nearly empty.
                    curves_by_method = {
                        m: c for m, c in curves_by_method.items() if m != "none"
                    }
                    plot_iso_recall_per_method(
                        curves_by_method,
                        out_path=fp(f"equivalence_iso_recall_per_method_k{k}.png"),
                        title=f"Iso-Recall Curves per Method (k={k})",
                    )
    if "principled_method_comparison" in normalized_phases:
        payload = _load_json(results_path / _experiment_result_filename("principled_method_comparison", model=model))
        df = _to_dataframe(payload)
        agg = _aggregate_with_uncertainty(
            df=df,
            group_cols=_tradeoff_group_cols(df),
            metric_cols=_tradeoff_metric_columns(df),
        )
        for k in ks:
            subset = _filter_k(agg, k=k)
            if subset.empty:
                continue
            for dataset, ds in _dataset_splits(subset):
                tkw = _tradeoff_plot_kwargs(tradeoff_layout, ds).copy()
                sty = tkw.pop("style_col", None)
                plot_tradeoff_errorbar(
                    ds,
                    out_path=fp(f"methods_recall_vs_memory_errorbar_k{k}_{dataset}.png"),
                    title=(
                        f"Methods ANN recall@{k} (vs exact IP) vs Memory "
                        f"({dataset}, mean +/- std)"
                    ),
                    x_col="memory_bits_per_vec",
                    y_col="recall_mean",
                    yerr_col="recall_std",
                    hue_col="slicing_method",
                    style_col=sty,
                    y_label=f"ANN recall@{k}",
                    baseline_hue=BASELINE_METHOD,
                    **tkw,
                )
                if (
                    "recall_beir_qrels_mean" in ds.columns
                    and ds["recall_beir_qrels_mean"].notna().any()
                ):
                    plot_tradeoff_errorbar(
                        ds,
                        out_path=fp(f"methods_beir_recall_vs_memory_errorbar_k{k}_{dataset}.png"),
                        title=(
                            f"Methods BEIR relevance recall@{k} vs Memory "
                            f"({dataset}, mean +/- std)"
                        ),
                        x_col="memory_bits_per_vec",
                        y_col="recall_beir_qrels_mean",
                        yerr_col="recall_beir_qrels_std",
                        hue_col="slicing_method",
                        style_col=sty,
                        y_label=f"BEIR relevance recall@{k}",
                        baseline_hue=BASELINE_METHOD,
                        **tkw,
                    )
    if "isotropy_diagnostics" in normalized_phases:
        payload = _load_json(results_path / _experiment_result_filename("isotropy_diagnostics", model=model))
        records = _safe_records(payload)
        df = _to_dataframe(payload)
        agg = _aggregate_with_uncertainty(
            df=df,
            group_cols=_isotropy_group_cols(df),
            metric_cols=["isotropy_index", "dot_product_variance"],
        )
        for row in records:
            var_profile = row.get("variance_profile")
            dataset = row.get("dataset")
            if dataset and isinstance(var_profile, list) and var_profile:
                plot_variance_profile(
                    var_profile,
                    fp(f"isotropy_variance_profile_{dataset}.png"),
                    f"Isotropy Variance Profile ({dataset})",
                )
        if not agg.empty and "dataset" in agg.columns:
            for dataset in sorted(agg["dataset"].dropna().unique().tolist()):
                ds = agg[agg["dataset"] == dataset]
                if ds.empty:
                    continue
                iso_y, iso_ey = _isotropy_corpus_baseline(
                    ds, dataset=dataset, y_mean="isotropy_index_mean", y_std="isotropy_index_std"
                )
                dot_y, dot_ey = _isotropy_corpus_baseline(
                    ds, dataset=dataset, y_mean="dot_product_variance_mean", y_std="dot_product_variance_std"
                )
                ds_line = ds[ds["slicing_method"].astype(str) != BASELINE_METHOD]
                if ds_line.empty:
                    ds_line = ds
                plot_isotropy_retention(
                    ds_line,
                    out_path=fp(f"isotropy_isotropy_vs_retention_{dataset}.png"),
                    title=f"Isotropy Isotropy vs Retention ({dataset})",
                    baseline_y=iso_y,
                    baseline_yerr=(iso_ey if iso_ey and iso_ey > 0 else None) if iso_y is not None else None,
                )
                plot_metric_retention(
                    ds_line,
                    out_path=fp(f"isotropy_dotvar_vs_retention_{dataset}.png"),
                    title=f"Isotropy Dot Variance vs Retention ({dataset})",
                    y_col="dot_product_variance_mean",
                    yerr_col="dot_product_variance_std",
                    y_label="Dot-product variance",
                    baseline_y=dot_y,
                    baseline_yerr=(dot_ey if dot_ey and dot_ey > 0 else None) if dot_y is not None else None,
                )
