from __future__ import annotations

import argparse
import os
from pathlib import Path

EXPERIMENTS = [
    "replication_baselines",
    "method_sweep_multi_k",
    "isotropy_diagnostics",
    "equivalence_curves",
    "principled_method_comparison",
]
EXPERIMENT_ALIASES = {
    "phase1": "replication_baselines",
    "phase2a": "method_sweep_multi_k",
    "phase2b": "isotropy_diagnostics",
    "phase2c": "equivalence_curves",
    "phase2d": "principled_method_comparison",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate Matplotlib figures from results JSON files.")
    supported = list(EXPERIMENTS)
    alias_supported = list(EXPERIMENT_ALIASES)
    parser.add_argument(
        "--phases",
        nargs="+",
        default=list(EXPERIMENTS),
        choices=[*supported, *alias_supported],
        help="Subset of experiments to regenerate figures for (descriptive names preferred; phase* aliases are accepted).",
    )
    parser.add_argument("--results-dir", default="results", help="Directory containing experiment JSON outputs.")
    parser.add_argument("--output-dir", default="paper/figures", help="Directory for generated figures.")
    parser.add_argument(
        "--model",
        default=None,
        help="Optional embedding model id. When set, loads model-specific result filenames.",
    )
    parser.add_argument(
        "--cross-model-equivalence",
        nargs="+",
        default=None,
        metavar="MODEL",
        help=(
            "Optional list of embedding model ids to aggregate the Phase 2C "
            "equivalence recall surface across (in addition to per-model figures). "
            "Emits phase2c_equivalence_surface_*_aggregate_all_models_*.png."
        ),
    )
    parser.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=[10, 50, 100],
        help="k values to include for multi-k figure generation.",
    )
    parser.add_argument(
        "--max-plots-per-phase",
        type=int,
        default=64,
        help="Safety cap for plots emitted in each phase branch (Phase 2A may emit one recall-vs-retention per dataset×qb×k).",
    )
    parser.add_argument(
        "--tradeoff-layout",
        choices=["faceted", "legacy"],
        default="faceted",
        help="Memory–metric tradeoff figures: faceted by quantization bits, hue dodge, and retention marker sizes, or original single-panel style.",
    )
    return parser.parse_args()


def _normalize_experiment_name(name: str) -> str:
    return EXPERIMENT_ALIASES.get(name, name)


def _normalize_experiments(names: list[str]) -> list[str]:
    out: list[str] = []
    for n in names:
        normalized = _normalize_experiment_name(n)
        if normalized not in out:
            out.append(normalized)
    return out


def _configure_matplotlib_cache() -> None:
    mpl_dir = Path(".matplotlib").resolve()
    cache_dir = Path(".cache").resolve()
    mpl_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))


def main() -> None:
    _configure_matplotlib_cache()
    args = parse_args()
    from analysis.figure_generation import (
        generate_cross_model_equivalence_aggregate,
        generate_figures,
    )

    generate_figures(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        phases=_normalize_experiments(args.phases),
        model=args.model,
        ks=args.ks,
        max_plots_per_phase=args.max_plots_per_phase,
        tradeoff_layout=args.tradeoff_layout,
    )
    if args.cross_model_equivalence:
        generate_cross_model_equivalence_aggregate(
            results_dir=args.results_dir,
            output_dir=args.output_dir,
            models=args.cross_model_equivalence,
            ks=args.ks,
        )
    print(f"Figures regenerated in {args.output_dir}")


if __name__ == "__main__":
    main()
