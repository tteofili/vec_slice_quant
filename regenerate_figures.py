from __future__ import annotations

import argparse
import os
from pathlib import Path

PHASES = ["phase1", "phase2a", "phase2b", "phase2c", "phase2d"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate Matplotlib figures from results JSON files.")
    parser.add_argument(
        "--phases",
        nargs="+",
        default=list(PHASES),
        choices=list(PHASES),
        help="Subset of phases to regenerate figures for.",
    )
    parser.add_argument("--results-dir", default="results", help="Directory containing experiment JSON outputs.")
    parser.add_argument("--output-dir", default="paper/figures", help="Directory for generated figures.")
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
    return parser.parse_args()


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
    from analysis.figure_generation import generate_figures

    generate_figures(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        phases=args.phases,
        ks=args.ks,
        max_plots_per_phase=args.max_plots_per_phase,
    )
    print(f"Figures regenerated in {args.output_dir}")


if __name__ == "__main__":
    main()
