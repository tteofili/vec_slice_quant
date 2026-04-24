from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


PHASE_TO_MODULE = {
    "phase1": "experiments.phase1_replication",
    "phase2a": "experiments.phase2a_k_sweep",
    "phase2b": "experiments.phase2b_isotropy",
    "phase2c": "experiments.phase2c_equivalence",
    "phase2d": "experiments.phase2d_principled",
}

PHASE_TO_OUTPUT = {
    "phase1": "results/phase1_replication.json",
    "phase2a": "results/phase2a_k_sweep.json",
    "phase2b": "results/phase2b_isotropy.json",
    "phase2c": "results/phase2c_equivalence.json",
    "phase2d": "results/phase2d_principled.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all vec_slice_quant experiments and plot summaries.")
    parser.add_argument(
        "--phases",
        nargs="+",
        default=["phase1", "phase2a", "phase2b", "phase2c", "phase2d"],
        choices=list(PHASE_TO_MODULE),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["fiqa", "trec-covid", "quora", "nfcorpus", "arguana", "scidocs"],
    )
    parser.add_argument(
        "--model",
        default="jinaai/jina-embeddings-v3",
        help="Embedding model id; also selects the cache directory under data/embeddings/.",
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=None,
        help="Optional override for synthetic embedding width when the model is not recognized.",
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--prepare-embeddings", action="store_true")
    parser.add_argument("--query-limit", type=int, default=1000)
    parser.add_argument("--plot-only", action="store_true")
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
        default=24,
        help="Safety cap for number of plots emitted inside each phase branch.",
    )
    return parser.parse_args()


def _run_module(module: str, args: List[str]) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, env=_runtime_env())


def _runtime_env() -> Dict[str, str]:
    env = dict(os.environ)
    mpl_dir = Path(".matplotlib").resolve()
    cache_dir = Path(".cache").resolve()
    mpl_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(mpl_dir))
    env.setdefault("XDG_CACHE_HOME", str(cache_dir))
    return env


def main() -> None:
    args = parse_args()
    phases = args.phases
    runtime_env = _runtime_env()
    os.environ.update(runtime_env)
    from analysis.figure_generation import generate_figures

    if args.prepare_embeddings and not args.plot_only:
        _run_module(
            "data.prepare_embeddings",
            [
                "--datasets",
                *args.datasets,
                "--model",
                args.model,
                "--query-limit",
                str(args.query_limit),
            ],
        )

    if not args.plot_only:
        for phase in phases:
            module = PHASE_TO_MODULE[phase]
            out_path = PHASE_TO_OUTPUT[phase]
            _run_module(
                module,
                [
                    "--datasets",
                    *args.datasets,
                    "--model",
                    args.model,
                    *([] if args.embed_dim is None else ["--embed-dim", str(args.embed_dim)]),
                    "--runs",
                    str(args.runs),
                    "--seed",
                    str(args.seed),
                    "--out",
                    out_path,
                ],
            )

    generate_figures(
        results_dir="results",
        output_dir="paper/previous_figures",
        phases=phases,
        ks=args.ks,
        max_plots_per_phase=args.max_plots_per_phase,
    )
    print("Done. Results in results/ and figures in paper/figures/")


if __name__ == "__main__":
    main()
