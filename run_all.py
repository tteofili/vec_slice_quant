from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List
from analysis.figure_generation import generate_figures
from experiments.common import resolve_model_output_path

EXPERIMENT_TO_MODULE = {
    "replication_baselines": "experiments.baseline_replication",
    "method_sweep_multi_k": "experiments.ksweep",
    "isotropy_diagnostics": "experiments.isotropy_analysis",
    "equivalence_curves": "experiments.equivalence_surface",
    "principled_method_comparison": "experiments.method_comparison",
}

# Legacy phase aliases kept for backward-compat CLI usage
EXPERIMENT_ALIASES = {
    "phase1": "replication_baselines",
    "phase2a": "method_sweep_multi_k",
    "phase2b": "isotropy_diagnostics",
    "phase2c": "equivalence_curves",
    "phase2d": "principled_method_comparison",
}

EXPERIMENT_TO_OUTPUT = {
    "replication_baselines": "results/baseline_replication.json",
    "method_sweep_multi_k": "results/ksweep.json",
    "isotropy_diagnostics": "results/isotropy.json",
    "equivalence_curves": "results/equivalence.json",
    "principled_method_comparison": "results/method_comparison.json",
}

EXPERIMENTS_USING_SHARED_EVAL = frozenset(
    {
        "replication_baselines",
        "method_sweep_multi_k",
        "equivalence_curves",
        "principled_method_comparison",
    }
)
DEFAULT_SHARED_EVAL_PATH = "results/shared_eval_records.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all vec_slice_quant experiments and plot summaries.")
    supported = list(EXPERIMENT_TO_MODULE)
    alias_supported = list(EXPERIMENT_ALIASES)
    parser.add_argument(
        "--phases",
        nargs="+",
        default=list(supported),
        choices=[*supported, *alias_supported],
        help="Experiments to run (descriptive names preferred; phase* aliases are accepted for compatibility).",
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
    parser.add_argument(
        "--query-sample",
        default=None,
        help=(
            "Query sampling control: float in (0,1] keeps that fraction of queries; "
            "integer > 1 keeps exactly that many queries."
        ),
    )
    parser.add_argument(
        "--index-sample",
        default=None,
        help=(
            "Corpus (index) sampling control: float in (0,1] keeps that fraction of corpus rows; "
            "integer > 1 keeps exactly that many corpus rows."
        ),
    )
    parser.add_argument(
        "--gcp-bucket",
        default=None,
        help="Optional GCS bucket (name or gs://bucket) to fetch missing embeddings before synthetic fallback.",
    )
    parser.add_argument(
        "--gcp-prefix",
        default="",
        help="Optional object prefix inside --gcp-bucket (model slug is appended automatically).",
    )
    parser.add_argument("--prepare-embeddings", action="store_true")
    parser.add_argument("--query-limit", type=int, default=1000)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument(
        "--no-shared-eval",
        action="store_true",
        help="Do not precompute or reuse the shared eval JSON; each eval phase re-runs run_eval (legacy behavior).",
    )
    parser.add_argument(
        "--force-shared-refresh",
        action="store_true",
        help="Recompute the shared eval artifact even if an on-disk file matches the current config.",
    )
    parser.add_argument(
        "--shared-eval-out",
        default=DEFAULT_SHARED_EVAL_PATH,
        help="Path for the canonical shared eval JSON used by eval phases (unless --no-shared-eval).",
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
        default=24,
        help="Safety cap for number of plots emitted inside each phase branch.",
    )
    return parser.parse_args()


def _normalize_experiment_name(name: str) -> str:
    return EXPERIMENT_ALIASES.get(name, name)


def _normalize_experiments(names: List[str]) -> List[str]:
    out: List[str] = []
    for n in names:
        normalized = _normalize_experiment_name(n)
        if normalized not in out:
            out.append(normalized)
    return out


def _run_module(module: str, args: List[str]) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print(f"[run_all] starting: {' '.join(cmd)}")
    start = time.perf_counter()
    subprocess.run(cmd, check=True, env=_runtime_env())
    elapsed = time.perf_counter() - start
    print(f"[run_all] completed: {module} elapsed_s={elapsed:.2f}")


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
    phases = _normalize_experiments(args.phases)
    print(
        "[run_all] config "
        f"phases={phases} datasets={list(args.datasets)} model={args.model} "
        f"runs={args.runs} seed={args.seed} plot_only={args.plot_only} "
        f"shared_eval_disabled={args.no_shared_eval}"
    )
    runtime_env = _runtime_env()
    os.environ.update(runtime_env)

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
        eval_phases = [p for p in phases if p in EXPERIMENTS_USING_SHARED_EVAL]
        shared_eval_out = resolve_model_output_path(
            args.shared_eval_out,
            args.model,
            default_out=DEFAULT_SHARED_EVAL_PATH,
        )
        if eval_phases and not args.no_shared_eval:
            from experiments.common import (
                parse_index_sample_spec,
                parse_query_sample_spec,
                run_shared_eval_build,
            )

            print(
                "[run_all] shared eval build "
                f"out={shared_eval_out} force_refresh={args.force_shared_refresh}"
            )
            run_shared_eval_build(
                datasets=list(args.datasets),
                model=args.model,
                embed_dim=args.embed_dim,
                runs=args.runs,
                seed=args.seed,
                gcp_bucket=args.gcp_bucket,
                gcp_prefix=args.gcp_prefix,
                out_path=shared_eval_out,
                force_refresh=args.force_shared_refresh,
                query_sample=parse_query_sample_spec(args.query_sample),
                index_sample=parse_index_sample_spec(args.index_sample),
            )
            print(f"[run_all] shared eval ready: {shared_eval_out}")

        for phase in phases:
            module = EXPERIMENT_TO_MODULE[phase]
            out_path = resolve_model_output_path(
                EXPERIMENT_TO_OUTPUT[phase],
                args.model,
                default_out=EXPERIMENT_TO_OUTPUT[phase],
            )
            shared_args: List[str] = []
            if phase in EXPERIMENTS_USING_SHARED_EVAL and not args.no_shared_eval:
                shared_args = ["--shared-eval-in", shared_eval_out]
            print(
                "[run_all] phase start "
                f"phase={phase} module={module} out={out_path} shared_eval={bool(shared_args)}"
            )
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
                    *(["--gcp-bucket", args.gcp_bucket] if args.gcp_bucket else []),
                    *(["--gcp-prefix", args.gcp_prefix] if args.gcp_prefix else []),
                    "--out",
                    out_path,
                    *(
                        ["--query-sample", str(args.query_sample)]
                        if args.query_sample and args.no_shared_eval
                        else []
                    ),
                    *(
                        ["--index-sample", str(args.index_sample)]
                        if args.index_sample and args.no_shared_eval
                        else []
                    ),
                    *shared_args,
                ],
            )
            print(f"[run_all] phase done phase={phase} out={out_path}")

    generate_figures(
        results_dir="results",
        output_dir="paper/figures",
        phases=phases,
        model=args.model,
        ks=args.ks,
        max_plots_per_phase=args.max_plots_per_phase,
    )
    print("[run_all] figures generated output_dir=paper/figures")
    print("Done. Results in results/ and figures in paper/figures/")


if __name__ == "__main__":
    main()
