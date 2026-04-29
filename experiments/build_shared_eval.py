"""Build the canonical shared eval artifact (union grid) used by phase1/2a/2c/2d."""

from __future__ import annotations

import argparse
import sys

from experiments.common import (
    parse_index_sample_spec,
    parse_query_sample_spec,
    resolve_model_output_path,
    run_shared_eval_build,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the full shared eval grid once and write results/shared_eval_records.json")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["fiqa", "trec-covid", "quora", "nfcorpus", "arguana", "scidocs"],
    )
    p.add_argument(
        "--model",
        default="jinaai/jina-embeddings-v3",
        help="HF/SentenceTransformers model id for embeddings.",
    )
    p.add_argument("--embed-dim", type=int, default=None)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument(
        "--query-sample",
        default=None,
        help=(
            "Query sampling control: float in (0,1] keeps that fraction of queries; "
            "integer > 1 keeps exactly that many queries."
        ),
    )
    p.add_argument(
        "--index-sample",
        default=None,
        help=(
            "Corpus (index) sampling control: float in (0,1] keeps that fraction of corpus rows; "
            "integer > 1 keeps exactly that many corpus rows."
        ),
    )
    p.add_argument(
        "--gcp-bucket",
        default=None,
        help="Optional GCS bucket (name or gs://bucket) to fetch missing embeddings before synthetic fallback.",
    )
    p.add_argument(
        "--gcp-prefix",
        default="",
        help="Optional object prefix inside --gcp-bucket (model slug is appended automatically).",
    )
    p.add_argument("--out", default="results/shared_eval_records.json")
    p.add_argument(
        "--force-refresh",
        action="store_true",
        help="Recompute even if an existing file has a matching config.",
    )
    p.add_argument(
        "--l2-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "L2-normalize vectors in run_eval (default: on; use --no-l2-norm to disable)."
        ),
    )
    p.add_argument(
        "--hkmeans",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Hierarchical k-means residual OSQ index (default: on; --no-hkmeans for legacy global OSQ)."
        ),
    )
    p.add_argument(
        "--hk-target-size",
        type=int,
        default=384,
        help="Target leaf cluster size for hierarchical k-means.",
    )
    p.add_argument(
        "--hk-query-clusters",
        type=int,
        default=16,
        help="Number of query-side centroids (k-means on doc cluster centers).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.query_sample = parse_query_sample_spec(args.query_sample)
    args.index_sample = parse_index_sample_spec(args.index_sample)
    args.out = resolve_model_output_path(
        args.out,
        args.model,
        default_out="results/shared_eval_records.json",
    )
    run_shared_eval_build(
        datasets=list(args.datasets),
        model=args.model,
        embed_dim=args.embed_dim,
        runs=args.runs,
        seed=args.seed,
        gcp_bucket=args.gcp_bucket,
        gcp_prefix=args.gcp_prefix,
        l2_norm=args.l2_norm,
        out_path=args.out,
        force_refresh=args.force_refresh,
        hkmeans=args.hkmeans,
        hk_target_size=args.hk_target_size,
        hk_query_clusters=args.hk_query_clusters,
        query_sample=args.query_sample,
        index_sample=args.index_sample,
    )


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
