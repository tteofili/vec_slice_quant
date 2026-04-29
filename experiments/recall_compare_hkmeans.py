"""Compare ANN recall (vs brute force on the same slice) for HKMeans vs legacy OSQ."""

from __future__ import annotations

import argparse

from experiments.common import get_slice, load_or_generate_embeddings, run_eval_multi_k


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Runs run_eval twice (hkmeans on/off) on the same corpus/query slice. "
            "If --corpus-prefix is set, only the first N corpus rows are used (faster)."
        )
    )
    p.add_argument("--dataset", default="fiqa")
    p.add_argument(
        "--model",
        default="intfloat/e5-small-v2",
        help="Must match cached npy paths under data/embeddings/<slug>/.",
    )
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--qb", type=int, default=4)
    p.add_argument(
        "--corpus-prefix",
        type=int,
        default=None,
        help="If set, use corpus[:N] rows (fixes prefix of cached embedding order).",
    )
    p.add_argument("--query-prefix", type=int, default=None, help="Use queries[:N], if set.")
    p.add_argument("--ks", type=int, nargs="+", default=[10, 50, 100])
    args = p.parse_args()

    corpus, queries = load_or_generate_embeddings(args.dataset, seed=args.seed, model=args.model)
    if args.corpus_prefix is not None:
        corpus = corpus[: int(args.corpus_prefix)].astype("float32", copy=False)
    if args.query_prefix is not None:
        queries = queries[: int(args.query_prefix)].astype("float32", copy=False)

    rseed = args.seed + args.run
    corpus_slice, query_slice = get_slice(
        "none", corpus, queries, p=100.0, seed=rseed
    )

    ks = [int(k) for k in args.ks]
    hdr = (
        f"dataset={args.dataset} model={args.model} "
        f"corpus={corpus_slice.vectors.shape[0]} queries={query_slice.vectors.shape[0]} dims={corpus_slice.vectors.shape[1]} "
        f"qb={args.qb} ks={ks}"
    )
    print(hdr)

    for hk in (True, False):
        rows = run_eval_multi_k(
            dataset=args.dataset,
            corpus=corpus,
            corpus_slice=corpus_slice,
            query_slice=query_slice,
            retention_pct=100.0,
            slicing_method="none",
            qb=int(args.qb),
            run=int(args.run),
            ks=ks,
            embedding_model=args.model,
            l2_norm=True,
            hkmeans=hk,
        )
        tag = "hkmeans_residual_osq" if hk else "legacy_global_osq"
        print(f"\n=== {tag} ===")
        for r in sorted(rows, key=lambda x: int(x["k"])):
            print(
                f"  k={int(r['k']):>3}  recall_ann_fidelity={float(r['recall_ann_fidelity']):.6f}  "
                f"qps={float(r['qps']):.2f}"
            )


if __name__ == "__main__":
    main()
