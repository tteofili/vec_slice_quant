from __future__ import annotations

import json
from pathlib import Path

from analysis.isotropy import isotropy_index, per_dim_variance, random_dot_variance
from experiments.common import (
    RETENTION_P_VALUES,
    apply_index_sample,
    apply_query_sample,
    get_slice,
    load_or_generate_embeddings,
    parse_args,
)


def main() -> None:
    args = parse_args(default_out="results/phase2b_isotropy.json")
    methods = ["none", "prefix", "suffix", "random", "variance", "pca", "attribution"]
    p_values = RETENTION_P_VALUES
    records = []

    for dataset in args.datasets:
        corpus, queries = load_or_generate_embeddings(
            dataset,
            seed=args.seed,
            model=args.model,
            embed_dim=args.embed_dim,
            gcp_bucket=args.gcp_bucket,
            gcp_prefix=args.gcp_prefix,
        )
        sampled_corpus = apply_index_sample(corpus, args.index_sample, seed=args.seed)
        sampled_queries = apply_query_sample(queries, args.query_sample, seed=args.seed)
        full_iso = isotropy_index(sampled_corpus)
        full_dot_var = random_dot_variance(
            sampled_corpus, n_pairs=50_000, seed=args.seed
        )
        variance_profile = per_dim_variance(sampled_corpus).tolist()

        records.append(
            {
                "dataset": dataset,
                "slicing_method": "none",
                "retention_pct": 100,
                "embedding_model": args.model,
                "isotropy_index": full_iso,
                "dot_product_variance": full_dot_var,
                "variance_profile": variance_profile,
            }
        )
        for run in range(args.runs):
            seed = args.seed + run
            for method in methods:
                if method == "none":
                    continue
                for p in p_values:
                    if p == 100 and method != "none":
                        continue
                    c_slice, _ = get_slice(
                        method, sampled_corpus, sampled_queries, p=p, seed=seed
                    )
                    records.append(
                        {
                            "dataset": dataset,
                            "run": run,
                            "slicing_method": method,
                            "retention_pct": p,
                            "embedding_model": args.model,
                            "isotropy_index": isotropy_index(c_slice.vectors),
                            "dot_product_variance": random_dot_variance(
                                c_slice.vectors, n_pairs=20_000, seed=seed
                            ),
                        }
                    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
