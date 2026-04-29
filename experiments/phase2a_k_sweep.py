from __future__ import annotations

from experiments.common import (
    QUANTIZATION_BITS,
    apply_index_sample,
    apply_query_sample,
    RETENTION_P_VALUES,
    TOP_KS,
    get_slice,
    load_or_generate_embeddings,
    load_shared_eval_records_file,
    order_records_for_phase,
    parse_args,
    progress_iter,
    run_eval_multi_k,
    save_json,
)


def main() -> None:
    args = parse_args(default_out="results/phase2a_k_sweep.json")
    # "none" = all dimensions (100% retention); p loop is only 100% for that baseline.
    methods = ["none", "prefix", "suffix", "random", "variance", "pca", "attribution"]
    p_values = RETENTION_P_VALUES
    qbits = QUANTIZATION_BITS
    ks = TOP_KS

    if args.shared_eval_in:
        if args.query_sample is not None or args.index_sample is not None:
            raise ValueError(
                "--query-sample / --index-sample cannot be combined with --shared-eval-in; "
                "shared records are already materialized."
            )
        all_recs = load_shared_eval_records_file(args.shared_eval_in)
        records = order_records_for_phase(
            all_recs,
            args.datasets,
            args.runs,
            methods,
            p_values,
            qbits,
            ks,
            l2_norm=args.l2_norm,
            indexing_mode=("hkmeans" if args.hkmeans else "global"),
        )
        save_json(records, args.out)
        return

    p_steps = sum(1 if m == "none" else len(p_values) for m in methods)
    total = len(args.datasets) * args.runs * p_steps * len(qbits) * len(ks)
    progress = progress_iter(total)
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
        for run in range(args.runs):
            seed = args.seed + run
            for method in methods:
                p_loop = [100] if method == "none" else p_values
                for p in p_loop:
                    corpus_slice, query_slice = get_slice(
                        method, sampled_corpus, sampled_queries, p=p, seed=seed
                    )
                    for qb in qbits:
                        rows = run_eval_multi_k(
                            dataset=dataset,
                            corpus=sampled_corpus,
                            corpus_slice=corpus_slice,
                            query_slice=query_slice,
                            retention_pct=p,
                            slicing_method=method,
                            qb=qb,
                            run=run,
                            ks=ks,
                            embedding_model=args.model,
                            l2_norm=args.l2_norm,
                            hkmeans=args.hkmeans,
                        )
                        records.extend(rows)
                        progress.update(len(rows))
    progress.close()
    save_json(records, args.out)


if __name__ == "__main__":
    main()
