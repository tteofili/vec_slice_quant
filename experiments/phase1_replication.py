from __future__ import annotations

from experiments.common import (
    QUANTIZATION_BITS,
    RETENTION_P_VALUES,
    TOP_KS,
    get_slice,
    load_or_generate_embeddings,
    parse_args,
    progress_iter,
    run_eval,
    save_json,
)


def main() -> None:
    args = parse_args(default_out="results/phase1_replication.json")
    methods = ["none", "prefix", "suffix", "random"]
    p_values = RETENTION_P_VALUES
    qbits = QUANTIZATION_BITS
    ks = TOP_KS

    records = []
    total_p_loops = (len(methods) - 1) * len(p_values) + 1
    total = len(args.datasets) * args.runs * total_p_loops * len(qbits) * len(ks)
    progress = progress_iter(total)

    for dataset in args.datasets:
        corpus, queries = load_or_generate_embeddings(
            dataset, seed=args.seed, model=args.model, embed_dim=args.embed_dim
        )
        for run in range(args.runs):
            seed = args.seed + run
            for method in methods:
                p_loop = [100] if method == "none" else p_values
                for p in p_loop:
                    corpus_slice, query_slice = get_slice(method, corpus, queries, p=p, seed=seed)
                    for qb in qbits:
                        for k in ks:
                            records.append(
                                run_eval(
                                    dataset=dataset,
                                    corpus=corpus,
                                    queries=queries,
                                    corpus_slice=corpus_slice,
                                    query_slice=query_slice,
                                    retention_pct=p,
                                    slicing_method=method,
                                    qb=qb,
                                    run=run,
                                    k=k,
                                )
                            )
                            progress.update(1)
    progress.close()
    save_json(records, args.out)


if __name__ == "__main__":
    main()
