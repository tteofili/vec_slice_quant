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
    args = parse_args(default_out="results/phase2a_k_sweep.json")
    # "none" = all dimensions (100% retention); p loop is only 100% for that baseline.
    methods = ["none", "prefix", "suffix", "random", "variance", "pca", "attribution"]
    p_values = RETENTION_P_VALUES
    qbits = QUANTIZATION_BITS
    ks = TOP_KS

    p_steps = sum(1 if m == "none" else len(p_values) for m in methods)
    total = len(args.datasets) * args.runs * p_steps * len(qbits) * len(ks)
    progress = progress_iter(total)
    records = []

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
