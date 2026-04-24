from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.equivalence_curves import fit_isorecall_curves, pareto_frontier
from experiments.common import (
    QUANTIZATION_BITS,
    RETENTION_P_VALUES,
    TOP_KS,
    get_slice,
    load_or_generate_embeddings,
    parse_args,
    run_eval,
)
from pyosq import retained_variance_fraction


def main() -> None:
    args = parse_args(default_out="results/phase2c_equivalence.json")
    p_values = RETENTION_P_VALUES
    qbits = QUANTIZATION_BITS
    ks = TOP_KS
    # "none" = full-dimension baseline (p=100% only; no slicing)
    methods = ["none", "prefix", "suffix", "random", "variance"]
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
                    c_slice, q_slice = get_slice(method, corpus, queries, p=p, seed=seed)
                    if c_slice.indices is not None:
                        var_fraction = retained_variance_fraction(corpus, c_slice.indices)
                    else:
                        var_fraction = p / 100.0
                    for qb in qbits:
                        for k in ks:
                            row = run_eval(
                                dataset=dataset,
                                corpus=corpus,
                                queries=queries,
                                corpus_slice=c_slice,
                                query_slice=q_slice,
                                retention_pct=p,
                                slicing_method=method,
                                qb=qb,
                                run=run,
                                k=k,
                            )
                            row["variance_retained"] = var_fraction
                            row["corrective_scaling"] = np.sqrt(max(var_fraction, 1e-9))
                            records.append(row)

    curves = fit_isorecall_curves(records, targets=[0.7, 0.8, 0.9], k=10)
    frontier = pareto_frontier(records, x_col="memory_bits_per_vec", y_col="recall", maximize_y=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"records": records, "iso_recall_curves": curves, "pareto_frontier": frontier}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
