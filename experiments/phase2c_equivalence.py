from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from analysis.equivalence_curves import fit_isorecall_curves, pareto_frontier
from experiments.common import (
    QUANTIZATION_BITS,
    RETENTION_P_VALUES,
    TOP_KS,
    apply_index_sample,
    apply_query_sample,
    get_slice,
    load_or_generate_embeddings,
    load_shared_eval_records_file,
    order_records_for_phase,
    parse_args,
    run_eval_multi_k,
)
from pyosq import retained_variance_fraction


def _variance_key(run: int, method: str, p: float) -> Tuple[int, str, float]:
    return (int(run), str(method), float(p))


def _augment_with_variance(
    records: List[Dict[str, Any]], datasets: List[str], args: Any
) -> None:
    """In-place: set variance_retained and corrective_scaling per (dataset, run, method, p)."""
    p_values = RETENTION_P_VALUES
    methods = ["none", "prefix", "suffix", "random", "variance"]
    by_dataset: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_dataset.setdefault(str(r["dataset"]), []).append(r)
    for dataset in datasets:
        rows = by_dataset.get(dataset, [])
        if not rows:
            continue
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
        var_by_key: Dict[Tuple[int, str, float], float] = {}
        for run in range(args.runs):
            seed = args.seed + run
            for method in methods:
                p_loop = [100] if method == "none" else p_values
                for p in p_loop:
                    c_slice, _q_slice = get_slice(
                        method, sampled_corpus, sampled_queries, p=p, seed=seed
                    )
                    if c_slice.indices is not None:
                        var_fraction = float(
                            retained_variance_fraction(sampled_corpus, c_slice.indices)
                        )
                    else:
                        var_fraction = float(p) / 100.0
                    var_by_key[_variance_key(run, method, float(p))] = var_fraction
        for r in rows:
            key = _variance_key(
                int(r["run"]),
                str(r["slicing_method"]),
                float(r["retention_pct"]),
            )
            vf = var_by_key[key]
            r["variance_retained"] = vf
            r["corrective_scaling"] = float(np.sqrt(max(vf, 1e-9)))


def main() -> None:
    args = parse_args(default_out="results/phase2c_equivalence.json")
    p_values = RETENTION_P_VALUES
    qbits = QUANTIZATION_BITS
    ks = TOP_KS
    # "none" = full-dimension baseline (p=100% only; no slicing)
    methods = ["none", "prefix", "suffix", "random", "variance"]
    records: List[Dict[str, Any]] = []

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
        records = [copy.deepcopy(r) for r in records]
        _augment_with_variance(records, args.datasets, args)
    else:
        for dataset in args.datasets:
            corpus, queries = load_or_generate_embeddings(
                dataset,
                seed=args.seed,
                model=args.model,
                embed_dim=args.embed_dim,
                gcp_bucket=args.gcp_bucket,
                gcp_prefix=args.gcp_prefix,
            )
            sampled_corpus = apply_index_sample(
                corpus, args.index_sample, seed=args.seed
            )
            sampled_queries = apply_query_sample(
                queries, args.query_sample, seed=args.seed
            )
            for run in range(args.runs):
                seed = args.seed + run
                for method in methods:
                    p_loop = [100] if method == "none" else p_values
                    for p in p_loop:
                        c_slice, q_slice = get_slice(
                            method, sampled_corpus, sampled_queries, p=p, seed=seed
                        )
                        if c_slice.indices is not None:
                            var_fraction = retained_variance_fraction(
                                sampled_corpus, c_slice.indices
                            )
                        else:
                            var_fraction = p / 100.0
                        for qb in qbits:
                            for row in run_eval_multi_k(
                                dataset=dataset,
                                corpus=sampled_corpus,
                                corpus_slice=c_slice,
                                query_slice=q_slice,
                                retention_pct=p,
                                slicing_method=method,
                                qb=qb,
                                run=run,
                                ks=ks,
                                embedding_model=args.model,
                                l2_norm=args.l2_norm,
                                hkmeans=args.hkmeans,
                            ):
                                row["variance_retained"] = var_fraction
                                row["corrective_scaling"] = np.sqrt(
                                    max(var_fraction, 1e-9)
                                )
                                records.append(row)

    curves = fit_isorecall_curves(
        records, targets=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95], k=10
    )
    frontier = pareto_frontier(
        records, x_col="memory_bits_per_vec", y_col="recall", maximize_y=True
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "records": records,
        "iso_recall_curves": curves,
        "pareto_frontier": frontier,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
