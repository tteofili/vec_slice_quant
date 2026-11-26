"""
analysis/multi_quantizer_bootstrap.py
=====================================
Query-level bootstrap CIs for the matched-memory comparison

    delta = metric(sliced, 2b-per-dim-class)  -  metric(full dims, b)

computed from the saved top-k id arrays.  For each (dataset, model, quantizer,
slicing method) the two matched pairs at 50% retention are
(bits b @100%  vs  2b @50%) for b in {1, 2}; per-query differences are
bootstrapped (resampling queries, 2000 draws) and pooled over datasets by
concatenating the per-query differences.

Metrics: full-space recall@10, slice-space recall@10 (the main paper's metric),
NDCG@10 vs qrels.

Usage:  python -m analysis.multi_quantizer_bootstrap --quantizers OSQ RotSQ
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.multi_quantizer_ndcg import _graded_qrels
from experiments.common import load_or_generate_embeddings
from experiments.multi_quantizer_eval import (
    MODEL_FULL_NAME, _apply_slice, _exact_topk, _normalise,
)


def per_query_ndcg(topk, dataset, k=10):
    corpus_ids, qids, qrels = _graded_qrels(dataset)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    out = np.full(topk.shape[0], np.nan)
    for i in range(topk.shape[0]):
        rel = qrels[qids[i]]
        gains = np.array([max(rel.get(corpus_ids[j], 0), 0) for j in topk[i, :k]], float)
        ideal = np.sort(np.array([v for v in rel.values() if v > 0], float))[::-1][:k]
        idcg = float((ideal * disc[:len(ideal)]).sum())
        if idcg > 0:
            out[i] = float((gains * disc).sum()) / idcg
    return out


def per_query_recall(topk, gt, k=10):
    return np.array([len(set(topk[i, :k]) & set(gt[i, :k])) / k for i in range(len(topk))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="results/multi_quantizer_eval_v3.json")
    ap.add_argument("--topk-dir", default="results/multi_quantizer_topk")
    ap.add_argument("--models", nargs="+", default=["e5", "nomic", "jina"])
    ap.add_argument("--datasets", nargs="+", default=["nfcorpus", "fiqa"])
    ap.add_argument("--quantizers", nargs="+", default=["OSQ", "RotSQ", "RaBitQ", "SQ"])
    ap.add_argument("--method", default="random")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--n-query", type=int, default=300)
    a = ap.parse_args()
    recs = json.loads(Path(a.records).read_text())
    cfg = {(r["dataset"], r["model_key"], r["quantizer"], r["slicing_method"], r["retention_pct"],
            r["grid_idx"]): r for r in recs}
    rng = np.random.default_rng(0)
    print(f"{'model':6s} {'quant':7s} metric          mean delta   95% CI (query bootstrap)   pairs pooled over {a.datasets}")
    for mk in a.models:
        pooled = {q: {"recall@10": [], "recall_slice@10": [], "ndcg@10": []} for q in a.quantizers}
        for ds in a.datasets:
            try:
                corpus, queries = load_or_generate_embeddings(ds, 13, MODEL_FULL_NAME[mk])
            except FileNotFoundError:
                continue
            corpus, queries = corpus.astype(np.float32), queries[:a.n_query].astype(np.float32)
            gt_full = _exact_topk(_normalise(queries), _normalise(corpus), 10)
            c50, q50 = _apply_slice(corpus, queries, a.method, 50, seed=13)
            gt_50 = _exact_topk(_normalise(q50), _normalise(c50), 10)

            def load(q, idx, method, ret):
                return np.load(Path(a.topk_dir) / f"{ds}__{mk}__{q}{idx}__{method}__{ret}.npy")
            for q in a.quantizers:
                for b_idx in (0, 1):                      # (1b@100 vs 2b@50), (2b@100 vs 4b@50)
                    try:
                        full = load(q, b_idx, "none", 100)
                        sl = load(q, b_idx + 1, a.method, 50)
                    except FileNotFoundError:
                        continue
                    pooled[q]["recall@10"].append(per_query_recall(sl, gt_full) - per_query_recall(full, gt_full))
                    pooled[q]["recall_slice@10"].append(per_query_recall(sl, gt_50) - per_query_recall(full, gt_full))
                    d_nd = per_query_ndcg(sl, ds) - per_query_ndcg(full, ds)
                    pooled[q]["ndcg@10"].append(d_nd[~np.isnan(d_nd)])
        for q in a.quantizers:
            for m, chunks in pooled[q].items():
                if not chunks:
                    continue
                x = np.concatenate(chunks)
                means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(a.draws)])
                lo, hi = np.percentile(means, [2.5, 97.5])
                print(f"{mk:6s} {q:7s} {m:15s} {x.mean():+8.3f}   [{lo:+.3f}, {hi:+.3f}]   n={len(x)}")


if __name__ == "__main__":
    main()
