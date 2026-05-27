"""
RaBitQ vs OSQ-1bit recall comparison for
"Trading Bits for Dimensions: Scalar Quantization vs. Vector Slicing".

Compares two 1-bit asymmetric inner-product quantizers at varying retention
levels across all datasets and embedding models:

  - OSQ 1-bit  : Apache Lucene's OptimizedScalarQuantizer at 1 bit
                 (anisotropic interval optimisation, scalar quantization)
  - RaBitQ     : sign-based asymmetric 1-bit estimator (Gao & Long, SIGMOD 2024)
                 est(q·v) = (||v||_1 / d) * (q · sign(v))

Both methods use exact brute-force search (no HNSW graph), so the only
variable is quantization quality.  The metric is ANN recall fidelity:
the fraction of the exact float32 top-k neighbours that are returned
by each quantizer.

Usage (from repo root):
    python -m experiments.rabitq_comparison
    python -m experiments.rabitq_comparison --models e5 nomic --out results/rabitq_comparison.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pyrabitq import encode_corpus as rabitq_encode, search as rabitq_search
from pyosq import Similarity, build_osq_index, osq_search

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATASETS = ["fiqa", "nfcorpus", "arguana", "scidocs", "trec-covid", "quora"]
RETENTION_LEVELS = [50, 70, 90, 100]
K = 10
N_QUERY = 300  # cap queries per dataset for speed (exact search is O(nq × n))

MODEL_SLUG: Dict[str, str] = {
    "e5":    "intfloat_e5-small-v2",
    "gte":   "Alibaba-NLP_gte-base-en-v1.5",
    "jina":  "jinaai_jina-embeddings-v3",
    "nomic": "nomic-ai_nomic-embed-text-v1.5",
}
MODEL_FULL_NAME: Dict[str, str] = {
    "e5":    "intfloat/e5-small-v2",
    "gte":   "Alibaba-NLP/gte-base-en-v1.5",
    "jina":  "jinaai/jina-embeddings-v3",
    "nomic": "nomic-ai/nomic-embed-text-v1.5",
}
EMB_BASE = Path("data/embeddings")
RESULTS_DIR = Path("results")


# ---------------------------------------------------------------------------
# Slicing helpers (same logic as isotropy_intervention.py)
# ---------------------------------------------------------------------------

def _slice(corpus: np.ndarray, queries: np.ndarray,
           method: str, retention_pct: int,
           seed: int = 13) -> Tuple[np.ndarray, np.ndarray]:
    """Return (corpus_sliced, queries_sliced) using corpus-derived indices."""
    d = corpus.shape[1]
    k = max(1, int(d * retention_pct / 100))
    if retention_pct >= 100 or method == "none":
        return corpus, queries
    if method == "random":
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(d, size=k, replace=False))
    elif method == "variance":
        idx = np.sort(np.argsort(corpus.var(axis=0))[::-1][:k])
    elif method == "prefix":
        idx = np.arange(k)
    else:
        raise ValueError(f"Unknown slicing method: {method}")
    return corpus[:, idx], queries[:, idx]


def _normalise(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (X / norms).astype(np.float32)


# ---------------------------------------------------------------------------
# Exact float32 top-k ground truth
# ---------------------------------------------------------------------------

def _exact_topk(queries: np.ndarray, corpus: np.ndarray, k: int) -> np.ndarray:
    """Returns (nq, k) int64 indices (descending score order)."""
    scores = queries @ corpus.T   # (nq, n)
    top_k = np.argpartition(-scores, k, axis=1)[:, :k]
    for i in range(len(queries)):
        top_k[i] = top_k[i][np.argsort(-scores[i, top_k[i]])]
    return top_k.astype(np.int64)


def _recall(retrieved: np.ndarray, ground_truth: np.ndarray) -> float:
    nq = len(retrieved)
    k = retrieved.shape[1]
    return float(np.mean([
        len(set(retrieved[i].tolist()) & set(ground_truth[i].tolist())) / k
        for i in range(nq)
    ]))


# ---------------------------------------------------------------------------
# OSQ 1-bit recall
# ---------------------------------------------------------------------------

def _osq_recall(corpus: np.ndarray, queries: np.ndarray,
                ground_truth: np.ndarray, k: int) -> float:
    """
    Score corpus with OSQ at 1 bit, brute-force rescore and compute recall.

    OSQ 1-bit uses an asymmetric scheme: document vectors are quantized to
    1 bit; the query is also quantized at search time to the same bit depth.
    Uses the python port's public API: build_osq_index + osq_search.
    """
    try:
        quantized_corpus, corpus_results, centroid = build_osq_index(
            corpus, bits=1, similarity=Similarity.DOT_PRODUCT
        )
        nq = len(queries)
        top_k_osq = np.empty((nq, k), dtype=np.int64)
        for qi in range(nq):
            hits = osq_search(
                queries[qi], quantized_corpus, corpus_results,
                centroid, bits=1,
                similarity=Similarity.DOT_PRODUCT,
                top_k=k,
            )
            top_k_osq[qi] = [idx for idx, _score in hits]
        return _recall(top_k_osq, ground_truth)
    except Exception as exc:
        print(f"    [OSQ-1bit error] {exc}")
        return float("nan")


# ---------------------------------------------------------------------------
# RaBitQ recall
# ---------------------------------------------------------------------------

def _rabitq_recall(corpus: np.ndarray, queries: np.ndarray,
                   ground_truth: np.ndarray, k: int) -> float:
    signs, corrections = rabitq_encode(corpus)
    top_k_rbq = rabitq_search(queries, signs, corrections, k=k)
    return _recall(top_k_rbq, ground_truth)


# ---------------------------------------------------------------------------
# Per-dataset evaluation loop
# ---------------------------------------------------------------------------

def run_dataset(dataset: str, model_key: str,
                methods: List[str],
                k: int = K,
                n_query: int = N_QUERY) -> List[dict]:
    slug = MODEL_SLUG[model_key]
    emb_dir = EMB_BASE / slug
    corpus_path = emb_dir / f"{dataset}_corpus.npy"
    queries_path = emb_dir / f"{dataset}_queries.npy"

    if not corpus_path.exists() or not queries_path.exists():
        print(f"  [SKIP] {dataset}/{slug}: embeddings not found")
        return []

    corpus = np.load(corpus_path, mmap_mode="r").astype(np.float32)
    queries = np.load(queries_path, mmap_mode="r").astype(np.float32)

    nq = min(len(queries), n_query)
    queries = queries[:nq]

    results = []
    for method in methods:
        for ret in RETENTION_LEVELS:
            c_sliced, q_sliced = _slice(corpus, queries, method, ret)
            c_norm = _normalise(c_sliced)
            q_norm = _normalise(q_sliced)

            # Ground truth: exact float32 on sliced+normalised space
            gt = _exact_topk(q_norm, c_norm, k=k)

            # OSQ 1-bit
            osq_rec = _osq_recall(c_norm, q_norm, gt, k=k)
            # RaBitQ
            rbq_rec = _rabitq_recall(c_norm, q_norm, gt, k=k)

            print(f"    {method:8s} {ret:3d}%  "
                  f"OSQ-1bit={osq_rec:.4f}  RaBitQ={rbq_rec:.4f}  "
                  f"Δ={rbq_rec - osq_rec:+.4f}")

            results.append({
                "dataset": dataset,
                "model": MODEL_FULL_NAME[model_key],
                "model_key": model_key,
                "method": method,
                "retention_pct": ret,
                "k": k,
                "osq_1bit_recall": round(osq_rec, 4) if not _isnan(osq_rec) else None,
                "rabitq_recall":   round(rbq_rec, 4),
                "delta":           round(rbq_rec - osq_rec, 4) if not _isnan(osq_rec) else None,
            })
    return results


def _isnan(x: float) -> bool:
    import math
    return math.isnan(x)


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def _print_summary(results: List[dict]) -> None:
    from collections import defaultdict
    grouped: Dict[tuple, List[dict]] = defaultdict(list)
    for r in results:
        grouped[(r["method"], r["retention_pct"])].append(r)

    print(f"\n{'='*70}")
    print("RABITQ vs OSQ-1BIT SUMMARY (mean recall across datasets & models)")
    print(f"{'='*70}")
    print(f"{'Method':>10}  {'Ret':>4}  {'OSQ-1bit':>9}  {'RaBitQ':>8}  {'Δ (RaBitQ-OSQ)':>15}")
    print("-" * 70)
    for (method, ret), recs in sorted(grouped.items()):
        osq_vals = [r["osq_1bit_recall"] for r in recs if r["osq_1bit_recall"] is not None]
        rbq_vals = [r["rabitq_recall"] for r in recs]
        osq_mean = float(np.mean(osq_vals)) if osq_vals else float("nan")
        rbq_mean = float(np.mean(rbq_vals)) if rbq_vals else float("nan")
        delta = rbq_mean - osq_mean if not (_isnan(osq_mean) or _isnan(rbq_mean)) else float("nan")
        d_str = f"{delta:+.4f}" if not _isnan(delta) else "   n/a"
        print(f"{method:>10}  {ret:>3}%  {osq_mean:>9.4f}  {rbq_mean:>8.4f}  {d_str:>15}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare RaBitQ vs OSQ-1bit across datasets/models."
    )
    parser.add_argument(
        "--models", nargs="+", default=["e5", "gte", "jina"],
        choices=list(MODEL_SLUG),
        help="Model keys to evaluate (default: e5 gte jina)."
    )
    parser.add_argument(
        "--datasets", nargs="+", default=DATASETS,
        help="BEIR dataset names to include."
    )
    parser.add_argument(
        "--methods", nargs="+", default=["random", "variance", "prefix"],
        help="Slicing methods (default: random variance prefix)."
    )
    parser.add_argument("--k",       type=int, default=K)
    parser.add_argument("--n-query", type=int, default=N_QUERY)
    parser.add_argument("--out",     default=None)
    args = parser.parse_args()

    print(f"\n{'='*70}")
    print(f"RaBitQ vs OSQ-1bit comparison  k={args.k}")
    print(f"Models: {args.models}")
    print(f"Datasets: {args.datasets}")
    print(f"{'='*70}")

    all_results: List[dict] = []
    for model_key in args.models:
        print(f"\n--- Model: {MODEL_FULL_NAME[model_key]} ---")
        for dataset in args.datasets:
            print(f"\n  Dataset: {dataset}")
            all_results += run_dataset(
                dataset, model_key,
                methods=args.methods,
                k=args.k,
                n_query=args.n_query,
            )

    _print_summary(all_results)

    out_path = Path(args.out) if args.out else (
        RESULTS_DIR / f"rabitq_comparison_{'_'.join(args.models)}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
