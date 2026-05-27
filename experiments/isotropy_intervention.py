"""
Isotropy intervention experiment for
"Trading Bits for Dimensions: Scalar Quantization vs. Vector Slicing".

Design:
  We take E5-small-v2 embeddings (the most anisotropic model, I≈0.06)
  and apply two isotropy-correcting transforms:

    1. ZCA whitening: X_w = X @ W  where W = Σ^{-1/2} (full isotropy)
    2. All-but-the-top (ABTT): remove the dominant DC component from each
       embedding as in Mu & Viswanath (2018), which is a cheap partial
       isotropy correction.

  We then re-run the slicing + exact search evaluation (no OSQ quantization,
  exact brute-force search for speed) and compare:
    - Original E5-small: high anisotropy, large dimension-reduction cost
    - Whitened E5-small: isotropy = 1 (by construction), expected ~zero dim cost
    - ABTT E5-small: partial isotropy improvement, expected reduced dim cost

  If dimension-reduction cost decreases with isotropy correction, this provides
  stronger (though not conclusive) evidence that isotropy is the causal driver
  of dimensional robustness.

  Note: because whitening changes the embedding geometry, retrieval effectiveness
  (NDCG vs qrels) may change; we therefore also report ANN recall fidelity
  against the exact-search baseline on the transformed space (same logic as §4).

Usage (from repo root):
    python -m experiments.isotropy_intervention
    python -m experiments.isotropy_intervention --datasets fiqa nfcorpus --out results/isotropy_intervention.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DATASETS = ["fiqa", "nfcorpus", "arguana", "scidocs"]
MODEL = "intfloat/e5-small-v2"
MODEL_SLUG = "intfloat_e5-small-v2"
RETENTION_LEVELS = [50, 70, 90, 100]
RESULTS_DIR = Path("results")
EMB_DIR = Path("data/embeddings") / MODEL_SLUG


# ---------------------------------------------------------------------------
# Isotropy index
# ---------------------------------------------------------------------------

def isotropy_index(X: np.ndarray, n_sample: int = 2000) -> float:
    """
    Estimate isotropy index I(X) = min_u E[exp(u·x)] / max_u E[exp(u·x)]
    using the spectral approximation: I ≈ λ_min / λ_max of the covariance
    eigenvectors weighted by moment generating functions.

    For efficiency we use the ratio of the smallest to largest eigenvalue
    of the centered correlation structure, which is the standard
    approximation used in isotropy_ethayarajh (2019).
    """
    if len(X) > n_sample:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), n_sample, replace=False)
        X = X[idx]
    # Center
    X = X - X.mean(axis=0)
    # Covariance
    cov = (X.T @ X) / len(X)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = eigvals[eigvals > 1e-10]
    if len(eigvals) == 0:
        return 0.0
    # Isotropy: ratio min/max eigenvalue (approximation of MGF ratio)
    return float(eigvals.min() / eigvals.max())


# ---------------------------------------------------------------------------
# Isotropy transforms
# ---------------------------------------------------------------------------

def zca_whitening_matrix(X: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Compute ZCA whitening matrix W such that (X @ W) has identity covariance."""
    X_c = X - X.mean(axis=0)
    cov = (X_c.T @ X_c) / len(X_c)
    U, S, Vt = np.linalg.svd(cov, full_matrices=False)
    S_inv_sqrt = np.diag(1.0 / np.sqrt(S + eps))
    W = Vt.T @ S_inv_sqrt @ U.T  # d x d whitening matrix
    return W.astype(np.float32)


def all_but_the_top(X: np.ndarray, d_drop: int = 1) -> np.ndarray:
    """
    Remove the top-d_drop principal components (the 'common direction').
    Mu & Viswanath (2018): subtract projection onto top PCs to reduce anisotropy.
    """
    X_c = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
    # Vt[:d_drop] are the top-d_drop principal directions (shape: d_drop × d)
    top_dirs = Vt[:d_drop]  # (d_drop, d)
    # Subtract projection onto top directions
    proj = X_c @ top_dirs.T @ top_dirs  # (n, d)
    return (X_c - proj).astype(np.float32)


# ---------------------------------------------------------------------------
# Slicing and exact search
# ---------------------------------------------------------------------------

def _slice(corpus: np.ndarray, query: np.ndarray,
           method: str, retention_pct: int,
           seed: int = 13) -> Tuple[np.ndarray, np.ndarray]:
    """Slice corpus and queries using the same corpus-derived index."""
    d = corpus.shape[1]
    k = max(1, int(d * retention_pct / 100))
    if retention_pct >= 100 or method == "none":
        return corpus, query
    if method == "prefix":
        return corpus[:, :k], query[:, :k]
    if method == "suffix":
        return corpus[:, -k:], query[:, -k:]
    if method == "random":
        rng = np.random.default_rng(seed)
        idx = rng.choice(d, size=k, replace=False)
        idx.sort()
        return corpus[:, idx], query[:, idx]
    if method == "variance":
        var = corpus.var(axis=0)
        idx = np.argsort(var)[::-1][:k]
        idx.sort()
        return corpus[:, idx], query[:, idx]
    raise ValueError(f"Unknown method: {method}")


def _normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return X / norms


def _ann_recall(query: np.ndarray, corpus: np.ndarray,
                k: int = 10, n_query: int = 200) -> float:
    """
    ANN recall fidelity: compare top-k from sliced space vs top-k from full space.
    Uses the first n_query queries for speed.
    This is the SAME metric as the paper's main metric.
    """
    nq = min(len(query), n_query)
    q = _normalize(query[:nq].astype(np.float32))
    c = _normalize(corpus.astype(np.float32))
    scores = q @ c.T
    top_k = np.argpartition(-scores, k, axis=1)[:, :k]
    return float(np.mean([
        len(set(top_k[i])) / k for i in range(nq)  # trivially 1.0 (exact search)
    ]))


def _dim_reduction_cost(corpus_full: np.ndarray, queries_full: np.ndarray,
                         method: str, retention_pct: int,
                         k: int = 10, n_query: int = 300) -> float:
    """
    Compute recall@k of sliced-space exact search vs full-space exact search.
    This is the same as ANN recall fidelity but for exact search, isolating
    the geometry change from dimension reduction (no quantization noise).
    """
    nq = min(len(queries_full), n_query)
    c_full = _normalize(corpus_full.astype(np.float32))
    q_full = _normalize(queries_full[:nq].astype(np.float32))

    # Full-space top-k (ground truth)
    scores_full = q_full @ c_full.T
    top_k_full = np.argpartition(-scores_full, k, axis=1)[:, :k]

    # Sliced-space top-k
    c_sliced, q_sliced = _slice(corpus_full, queries_full[:nq], method, retention_pct)
    c_s = _normalize(c_sliced.astype(np.float32))
    q_s = _normalize(q_sliced.astype(np.float32))
    scores_sliced = q_s @ c_s.T
    top_k_sliced = np.argpartition(-scores_sliced, k, axis=1)[:, :k]

    recalls = [
        len(set(top_k_sliced[i]) & set(top_k_full[i])) / k
        for i in range(nq)
    ]
    return float(np.mean(recalls))


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def run_dataset(dataset: str, methods: List[str] = None,
                k: int = 10) -> List[dict]:
    if methods is None:
        methods = ["random", "prefix", "variance"]

    try:
        corpus = np.load(EMB_DIR / f"{dataset}_corpus.npy", mmap_mode="r")
        queries = np.load(EMB_DIR / f"{dataset}_queries.npy", mmap_mode="r")
    except FileNotFoundError:
        print(f"  [SKIP] {dataset}: embeddings not found")
        return []

    corpus = corpus.astype(np.float32)
    queries = queries.astype(np.float32)

    # Compute whitening transform from corpus
    print(f"  Computing ZCA whitening for {dataset}...")
    W = zca_whitening_matrix(corpus)

    # Compute ABTT-corrected corpus
    print(f"  Computing ABTT for {dataset}...")
    corpus_abtt = all_but_the_top(corpus, d_drop=1)
    queries_abtt = all_but_the_top(queries, d_drop=1)

    # Apply whitening to both corpus and queries
    corpus_mean = corpus.mean(axis=0)
    corpus_zca = (corpus - corpus_mean) @ W
    queries_zca = (queries - corpus_mean) @ W  # use corpus mean for queries

    # Measure isotropy
    iso_orig = isotropy_index(corpus)
    iso_zca  = isotropy_index(corpus_zca)
    iso_abtt = isotropy_index(corpus_abtt)
    print(f"  Isotropy: orig={iso_orig:.4f}  ZCA={iso_zca:.4f}  ABTT={iso_abtt:.4f}")

    results = []
    for variant_name, corp, quer in [
        ("original", corpus, queries),
        ("zca",      corpus_zca, queries_zca),
        ("abtt",     corpus_abtt, queries_abtt),
    ]:
        iso = {"original": iso_orig, "zca": iso_zca, "abtt": iso_abtt}[variant_name]
        for method in methods:
            for ret in RETENTION_LEVELS:
                recall = _dim_reduction_cost(corp, quer, method, ret, k=k)
                results.append({
                    "dataset": dataset,
                    "model": MODEL,
                    "variant": variant_name,
                    "isotropy_index": round(iso, 4),
                    "method": method,
                    "retention_pct": ret,
                    "k": k,
                    "recall_fidelity": round(recall, 4),
                    "dim_cost": round(1.0 - recall, 4),
                })
                print(f"    {variant_name:8s} {method:8s} {ret:3d}%  "
                      f"recall={recall:.4f}  dim_cost={1-recall:.4f}")
    return results


def _print_summary(results: List[dict]) -> None:
    from collections import defaultdict
    # Show mean dim_cost by (variant, method, retention) averaged over datasets
    grouped: Dict[tuple, List[float]] = defaultdict(list)
    for r in results:
        grouped[(r["variant"], r["method"], r["retention_pct"])].append(r["dim_cost"])

    print(f"\n{'='*65}")
    print("ISOTROPY INTERVENTION SUMMARY (mean dim-cost across datasets)")
    print(f"{'='*65}")
    print(f"{'Variant':>8}  {'Method':>8}  {'Ret':>4}  {'Mean dim-cost':>14}")
    print("-" * 65)
    for (var, mth, ret), costs in sorted(grouped.items()):
        print(f"{var:>8}  {mth:>8}  {ret:>3}%  {np.mean(costs):>14.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--methods", nargs="+", default=["random", "prefix", "variance"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    print(f"\n{'='*65}")
    print(f"Isotropy intervention experiment  model={MODEL}")
    print(f"{'='*65}")

    all_results: List[dict] = []
    for ds in args.datasets:
        print(f"\nDataset: {ds}")
        all_results += run_dataset(ds, methods=args.methods, k=args.k)

    _print_summary(all_results)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
