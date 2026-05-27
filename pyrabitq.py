"""
RaBitQ: 1-bit asymmetric inner-product quantizer.

Reference:
    Gao, J. & Long, C. (2024). RaBitQ: Quantizing High-Dimensional Vectors with
    a Theoretical Error Bound for Approximate Nearest Neighbor Search.
    Proceedings of SIGMOD 2024.

Core formula (for L2-normalised document vectors):

    enc(v) = sign(v)  ∈ {-1, +1}^d       -- 1 bit per dimension
    c(v)   = ||v||_1 / d                  -- per-vector scalar correction

    est(q · v) ≈ c(v) · (q · enc(v))

The query q is kept at full precision (float32); only documents are binarised.
This is the same asymmetric scheme adopted in the SIGMOD paper (Section 3.2).

Implementation notes:
  - `encode_corpus(X)` expects *normalised* float32 vectors (shape n × d).
    It returns `(signs, corrections)` where:
      signs       : int8 array (n × d), values ±1
      corrections : float32 array (n,),  = ||v||_1 / d
  - `search(queries, signs, corrections, k)` performs brute-force asymmetric
    dot-product scoring and returns the top-k corpus indices per query.
  - `ann_recall_vs_exact(queries, X, k, n_query)` is a convenience wrapper
    that first runs exact float32 search to establish ground truth, then runs
    RaBitQ search, and returns mean recall@k — the same metric used in the
    paper's main experiments.

Memory layout:
  - signs is stored as int8 (not packed uint8) for portability and simplicity.
    For large-scale deployments one would pack into ceil(d/8) bytes, but for
    our eval loop float32 matmul is faster than manual bit unpacking on CPU.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode_corpus(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode a corpus of L2-normalised float32 vectors into 1-bit RaBitQ format.

    Parameters
    ----------
    X : np.ndarray, shape (n, d), dtype float32
        Normalised document vectors.

    Returns
    -------
    signs : np.ndarray, shape (n, d), dtype float32
        ±1 sign vectors (stored as float32 for fast matmul with query).
    corrections : np.ndarray, shape (n,), dtype float32
        Per-document scalar correction factor c(v) = ||v||_1 / d.
    """
    X = X.astype(np.float32)
    signs = np.where(X >= 0, 1.0, -1.0).astype(np.float32)
    corrections = np.abs(X).sum(axis=1) / X.shape[1]   # (n,)
    return signs, corrections.astype(np.float32)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search(
    queries: np.ndarray,
    signs: np.ndarray,
    corrections: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """
    Asymmetric inner-product search: full-precision query, 1-bit document.

    Score formula: est(q · v_i) = corrections[i] * (signs[i] · q)

    Parameters
    ----------
    queries : np.ndarray, shape (nq, d), dtype float32
    signs   : np.ndarray, shape (n, d),  dtype float32  (±1)
    corrections : np.ndarray, shape (n,), dtype float32
    k : int

    Returns
    -------
    top_k_indices : np.ndarray, shape (nq, k), dtype int64
        Row i contains the corpus indices of the k highest-scoring documents
        for query i, in descending score order.
    """
    queries = queries.astype(np.float32)
    # raw_scores[q, i] = signs[i] · queries[q] = queries @ signs.T  → (nq, n)
    raw_scores = queries @ signs.T                      # (nq, n)
    # est_scores[q, i] = corrections[i] * raw_scores[q, i]
    est_scores = raw_scores * corrections[np.newaxis, :]  # broadcast (nq, n)

    nq = len(queries)
    top_k = np.empty((nq, k), dtype=np.int64)
    for qi in range(nq):
        idx = np.argpartition(-est_scores[qi], k)[:k]
        idx = idx[np.argsort(-est_scores[qi, idx])]
        top_k[qi] = idx
    return top_k


# ---------------------------------------------------------------------------
# Recall evaluation helper
# ---------------------------------------------------------------------------

def _normalise(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms


def ann_recall_vs_exact(
    queries: np.ndarray,
    corpus: np.ndarray,
    k: int = 10,
    n_query: int = 300,
) -> float:
    """
    ANN recall fidelity of RaBitQ vs brute-force float32 search.

    Steps:
      1. Normalise corpus and queries (both to unit L2).
      2. Compute exact top-k ground truth with float32 dot products.
      3. Encode corpus with RaBitQ.
      4. Retrieve top-k with RaBitQ asymmetric scores.
      5. Return mean per-query recall@k.

    Parameters
    ----------
    queries : (nq, d) float32 — may be un-normalised
    corpus  : (n, d)  float32 — may be un-normalised
    k       : number of neighbours
    n_query : cap on number of queries evaluated (for speed)

    Returns
    -------
    float — mean recall@k in [0, 1]
    """
    nq = min(len(queries), n_query)
    q = _normalise(queries[:nq].astype(np.float32))
    c = _normalise(corpus.astype(np.float32))

    # Ground truth (exact float32)
    scores_exact = q @ c.T                                  # (nq, n)
    top_k_exact = np.argpartition(-scores_exact, k, axis=1)[:, :k]

    # RaBitQ approximation
    signs, corrections = encode_corpus(c)
    top_k_rabitq = search(q, signs, corrections, k=k)

    recalls = [
        len(set(top_k_rabitq[i].tolist()) & set(top_k_exact[i].tolist())) / k
        for i in range(nq)
    ]
    return float(np.mean(recalls))


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # Small sanity check
    n, d = 1000, 384
    X = rng.standard_normal((n, d)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    q = X[:10]

    signs, corr = encode_corpus(X)
    top_k = search(q, signs, corr, k=10)

    # Recall vs exact
    recall = ann_recall_vs_exact(q, X, k=10, n_query=10)
    print(f"Self-test  n={n}  d={d}  recall@10={recall:.4f}")

    # Verify formula for one vector
    v = X[0]
    s = np.where(v >= 0, 1.0, -1.0)
    c_v = np.abs(v).mean()
    est = c_v * (q[0] @ s)
    exact = q[0] @ v
    print(f"Formula check: est={est:.4f}  exact={exact:.4f}  "
          f"rel_err={abs(est - exact) / (abs(exact) + 1e-9):.4f}")
