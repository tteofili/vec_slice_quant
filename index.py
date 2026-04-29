from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from pyosq import (
    OptimizedScalarQuantizer,
    QuantizationResult,
    Similarity,
    compute_centroid,
    l2_normalize,
    memory_bits_per_vector,
    reconstruct_dot_product,
)

from index_hkmeans import HKMeansOSQIndex, build_index_hkmeans, search_hkmeans


@dataclass
class OSQIndex:
    """Lucene-style OSQ index: corpus centroid + int codes + per-vector quantization metadata."""

    quantizer: OptimizedScalarQuantizer
    similarity: Similarity
    centroid: np.ndarray
    corpus_int: np.ndarray
    doc_results: list[QuantizationResult]
    corpus_size: int
    dims: int
    quantization_bits: int
    l2_norm: bool = False
    centroid_sq_norm: float = 0.0


def build_index_legacy(corpus: np.ndarray, qb: int, l2_norm: bool = False) -> OSQIndex:
    x = np.asarray(corpus, dtype=np.float32)
    if l2_norm:
        x = l2_normalize(x)
    similarity = Similarity.DOT_PRODUCT
    quantizer = OptimizedScalarQuantizer(similarity=similarity)
    centroid = compute_centroid(x)
    n, d = x.shape
    corpus_int = np.empty((n, d), dtype=np.int32)
    doc_results: list[QuantizationResult] = []
    for i in range(n):
        r = quantizer.scalar_quantize(x[i], int(qb), centroid, destination=corpus_int[i])
        doc_results.append(r)
    return OSQIndex(
        quantizer=quantizer,
        similarity=similarity,
        centroid=centroid,
        corpus_int=corpus_int,
        doc_results=doc_results,
        corpus_size=n,
        dims=d,
        quantization_bits=int(qb),
        l2_norm=l2_norm,
        centroid_sq_norm=float(np.dot(centroid, centroid)),
    )


def build_index(
    corpus: np.ndarray,
    qb: int,
    l2_norm: bool = False,
    *,
    hkmeans: bool = True,
    hk_target_size: int = 384,
    hk_query_clusters: int = 16,
) -> OSQIndex | HKMeansOSQIndex:
    """Build quantized index: hierarchical k-means + residual OSQ by default; legacy uses one global centroid."""
    if hkmeans:
        return build_index_hkmeans(
            corpus,
            qb_doc=int(qb),
            l2_norm=l2_norm,
            hk_target_size=int(hk_target_size),
            n_query_clusters=int(hk_query_clusters),
        )
    return build_index_legacy(corpus, qb=qb, l2_norm=l2_norm)


def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """
    Compute the indices of the top-k elements for each row in a 2D numpy array.

    This function identifies the top-k largest elements in each row of the given
    2D array and returns their indices. The order of the indices corresponds
    to the order of their associated values, sorted in descending order.

    :param scores: A 2D array where each row contains values to sort and find
        the top-k indices.
    :type scores: np.ndarray
    :param k: The number of top elements to retrieve for each row. Must be
        greater than 0.
    :type k: int
    :return: A 2D array where each row contains the indices of the top-k values
        from the corresponding row of the input array. Indices are ordered in
        descending order of their associated values.
    :rtype: np.ndarray
    """
    if k <= 0:
        raise ValueError("k must be > 0")
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    row_idx = np.arange(scores.shape[0])[:, None]
    part_scores = scores[row_idx, part]
    order = np.argsort(-part_scores, axis=1)
    return part[row_idx, order]


def search(
    query: np.ndarray,
    index: OSQIndex | HKMeansOSQIndex,
    k: int,
    qb_query: int = 4,
    l2_norm: bool | None = None,
) -> np.ndarray:
    if isinstance(index, HKMeansOSQIndex):
        return search_hkmeans(
            query, index=index, k=k, qb_query=int(qb_query), l2_norm=l2_norm
        )
    use_l2 = index.l2_norm if l2_norm is None else l2_norm
    q = np.asarray(query, dtype=np.float32)
    if use_l2:
        q = l2_normalize(q)
    if q.ndim == 1:
        q = q[None, :]
    m, d = q.shape
    n = index.corpus_size
    if d != index.dims:
        raise ValueError("query dim mismatch")
    if k <= 0:
        raise ValueError("k must be > 0")
    top_k = min(k, n)
    if top_k == 0:
        return np.empty((m, 0), dtype=np.int32)
    out = np.empty((m, top_k), dtype=np.int32)
    row_scores = np.empty(n, dtype=np.float32)
    qbuf = np.empty(d, dtype=np.int32)
    centroid = index.centroid
    similarity = index.similarity
    corpus_int = index.corpus_int
    doc_results = index.doc_results
    doc_bits = index.quantization_bits
    centroid_sq_norm = index.centroid_sq_norm
    qb_query = int(qb_query)
    for i in range(m):
        qres = index.quantizer.scalar_quantize(
            q[i], qb_query, centroid, destination=qbuf
        )
        for j in range(n):
            row_scores[j] = float(
                reconstruct_dot_product(
                    qbuf,
                    corpus_int[j],
                    qres,
                    doc_results[j],
                    centroid,
                    similarity,
                    query_bits=qb_query,
                    doc_bits=doc_bits,
                    centroid_sq_norm=centroid_sq_norm,
                )
            )
        part = np.argpartition(-row_scores, kth=top_k - 1)[:top_k]
        part_scores = row_scores[part]
        order = np.argsort(-part_scores)
        out[i] = part[order]
    return out


def recall_at_k(results: np.ndarray, ground_truth: np.ndarray, k: int) -> float:
    if results.ndim != 2 or ground_truth.ndim != 2:
        raise ValueError("results and ground_truth must be 2D arrays")

    if results.shape[0] != ground_truth.shape[0]:
        raise ValueError(
            "results and ground_truth must have the same number of rows: "
            f"{results.shape[0]} != {ground_truth.shape[0]}"
        )

    if k <= 0:
        raise ValueError("k must be positive")

    if results.shape[0] == 0:
        raise ValueError("cannot compute recall@k for empty inputs")

    # Effective k for this comparison (pred top-k ∩ true top-k, not pred vs full true top-k_max).
    k_eff = min(k, results.shape[1], ground_truth.shape[1])
    if k_eff <= 0:
        raise ValueError("k yields no overlap columns")

    n = results.shape[0]
    total_hits = 0
    for row_pred, row_true in zip(
        results[:, :k_eff],
        ground_truth[:, :k_eff],
        strict=True,
    ):
        total_hits += len(set(row_pred.tolist()) & set(row_true.tolist()))

    return float(total_hits / max(n * k_eff, 1))


def brute_force_ground_truth(
    corpus: np.ndarray, queries: np.ndarray, k: int, l2_norm: bool = False
) -> np.ndarray:
    c = np.asarray(corpus, dtype=np.float32)
    q = np.asarray(queries, dtype=np.float32)
    if l2_norm:
        c = l2_normalize(c)
        q = l2_normalize(q)
    s = q @ c.T
    return _top_k_indices(s, k=k)


def benchmark_qps(
    queries: np.ndarray,
    index: OSQIndex | HKMeansOSQIndex,
    k: int,
    qb_query: int = 4,
    warmup: int = 10,
    l2_norm: bool | None = None,
) -> float:
    q = np.asarray(queries, dtype=np.float32)
    if warmup > 0 and len(q) > 0:
        w = min(warmup, len(q))
        _ = search(q[:w], index=index, k=k, qb_query=qb_query, l2_norm=l2_norm)
    start = time.perf_counter()
    _ = search(q, index=index, k=k, qb_query=qb_query, l2_norm=l2_norm)
    elapsed = time.perf_counter() - start
    return float(len(q) / max(elapsed, 1e-9))


def result_record(
    dataset: str,
    slicing_method: str,
    retention_pct: float,
    quantization_bits: int,
    k: int,
    run: int,
    recall: float,
    qps: float,
    dims: int,
    l2_norm: bool = True,
    *,
    recall_ann_fidelity: Optional[float] = None,
    recall_beir_qrels: Optional[float] = None,
    qb_doc: Optional[int] = None,
    qb_query: Optional[int] = None,
    quantization_mode: Optional[str] = None,
    indexing_mode: str = "hkmeans",
) -> Dict[str, Any]:
    qb_d = int(qb_doc) if qb_doc is not None else int(quantization_bits)
    qb_q = int(qb_query) if qb_query is not None else int(quantization_bits)
    mode = quantization_mode if quantization_mode is not None else "symmetric"
    ann = float(recall_ann_fidelity if recall_ann_fidelity is not None else recall)
    out: Dict[str, Any] = {
        "dataset": dataset,
        "slicing_method": slicing_method,
        "retention_pct": retention_pct,
        "quantization_bits": quantization_bits,
        "k": k,
        "run": run,
        "recall": recall,
        "recall_ann_fidelity": ann,
        "qps": qps,
        "l2_norm": l2_norm,
        "qb_doc": qb_d,
        "qb_query": qb_q,
        "quantization_mode": mode,
        "indexing_mode": indexing_mode,
        "memory_bits_per_vec": memory_bits_per_vector(
            dims=dims,
            quant_bits=quantization_bits,
            retention_pct=retention_pct,
        ),
    }
    out["recall_beir_qrels"] = recall_beir_qrels
    return out
