from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List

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


def build_index(corpus: np.ndarray, qb: int) -> OSQIndex:
    x = np.asarray(corpus, dtype=np.float32)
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
    )


def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        raise ValueError("k must be > 0")
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    row_idx = np.arange(scores.shape[0])[:, None]
    part_scores = scores[row_idx, part]
    order = np.argsort(-part_scores, axis=1)
    return part[row_idx, order]


def search(query: np.ndarray, index: OSQIndex, k: int, qb_query: int = 4) -> np.ndarray:
    q = l2_normalize(np.asarray(query, dtype=np.float32))
    if q.ndim == 1:
        q = q[None, :]
    m, d = q.shape
    n = index.corpus_size
    if d != index.dims:
        raise ValueError("query dim mismatch")
    scores = np.empty((m, n), dtype=np.float32)
    qbuf = np.empty(d, dtype=np.int32)
    for i in range(m):
        qres = index.quantizer.scalar_quantize(
            q[i], int(qb_query), index.centroid, destination=qbuf
        )
        for j in range(n):
            scores[i, j] = float(
                reconstruct_dot_product(
                    qbuf,
                    index.corpus_int[j],
                    qres,
                    index.doc_results[j],
                    index.centroid,
                    index.similarity,
                )
            )
    return _top_k_indices(scores, k=k)


def recall_at_k(results: np.ndarray, ground_truth: np.ndarray, k: int) -> float:
    k = min(k, results.shape[1], ground_truth.shape[1])
    hit_count = 0
    total = results.shape[0] * k
    for row_pred, row_true in zip(results[:, :k], ground_truth[:, :k], strict=False):
        hit_count += len(set(row_pred.tolist()) & set(row_true.tolist()))
    return float(hit_count / max(total, 1))


def brute_force_ground_truth(corpus: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    c = l2_normalize(np.asarray(corpus, dtype=np.float32))
    q = l2_normalize(np.asarray(queries, dtype=np.float32))
    s = q @ c.T
    return _top_k_indices(s, k=k)


def benchmark_qps(
    queries: np.ndarray,
    index: OSQIndex,
    k: int,
    qb_query: int = 4,
    warmup: int = 10,
) -> float:
    q = np.asarray(queries, dtype=np.float32)
    if warmup > 0 and len(q) > 0:
        w = min(warmup, len(q))
        _ = search(q[:w], index=index, k=k, qb_query=qb_query)
    start = time.perf_counter()
    _ = search(q, index=index, k=k, qb_query=qb_query)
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
) -> Dict[str, float | int | str]:
    return {
        "dataset": dataset,
        "slicing_method": slicing_method,
        "retention_pct": retention_pct,
        "quantization_bits": quantization_bits,
        "k": k,
        "run": run,
        "recall": recall,
        "qps": qps,
        "memory_bits_per_vec": memory_bits_per_vector(
            dims=dims,
            quant_bits=quantization_bits,
            retention_pct=retention_pct,
        ),
    }
