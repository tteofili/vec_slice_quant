"""Hierarchical-k-means + residual OSQ (auto_osq-style geometry) for retrieval scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from hkmeans_algo import HierarchicalKMeansResult, k_means, k_means_hierarchical
from hkmeans_estimate_dot import StripeInterval, estimate_dot_residual_osq
from pyosq import OptimizedScalarQuantizer, QuantizationResult, Similarity, l2_normalize


def _stripe_from_qr(qr: QuantizationResult) -> StripeInterval:
    return StripeInterval(float(qr.lower_interval), float(qr.upper_interval))


@dataclass
class HKMeansOSQIndex:
    """Residual OSQ after hierarchical k-means; scoring matches auto_osq additive decomposition."""

    quantizer: OptimizedScalarQuantizer
    similarity: Similarity
    dims: int
    corpus_full: np.ndarray  # float32 (n,d) — full vectors (possibly L2-normalized)
    corpus_int: np.ndarray  # int32 (n,d)
    doc_results: list[QuantizationResult]
    doc_assignment_per_point: np.ndarray  # int32 (n,) leaf cluster ids
    n_doc_clusters: int
    n_query_clusters: int
    doc_centroids: np.ndarray  # float32 (n_doc_clusters,d)
    query_centroids: np.ndarray  # float32 (n_query_clusters,d)
    doc_cluster_to_query_replica: np.ndarray  # int32 (n_doc_clusters,)
    centroid_dot_centroid: np.ndarray  # float64 (n_doc_clusters,) precomputed pairwise qc·dc cluster pairs
    docs_l1: np.ndarray  # int64 or int64 (n,)
    stripes_docs: list[StripeInterval]
    quantization_bits_doc: int
    l2_norm: bool


def build_index_hkmeans(
    corpus: np.ndarray,
    qb_doc: int,
    l2_norm: bool = True,
    *,
    hk_target_size: int = 384,
    n_query_clusters: int = 16,
    max_k_leaf: int = 128,
) -> HKMeansOSQIndex:
    x = np.asarray(corpus, dtype=np.float32)
    if l2_norm:
        x = l2_normalize(x)
    n, d = x.shape
    similarity = Similarity.DOT_PRODUCT
    quantizer = OptimizedScalarQuantizer(similarity=similarity)

    hierarchical = k_means_hierarchical(
        d,
        x,
        target_size=hk_target_size,
        max_k=max_k_leaf,
    )
    if hierarchical.num_clusters() == 0:
        single = k_means(d, x, k=1)
        hierarchical = HierarchicalKMeansResult.from_kmeans_result(single, d)

    doc_centroids_flat = hierarchical.centroids_flat()
    doc_centroids_arr = np.array(doc_centroids_flat, dtype=np.float32).reshape(-1, d)
    n_doc_clusters = doc_centroids_arr.shape[0]
    doc_assignment = np.array(hierarchical.assignments_flat(), dtype=np.int64)

    n_qc_eff = max(1, min(int(n_query_clusters), int(n_doc_clusters)))
    query_cluster_res = k_means(d, doc_centroids_flat, k=n_qc_eff)
    qc_assign = np.array(query_cluster_res.assignments_flat, dtype=np.int64)
    n_query_clusters_actual = query_cluster_res.num_clusters
    query_centroids_flat = np.array(query_cluster_res.centroids_flat, dtype=np.float32).reshape(
        -1, d
    )

    centroid_dot_centroid = np.zeros(n_doc_clusters, dtype=np.float64)
    for ci in range(n_doc_clusters):
        jrep = int(qc_assign[ci])
        centroid_dot_centroid[ci] = float(
            np.dot(query_centroids_flat[jrep].astype(np.float64), doc_centroids_arr[ci].astype(np.float64))
        )

    corp_int = np.empty((n, d), dtype=np.int32)
    doc_results: list[QuantizationResult] = []
    stripes_docs: List[StripeInterval] = []
    docs_l1 = np.empty(n, dtype=np.int64)
    zero_cent = np.zeros(d, dtype=np.float32)

    for i in range(n):
        cidx = int(doc_assignment[i])
        residual = x[i].astype(np.float32) - doc_centroids_arr[cidx].astype(np.float32)
        r_res = quantizer.scalar_quantize(
            residual,
            int(qb_doc),
            zero_cent,
            destination=corp_int[i],
        )
        doc_results.append(r_res)
        stripes_docs.append(_stripe_from_qr(r_res))
        docs_l1[i] = int(np.abs(corp_int[i]).sum())

    return HKMeansOSQIndex(
        quantizer=quantizer,
        similarity=similarity,
        dims=d,
        corpus_full=x.astype(np.float32, copy=False),
        corpus_int=corp_int,
        doc_results=doc_results,
        doc_assignment_per_point=doc_assignment.astype(np.int32),
        n_doc_clusters=n_doc_clusters,
        n_query_clusters=n_query_clusters_actual,
        doc_centroids=doc_centroids_arr,
        query_centroids=query_centroids_flat,
        doc_cluster_to_query_replica=qc_assign.astype(np.int32),
        centroid_dot_centroid=centroid_dot_centroid.astype(np.float64),
        docs_l1=docs_l1,
        stripes_docs=stripes_docs,
        quantization_bits_doc=int(qb_doc),
        l2_norm=l2_norm,
    )


def search_hkmeans(
    query: np.ndarray,
    index: HKMeansOSQIndex,
    k: int,
    qb_query: int,
    l2_norm: bool | None = None,
) -> np.ndarray:
    use_l2 = index.l2_norm if l2_norm is None else l2_norm
    q = np.asarray(query, dtype=np.float32)
    if use_l2:
        q = l2_normalize(q)
    if q.ndim == 1:
        q = q[None, :]
    m, d = q.shape
    n = index.corpus_full.shape[0]
    if k <= 0:
        raise ValueError("k must be > 0")
    top_k = min(k, n)
    if top_k == 0:
        return np.empty((m, 0), dtype=np.int32)

    n_qc = index.n_query_clusters
    qc = np.asarray(index.query_centroids, dtype=np.float32).reshape(-1, d)
    dc_assign = np.asarray(index.doc_assignment_per_point, dtype=np.intp)
    doc_c = np.asarray(index.doc_centroids, dtype=np.float32)
    xv = np.asarray(index.corpus_full, dtype=np.float32)
    ccd = np.asarray(index.centroid_dot_centroid, dtype=np.float64)

    qb_query = int(qb_query)

    idx_out = np.empty((m, top_k), dtype=np.int32)
    qb_buf = np.empty(d, dtype=np.int32)
    zero_cent = np.zeros(d, dtype=np.float32)
    quantizer = index.quantizer
    docs_flat = np.ascontiguousarray(index.corpus_int).reshape(-1)

    for qi in range(m):
        q_row = q[qi]
        ql1 = np.zeros(n_qc, dtype=np.int64)
        qs_stripes: List[StripeInterval] = []
        q_int_flat: List[int] = []

        for jc in range(n_qc):
            residual_q = q_row.astype(np.float32) - qc[jc].astype(np.float32)
            qrn = quantizer.scalar_quantize(
                residual_q,
                qb_query,
                zero_cent,
                destination=qb_buf,
            )
            q_int_flat.extend(int(x) for x in qb_buf.tolist())
            ql1[jc] = int(np.abs(qb_buf).sum())
            qs_stripes.append(_stripe_from_qr(qrn))

        q_flat = np.array(q_int_flat, dtype=np.int32)
        dots_res = estimate_dot_residual_osq(
            d,
            np.asarray(dc_assign, dtype=np.int64),
            np.asarray(index.doc_cluster_to_query_replica, dtype=np.int64),
            docs_flat,
            index.docs_l1,
            index.stripes_docs,
            index.quantization_bits_doc,
            q_flat.reshape(-1),
            ql1,
            qs_stripes,
            qb_query,
        )

        c_idx = dc_assign.astype(np.intp)
        jrepl = np.asarray(index.doc_cluster_to_query_replica, dtype=np.intp)[c_idx]
        corp_addon = np.sum(qc[jrepl] * xv, axis=1, dtype=np.float64)
        q_dot_doc_centroids = np.sum(doc_c[c_idx].astype(np.float64) * q_row.astype(np.float64), axis=1)
        sim_scores = dots_res.astype(np.float64)
        sim_scores += corp_addon
        sim_scores += q_dot_doc_centroids
        sim_scores -= ccd[c_idx]

        part = np.argpartition(-sim_scores, kth=top_k - 1)[:top_k]
        part_scores = sim_scores[part]
        ord_l = np.argsort(-part_scores)
        idx_out[qi] = part[ord_l]

    return idx_out
