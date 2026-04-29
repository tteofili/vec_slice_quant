"""Residual OSQ dot estimate (auto_osq-style) for HKMeans index scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StripeInterval:
    """Single min/max stripe for one quantized vector (matches auto_osq Interval.min/max/length)."""

    lo: float
    hi: float

    def min(self) -> float:
        return float(self.lo)

    def max(self) -> float:
        return float(self.hi)

    def length(self) -> float:
        return float(self.hi - self.lo)


def _dot_int(dim: int, x: np.ndarray, y: np.ndarray) -> int:
    return int(np.dot(x[:dim].astype(np.int64), y[:dim].astype(np.int64)))


def estimate_dot_residual_osq(
    dim: int,
    doc_assignments_per_point: np.ndarray,
    doc_cluster_to_query_replica: np.ndarray,
    quantized_docs_flat: np.ndarray,
    docs_l1: np.ndarray,
    docs_intervals: list[StripeInterval],
    d_bits: int,
    quantized_query_flat: np.ndarray,
    query_l1_per_cluster: np.ndarray,
    query_intervals: list[StripeInterval],
    q_bits: int,
) -> np.ndarray:
    """Vectorized core of auto_osq.utils.estimate_dot."""
    d_scale = 1.0 / ((1 << int(d_bits)) - 1)
    q_scale = 1.0 / ((1 << int(q_bits)) - 1)
    n_docs = len(quantized_docs_flat) // dim
    out = np.empty(n_docs, dtype=np.float64)
    d_arr = quantized_docs_flat
    q_arr = quantized_query_flat
    for i in range(n_docs):
        c = int(doc_assignments_per_point[i])
        j = int(doc_cluster_to_query_replica[c])
        ad = docs_intervals[i].min()
        ld = d_scale * docs_intervals[i].length()
        d1 = int(docs_l1[i])
        aq = query_intervals[j].min()
        lq = q_scale * query_intervals[j].length()
        q1 = int(query_l1_per_cluster[j])
        dot_i = (
            ad * aq * dim
            + aq * ld * d1
            + ad * lq * q1
            + ld * lq * _dot_int(dim, d_arr[i * dim : (i + 1) * dim], q_arr[j * dim : (j + 1) * dim])
        )
        out[i] = float(dot_i)
    return out
