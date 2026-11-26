"""
quantizers/osq.py
=================
Wrapper around pyosq (Apache Lucene's Optimized Scalar Quantizer).

Two search modes
----------------
Brute-force (default, ``use_ivf=False``)
    Uses ``build_osq_index`` + ``osq_search`` from pyosq.py.
    Every document is scored in a single Python loop.
    Correct for recall-quality measurement but slow on large corpora.
    Use ``--max-corpus`` in the experiment runner to cap corpus size.

IVF / HKMeans (``use_ivf=True``)
    Uses ``build_index`` + ``search`` from index.py (the repo's production path).
    Builds a hierarchical k-means IVF index; at query time only the relevant
    Voronoi cells are scored.  Matches the recall and throughput behaviour of
    the deployed Lucene/Elasticsearch system.
    Recommended for full-corpus runs.

Memory cost: ``bits × d`` bits per vector (both modes).

Query handling in brute-force mode (``query_bits``)
---------------------------------------------------
``query_bits=None`` (default)  float32 query, documents dequantized
    (asymmetric search; the protocol used for every other quantizer in the
    multi-quantizer study, so cross-quantizer numbers are comparable).
``query_bits=4``               query quantized with OSQ at 4 bits -- the
    repo's production policy for doc bits <= 4 (``resolve_qb_query``); use
    ``query_bits="policy"`` to apply it automatically (b<=4 -> 4, else b).

Scoring is vectorised and follows pyosq.osq_search term for term:
    score = (q_deq . d_deq) + q.corr + d.corr - c.c
with q_deq = lower_q + step_q * q_int and d_deq = lower_d + step_d * d_int
(both on the centred vectors; for a float query q_deq = q - c).
The old per-document Python loop (which also quantized the query with the
*document* bit-width, e.g. 1 bit for 1-bit OSQ) is gone.

Note on the IVF/HKMeans path: ``index_hkmeans`` does not prune candidates, it
scores every document.  Its differences from this brute-force path are
(i) residual OSQ against hierarchical doc centroids instead of one global
centroid and (ii) query residuals against 16 query centroids.  The effect of each
difference was measured on small subsamples (differences in recall@10 <= 0.05) when
the protocol was aligned; the multi-quantizer experiments use this brute-force path.

Reference
---------
Teofili, T. & Sokolov, I. (2024). Scalar Quantization, Re-Ranked.
https://www.elastic.co/search-labs/blog/scalar-quantization-re-ranked
"""

from __future__ import annotations

from typing import Any, NamedTuple, Union

import numpy as np

from .base import QuantizerBase

# pyosq.py and index.py both live at the repo root.
from pyosq import OptimizedScalarQuantizer, Similarity, build_osq_index


def _osq_encode_chunk(args):
    vecs, bits, centroid = args
    quant = OptimizedScalarQuantizer(Similarity.DOT_PRODUCT)
    n, d = vecs.shape
    codes = np.empty((n, d), dtype=np.int32)
    lo = np.empty(n, dtype=np.float32)
    hi = np.empty(n, dtype=np.float32)
    corr = np.empty(n, dtype=np.float32)
    for i in range(n):
        r = quant.scalar_quantize(vecs[i].astype(np.float64), bits, centroid.astype(np.float64),
                                  destination=codes[i])
        lo[i], hi[i], corr[i] = r.lower_interval, r.upper_interval, r.additional_correction
    return codes.astype(np.uint8 if bits <= 8 else np.int32), lo, hi, corr


def encode_osq_parallel(vectors: np.ndarray, bits: int, n_jobs: int | None = None,
                        chunk: int = 4096):
    """
    Same arithmetic as pyosq.build_osq_index (one global centroid, per-vector
    optimised interval) but split over processes.  Returns
    (codes uint8 (n,d), centroid (d,), lower, upper, correction) -- bit-identical to
    the serial path because every vector is quantized independently given the centroid.
    """
    import multiprocessing as mp
    import os

    X = np.ascontiguousarray(vectors, dtype=np.float32)
    centroid = X.mean(axis=0).astype(np.float32)
    jobs = n_jobs or os.cpu_count() or 1
    parts = [(X[s:s + chunk], bits, centroid) for s in range(0, len(X), chunk)]
    if jobs <= 1 or len(parts) == 1:
        out = [_osq_encode_chunk(a) for a in parts]
    else:
        with mp.get_context("fork").Pool(jobs) as pool:
            out = pool.map(_osq_encode_chunk, parts, chunksize=1)
    codes = np.concatenate([o[0] for o in out])
    return (codes, centroid, np.concatenate([o[1] for o in out]),
            np.concatenate([o[2] for o in out]), np.concatenate([o[3] for o in out]))


class _OSQBruteCodes(NamedTuple):
    quantized: Any        # (N, d) int32
    results: Any          # list[QuantizationResult] (serial path only; None when parallel)
    centroid: np.ndarray  # (d,) float32
    lower: np.ndarray     # (N,) float32   per-doc interval start (centred space)
    step: np.ndarray      # (N,) float32   per-doc interval step
    corr: np.ndarray      # (N,) float32   per-doc additional_correction (= x.c)


class OSQQuantizer(QuantizerBase):
    """
    Optimized Scalar Quantizer at a fixed bit width.

    Parameters
    ----------
    bits : int
        Bits per dimension. One of {1, 2, 4, 8}.
    use_ivf : bool
        If True, use the repo's HKMeans IVF index (``index.build_index``)
        for fast production-like search.  If False (default), use plain
        brute-force scoring — correct but slow on large corpora.
    hk_target_size : int
        Target leaf-cluster size for the hierarchical k-means IVF
        (only used when ``use_ivf=True``).
    qb_query : int
        Query bit width for IVF search (default 4, matching Lucene's
        asymmetric query policy: doc bits ∈ {1,2,4} → query at 4 bits).
    """

    name = "OSQ"

    def __init__(
        self,
        bits: int = 4,
        use_ivf: bool = False,
        hk_target_size: int = 384,
        qb_query: int = 4,
        query_bits: Union[int, str, None] = None,
    ) -> None:
        if bits not in (1, 2, 4, 8):
            raise ValueError(f"OSQ bits must be in {{1,2,4,8}}, got {bits}")
        self.bits = bits
        self.use_ivf = use_ivf
        self.hk_target_size = hk_target_size
        self.qb_query = qb_query
        if query_bits == "policy":
            query_bits = 4 if bits <= 4 else bits
        self.query_bits = query_bits
        self._config_str = f"{bits}b"
        self._ivf_index = None   # populated by fit() in IVF mode

    # ------------------------------------------------------------------

    def fit(self, corpus: np.ndarray) -> None:
        if self.use_ivf:
            from index import build_index  # repo-root module
            self._ivf_index = build_index(
                corpus.astype(np.float32),
                qb=self.bits,
                l2_norm=False,      # caller has already normalised
                hkmeans=True,
                hk_target_size=self.hk_target_size,
            )

    def encode(self, corpus: np.ndarray) -> Any:
        if self.use_ivf:
            # IVF index already built in fit(); pass it through as the "codes".
            if self._ivf_index is None:
                self.fit(corpus)
            return self._ivf_index
        # Brute-force: encode corpus (parallel across processes for large corpora)
        X = corpus.astype(np.float32)
        quantized, centroid, lower, upper, corr = encode_osq_parallel(
            X, self.bits, n_jobs=None if len(X) > 8000 else 1)
        nsteps = float((1 << self.bits) - 1)
        return _OSQBruteCodes(quantized, None, centroid, lower, (upper - lower) / nsteps, corr)

    def search(self, queries: np.ndarray, codes: Any, k: int) -> np.ndarray:
        if self.use_ivf:
            from index import search as ivf_search  # repo-root module
            # ivf_search handles a batch of queries; returns (nq, k) int32
            result = ivf_search(
                queries.astype(np.float32),
                codes,
                k=k,
                qb_query=self.qb_query,
                l2_norm=False,
            )
            return result.astype(np.int64)

        # Brute-force path (vectorised, see module docstring)
        q = queries.astype(np.float32)
        c = codes.centroid
        cc = float(np.dot(c, c))
        nq, d = q.shape
        if self.query_bits is None:
            q_deq = q - c[None, :]                       # float query, centred
            q_corr = q @ c                               # q . c
        else:
            quant = OptimizedScalarQuantizer(Similarity.DOT_PRODUCT)
            qbuf = np.empty(d, dtype=np.int32)
            nsteps_q = float((1 << int(self.query_bits)) - 1)
            q_deq = np.empty_like(q)
            q_corr = np.empty(nq, dtype=np.float32)
            for i in range(nq):
                r = quant.scalar_quantize(q[i].astype(np.float64), int(self.query_bits),
                                          c.astype(np.float64), destination=qbuf)
                step = (r.upper_interval - r.lower_interval) / nsteps_q
                q_deq[i] = r.lower_interval + step * qbuf
                q_corr[i] = r.additional_correction
        n = codes.quantized.shape[0]
        scores = np.empty((nq, n), dtype=np.float32)
        for s in range(0, n, 8192):
            e = min(n, s + 8192)
            d_deq = (codes.lower[s:e, None]
                     + codes.step[s:e, None] * codes.quantized[s:e].astype(np.float32))
            scores[:, s:e] = (q_deq @ d_deq.T
                              + q_corr[:, None] + codes.corr[None, s:e] - cc)
        return self._topk_from_scores(scores, k)

    def bits_per_vec(self, d: int) -> float:
        return float(self.bits * d)

    def label(self) -> str:
        mode = "-IVF" if self.use_ivf else ""
        return f"OSQ{mode} ({self.bits}b)"
