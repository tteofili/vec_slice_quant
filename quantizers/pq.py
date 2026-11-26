"""
quantizers/pq.py
================
Product Quantization (PQ) and IVF-PQ (coarse quantizer + residual PQ), both
trained with faiss and searched exhaustively with asymmetric distance
computation (ADC) so that recall isolates quantization error from ANN
candidate-generation error.

Memory convention
-----------------
The knob is ``bits_per_dim``: M = round(bits_per_dim * d / nbits), so
``M * nbits ~= bits_per_dim * d`` for the dimensionality ``d`` the quantizer
receives, i.e. memory scales with the retained dimensions exactly like the
scalar quantizers (``bits * d``).  Vectors are zero-padded to a multiple of M
(no effect on dot products).  Alternatively pass ``M`` explicitly.

IVF-PQ renamed from "LOPQ": faiss shares the PQ codebooks across coarse cells,
so this is IVF-PQ, not Locally Optimized PQ (Kalantidis & Avrithis, 2014).  Its
``bits_per_vec`` includes the coarse-cell id (ceil(log2 nlist) bits).

References: Jegou et al., TPAMI 2011 (PQ, IVFADC).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from ._common import assign_codes, pad_to_multiple, resolve_num_subvectors
from .base import QuantizerBase


def _import_faiss():
    try:
        import faiss
        return faiss
    except ImportError as exc:  # pragma: no cover
        raise ImportError("faiss is required: pip install faiss-cpu") from exc


LARGE_M = 192          # above this, PQ codebook training uses a reduced budget (see PQQuantizer.fit)


class _PQCodes(NamedTuple):
    codes: np.ndarray       # (n, M) uint8
    centroids: np.ndarray   # (M, K, dsub) float32


def train_pq_codebooks(X: np.ndarray, M: int, nbits: int, niter: int, seed: int = 0,
                       max_points_per_centroid: int = 256) -> np.ndarray:
    faiss = _import_faiss()
    d = X.shape[1]
    pq = faiss.ProductQuantizer(d, M, nbits)
    pq.cp.niter = niter
    pq.cp.seed = seed
    pq.cp.max_points_per_centroid = max_points_per_centroid   # faiss subsamples above this
    pq.train(np.ascontiguousarray(X, dtype=np.float32))
    return faiss.vector_to_array(pq.centroids).reshape(M, 1 << nbits, d // M).astype(np.float32)


def pq_scores(queries: np.ndarray, codes: _PQCodes) -> np.ndarray:
    """ADC inner-product scores, (nq, n)."""
    M, K, dsub = codes.centroids.shape
    nq = len(queries)
    tables = np.einsum("qmd,mkd->qmk",
                       queries.reshape(nq, M, dsub).astype(np.float32), codes.centroids)
    scores = np.zeros((nq, codes.codes.shape[0]), dtype=np.float32)
    for m in range(M):
        scores += tables[:, m, :][:, codes.codes[:, m]]
    return scores


class PQQuantizer(QuantizerBase):
    name = "PQ"

    def __init__(self, M: int | None = None, nbits: int = 8,
                 bits_per_dim: float | None = None, niter: int = 10, seed: int = 0,
                 max_points_per_centroid: int = 100) -> None:
        self._M_req, self.nbits, self._bpd = M, nbits, bits_per_dim
        self.niter, self.seed = niter, seed
        self.max_points_per_centroid = max_points_per_centroid
        self._M = None
        self._centroids = None

    def fit(self, corpus: np.ndarray) -> None:
        X = corpus.astype(np.float32)
        self._M = resolve_num_subvectors(X.shape[1], self._M_req, self._bpd, self.nbits)
        self._config_str = f"M{self._M}-nb{self.nbits}"
        X = pad_to_multiple(X, self._M)
        # Training cost grows with M (M independent k-means).  For very fine PQ
        # (M > LARGE_M, 2-4 dims per sub-vector) 10k training points and 6 iterations
        # are ample for 256 centroids in 2-4 dimensions and keep fitting tractable.
        large = self._M > LARGE_M
        self._centroids = train_pq_codebooks(
            X, self._M, self.nbits, 6 if large else self.niter, self.seed,
            39 if large else self.max_points_per_centroid)

    def encode(self, corpus: np.ndarray) -> _PQCodes:
        if self._centroids is None:
            self.fit(corpus)
        X = pad_to_multiple(corpus.astype(np.float32), self._M)
        return _PQCodes(assign_codes(X, self._centroids), self._centroids)

    def search(self, queries: np.ndarray, codes: _PQCodes, k: int) -> np.ndarray:
        q = pad_to_multiple(queries.astype(np.float32), codes.centroids.shape[0])
        return self._topk_from_scores(pq_scores(q, codes), k)

    def bits_per_vec(self, d: int) -> float:
        M = self._M if self._M is not None else resolve_num_subvectors(d, self._M_req, self._bpd, self.nbits)
        return float(M * self.nbits)


class _IVFPQCodes(NamedTuple):
    pq_codes: _PQCodes
    assignments: np.ndarray
    coarse_centroids: np.ndarray


class IVFPQQuantizer(QuantizerBase):
    name = "IVFPQ"

    def __init__(self, nlist: int = 256, M: int | None = None, nbits: int = 8,
                 bits_per_dim: float | None = None, niter: int = 25, seed: int = 0) -> None:
        self.nlist, self._M_req, self.nbits, self._bpd = nlist, M, nbits, bits_per_dim
        self.niter, self.seed = niter, seed
        self._M = None
        self._nlist_eff = None
        self._coarse = self._centroids = None

    def fit(self, corpus: np.ndarray) -> None:
        faiss = _import_faiss()
        X = np.ascontiguousarray(corpus, dtype=np.float32)
        n, d = X.shape
        self._M = resolve_num_subvectors(d, self._M_req, self._bpd, self.nbits)
        X = pad_to_multiple(X, self._M)
        d = X.shape[1]
        self._nlist_eff = max(1, min(self.nlist, n // 39))   # faiss wants >= 39 pts/centroid
        km = faiss.Kmeans(d, self._nlist_eff, niter=self.niter, seed=self.seed, verbose=False)
        km.train(X)
        self._coarse = km.centroids.astype(np.float32)
        assign = km.index.search(X, 1)[1].ravel()
        resid = X - self._coarse[assign]
        self._centroids = train_pq_codebooks(resid, self._M, self.nbits, self.niter, self.seed)
        self._config_str = f"nlist{self._nlist_eff}-M{self._M}-nb{self.nbits}"

    def encode(self, corpus: np.ndarray) -> _IVFPQCodes:
        if self._centroids is None:
            self.fit(corpus)
        X = pad_to_multiple(corpus.astype(np.float32), self._M)
        # nearest coarse centroid by inner-product-free L2 (matches training)
        c_sq = (self._coarse ** 2).sum(axis=1)
        assign = np.empty(len(X), dtype=np.int32)
        for s in range(0, len(X), 16384):
            assign[s:s + 16384] = np.argmin(c_sq[None, :] - 2.0 * X[s:s + 16384] @ self._coarse.T, axis=1)
        codes = assign_codes(X - self._coarse[assign], self._centroids)
        return _IVFPQCodes(_PQCodes(codes, self._centroids), assign, self._coarse)

    def search(self, queries: np.ndarray, codes: _IVFPQCodes, k: int) -> np.ndarray:
        q = pad_to_multiple(queries.astype(np.float32), codes.pq_codes.centroids.shape[0])
        coarse = (q @ codes.coarse_centroids.T)[:, codes.assignments]
        return self._topk_from_scores(coarse + pq_scores(q, codes.pq_codes), k)

    def bits_per_vec(self, d: int) -> float:
        M = self._M if self._M is not None else resolve_num_subvectors(d, self._M_req, self._bpd, self.nbits)
        nl = self._nlist_eff if self._nlist_eff is not None else self.nlist
        return float(M * self.nbits + math.ceil(math.log2(max(nl, 2))))
