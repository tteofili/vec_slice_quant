"""
quantizers/leanvec.py
=====================
LeanVec-style compression: a linear dimensionality reduction followed by
locally-adaptive scalar quantization (LVQ).

LeanVec (Tepper et al., 2023; Aguerrebere et al., 2024) reduces d -> d_out with a
learned linear map and stores the result with LVQ (per-vector min/max uniform
scalar quantization).  This implementation uses the in-distribution variant: the
map is PCA on the (centred) corpus.  The out-of-distribution, query-aware variant
is not implemented.  The previous version used PQ after the projection, which is
not what LeanVec does.

Because LeanVec embeds dimensionality reduction inside the quantizer it is the
natural "joint" baseline against external slicing + scalar quantization:
memory = ``bits * d_out`` with ``d_out = round(d_out_frac * d)``.  At
``d_out_frac = 0.5`` and ``bits = 2/4/8`` the memory equals 1/2/4 bits per input
dimension.

Search is asymmetric: the float query is projected with the same map (not centred).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .base import QuantizerBase
from .sq import uniform_decode, uniform_encode


class _LeanVecCodes(NamedTuple):
    codes: np.ndarray    # (n, d_out) uint8
    lo: np.ndarray       # (n, 1)
    step: np.ndarray     # (n, 1)
    W: np.ndarray        # (d_out, d)
    mu: np.ndarray       # (1, d)


class LeanVecQuantizer(QuantizerBase):
    name = "LeanVec"

    def __init__(self, d_out_frac: float = 0.5, bits: int = 4) -> None:
        if not 0 < d_out_frac <= 1:
            raise ValueError("d_out_frac must be in (0, 1]")
        if not 1 <= bits <= 8:
            raise ValueError("bits must be in 1..8")
        self.d_out_frac, self.bits = d_out_frac, bits
        self._W = self._mu = None
        self._d_out = None
        self._config_str = f"f{d_out_frac:g}-{bits}b"

    def _resolve_d_out(self, d: int) -> int:
        return max(1, int(round(self.d_out_frac * d)))

    def fit(self, corpus: np.ndarray) -> None:
        X = corpus.astype(np.float32)
        self._d_out = self._resolve_d_out(X.shape[1])
        self._mu = X.mean(axis=0, keepdims=True)
        # top principal directions via the covariance eigendecomposition
        # PCA directions from a subsample (covariance of <=50k rows is ample and keeps
        # fitting cheap and memory-bounded on large corpora); the mean uses all rows.
        rows = X if len(X) <= 50_000 else X[np.random.default_rng(0).choice(len(X), 50_000, replace=False)]
        cov = np.cov((rows - self._mu).T.astype(np.float64))
        evals, evecs = np.linalg.eigh(cov)
        self._W = evecs[:, ::-1][:, :self._d_out].T.astype(np.float32)   # (d_out, d)

    def encode(self, corpus: np.ndarray) -> _LeanVecCodes:
        if self._W is None:
            self.fit(corpus)
        proj = (corpus.astype(np.float32) - self._mu) @ self._W.T
        lo = proj.min(axis=1, keepdims=True)
        hi = proj.max(axis=1, keepdims=True)
        codes, lo, step = uniform_encode(proj, lo, hi, self.bits)
        return _LeanVecCodes(codes, lo, step, self._W, self._mu)

    def search(self, queries: np.ndarray, codes: _LeanVecCodes, k: int) -> np.ndarray:
        n = codes.codes.shape[0]
        # q.x = q.mu + q.(x - mu); q.mu is constant over documents, so score with
        # the *uncentred* query against the centred, projected document.  (Centring
        # the query as well adds the doc-dependent bias -mu.(x - mu), which wrecks
        # recall on anisotropic models.)
        q = queries.astype(np.float32) @ codes.W.T
        scores = np.empty((q.shape[0], n), dtype=np.float32)
        for s in range(0, n, 16384):
            e = min(n, s + 16384)
            scores[:, s:e] = q @ uniform_decode(codes.codes[s:e], codes.lo[s:e], codes.step[s:e]).T
        return self._topk_from_scores(scores, k)

    def bits_per_vec(self, d: int) -> float:
        return float(self.bits * self._resolve_d_out(d))
