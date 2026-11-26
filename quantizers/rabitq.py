"""
quantizers/rabitq.py
====================
RaBitQ and Extended-RaBitQ (multi-bit) with the debiased inner-product estimator.

Pipeline (Gao & Long, SIGMOD 2024; Gao et al., 2024 for b > 1 bits)
-------------------------------------------------------------------
1. Centre on the corpus centroid c and normalise:  o = (x - c) / r,  r = ||x - c||.
2. Rotate with a Haar-random orthogonal matrix P:  o' = o P.
3. Quantize o' onto the b-bit grid  v in {-(2^b-1)/2, ..., +(2^b-1)/2}^d
   (half-integers; b = 1 gives +-1/2, i.e. the sign code).  For every vector the
   scale t of the grid is searched to maximise cos(o', v) -- the quantity that
   controls the estimator's variance.
4. Debiased estimator of the inner product:
       <o, q> ~= <o_bar, q'> / <o_bar, o'>,   o_bar = v / ||v||
   so that, with ``f = r / (v . o')``,
       q.x  =  q.c + r<o,q>  ~=  q.c + f * (v . q')          (q' = q P).
   q.c is constant over documents and is dropped (rank-preserving).

Differences from the previous implementation: (i) it used the reconstruction
scale ||x||_1/d instead of the RaBitQ unbiased factor, (ii) it did not centre,
and (iii) it supported 1 bit only.

Memory: ``bits * d`` bits per vector for the code; the per-vector factor ``f``
is scalar side information (see quantizers/_common.py).  The rescale search is a
fixed-size grid over t, a practical approximation of the exact enumeration of
critical rescale factors used in the reference implementation.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._common import random_orthogonal
from .base import QuantizerBase


class _RaBitQCodes(NamedTuple):
    v: np.ndarray        # (n, d) int8 grid code, stored as (code - h) * 2  (odd integers)
    factors: np.ndarray  # (n,) float32, f = r / (v . o')
    P: np.ndarray        # (d, d)


class RaBitQQuantizer(QuantizerBase):
    name = "RaBitQ"

    def __init__(self, bits: int = 1, seed: int = 42, n_scales: int = 32, chunk: int = 4096) -> None:
        if not 1 <= bits <= 7:   # odd-integer codes are stored in int8
            raise ValueError("bits must be in 1..7")
        self.bits, self.seed, self.n_scales, self.chunk = bits, seed, n_scales, chunk
        self._config_str = f"{bits}b"
        self._P = self._c = None

    def fit(self, corpus: np.ndarray) -> None:
        X = corpus.astype(np.float32)
        self._c = X.mean(axis=0, keepdims=True)
        self._P = random_orthogonal(X.shape[1], self.seed)

    def _quantize_chunk(self, o: np.ndarray) -> np.ndarray:
        """o (m, d) unit rows -> grid vectors v (m, d) float32 maximising cos(o, v)."""
        h = ((1 << self.bits) - 1) / 2.0
        if self.bits == 1:
            return np.where(o >= 0, h, -h).astype(np.float32)
        amax = np.abs(o).max(axis=1, keepdims=True)
        best_v = None
        best_cos = np.full(o.shape[0], -np.inf, dtype=np.float32)
        for s in np.linspace(0.25 * h, 1.4 * h, self.n_scales):
            t = s / np.maximum(amax, 1e-12)
            v = np.clip(np.floor(t * o) + 0.5, -h, h).astype(np.float32)
            cos = (v * o).sum(axis=1) / np.maximum(np.linalg.norm(v, axis=1), 1e-12)
            better = cos > best_cos
            if best_v is None:
                best_v = v
            else:
                best_v[better] = v[better]
            best_cos = np.where(better, cos, best_cos)
        return best_v

    def encode(self, corpus: np.ndarray) -> _RaBitQCodes:
        if self._P is None:
            self.fit(corpus)
        X = corpus.astype(np.float32)
        n, d = X.shape
        v_store = np.empty((n, d), dtype=np.int8)
        factors = np.empty(n, dtype=np.float32)
        for s in range(0, n, self.chunk):
            res = X[s:s + self.chunk] - self._c
            r = np.maximum(np.linalg.norm(res, axis=1), 1e-12)
            o = (res / r[:, None]) @ self._P
            v = self._quantize_chunk(o)
            dot = np.maximum((v * o).sum(axis=1), 1e-12)
            factors[s:s + self.chunk] = r / dot
            v_store[s:s + self.chunk] = np.rint(2.0 * v).astype(np.int8)   # odd integers
        return _RaBitQCodes(v_store, factors, self._P)

    def search(self, queries: np.ndarray, codes: _RaBitQCodes, k: int) -> np.ndarray:
        q = queries.astype(np.float32) @ codes.P
        scores = np.empty((q.shape[0], codes.v.shape[0]), dtype=np.float32)
        for s in range(0, codes.v.shape[0], 16384):
            vb = codes.v[s:s + 16384].astype(np.float32) * 0.5
            scores[:, s:s + 16384] = (q @ vb.T) * codes.factors[s:s + 16384][None, :]
        return self._topk_from_scores(scores, k)

    def bits_per_vec(self, d: int) -> float:
        return float(self.bits * d)
