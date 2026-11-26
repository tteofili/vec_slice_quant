"""
quantizers/rotsq.py
===================
RotSQ: corpus centring + Haar-random orthogonal rotation + a single global
uniform b-bit scalar quantizer whose clipping range is chosen to minimise MSE.

This replaces the former ``EDENQuantizer``, which (i) was not EDEN
(Vargaftik et al., NeurIPS 2022), (ii) padded to a power of two while reporting
memory for the unpadded dimension (understating memory by up to 33%) and
(iii) used a fixed 3-sigma clip, which was badly mismatched to 1-2 bit codes
and made recall non-monotonic in the bit-width.

Design
------
* A dense d x d random orthogonal matrix is used (no padding, so memory is
  exactly ``bits * d``).
* After rotation every coordinate is approximately N(0, sigma^2) (the rotation
  equalises per-dimension variance), so one global interval is near-optimal;
  its half-width alpha*sigma is fitted by a 1-D search minimising the
  reconstruction MSE on a subsample of the rotated corpus.
* Centring on the corpus mean is rank-preserving: q.x = q.(x-mu) + q.mu and the
  second term is constant across documents.
* Queries stay in float32 and are rotated (asymmetric search).

This family is what isolates the effect of *rotation* (isotropisation) from
interval optimisation: compare SQ (no rotation), RotSQ (rotation, MSE-optimal
global range) and OSQ (no rotation, per-vector optimised interval).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._common import random_orthogonal
from .base import QuantizerBase


class _RotSQCodes(NamedTuple):
    codes: np.ndarray    # (n, d) uint8, in rotated space
    lo: float
    step: float


def _mse_for_alpha(x: np.ndarray, sigma: float, alpha: float, bits: int) -> float:
    levels = 1 << bits
    lo, hi = -alpha * sigma, alpha * sigma
    step = (hi - lo) / levels
    c = np.clip(np.floor((x - lo) / step), 0, levels - 1)
    return float(np.mean((x - (lo + (c + 0.5) * step)) ** 2))


class RotSQQuantizer(QuantizerBase):
    name = "RotSQ"

    def __init__(self, bits: int = 4, seed: int = 42, n_fit_entries: int = 2_000_000) -> None:
        if not 1 <= bits <= 8:
            raise ValueError("bits must be in 1..8")
        self.bits, self.seed, self.n_fit_entries = bits, seed, n_fit_entries
        self._config_str = f"{bits}b"
        self._R = self._mu = None
        self._lo = self._step = None
        self.alpha_ = None

    def fit(self, corpus: np.ndarray) -> None:
        X = corpus.astype(np.float32)
        d = X.shape[1]
        self._mu = X.mean(axis=0, keepdims=True)
        self._R = random_orthogonal(d, self.seed)
        rot = (X - self._mu) @ self._R
        sigma = float(rot.std())
        rng = np.random.default_rng(self.seed)
        flat = rot.ravel()
        if flat.size > self.n_fit_entries:
            flat = flat[rng.choice(flat.size, self.n_fit_entries, replace=False)]
        alphas = np.linspace(0.3, 6.0, 58)
        mses = [_mse_for_alpha(flat, sigma, a, self.bits) for a in alphas]
        self.alpha_ = float(alphas[int(np.argmin(mses))])
        half = self.alpha_ * sigma
        self._lo = -half
        self._step = 2.0 * half / (1 << self.bits)

    def encode(self, corpus: np.ndarray) -> _RotSQCodes:
        if self._R is None:
            self.fit(corpus)
        rot = (corpus.astype(np.float32) - self._mu) @ self._R
        levels = 1 << self.bits
        codes = np.clip(np.floor((rot - self._lo) / self._step), 0, levels - 1).astype(np.uint8)
        return _RotSQCodes(codes, self._lo, self._step)

    def search(self, queries: np.ndarray, codes: _RotSQCodes, k: int) -> np.ndarray:
        q_rot = queries.astype(np.float32) @ self._R
        n = codes.codes.shape[0]
        scores = np.empty((q_rot.shape[0], n), dtype=np.float32)
        for s in range(0, n, 16384):
            dec = (codes.lo + (codes.codes[s:s + 16384].astype(np.float32) + 0.5) * codes.step)
            scores[:, s:s + 16384] = q_rot @ dec.astype(np.float32).T
        return self._topk_from_scores(scores, k)

    def bits_per_vec(self, d: int) -> float:
        return float(self.bits * d)
