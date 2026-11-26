"""
quantizers/sq.py
================
Plain uniform scalar quantization baselines (no optimisation of the quantization
interval, no rotation).  These are the "textbook" SQ baselines that reviewers
expect and that isolate what OSQ's interval optimisation buys.

scope="dim"     per-dimension [min, max] range learned on the corpus
                (equivalent to faiss ``ScalarQuantizer`` QT_{1,2,4,8}bit uniform).
scope="vector"  per-vector [min, max] range, i.e. LVQ-style locally-adaptive
                quantization (Aguerrebere et al., VLDB 2023).  The two floats per
                vector are side information and are not counted (see _common).

Codes are decoded at cell mid-points; queries stay in float32 (asymmetric search).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .base import QuantizerBase


class _SQCodes(NamedTuple):
    codes: np.ndarray   # (n, d) uint8
    lo: np.ndarray      # (d,) or (n, 1)
    step: np.ndarray    # (d,) or (n, 1)


def uniform_encode(X: np.ndarray, lo: np.ndarray, hi: np.ndarray, bits: int):
    """Uniform b-bit quantization of X within [lo, hi] (broadcastable)."""
    levels = 1 << bits
    span = np.maximum(hi - lo, 1e-12)
    step = span / levels
    codes = np.clip(np.floor((X - lo) / step), 0, levels - 1).astype(np.uint8)
    return codes, lo, step


def uniform_decode(codes: np.ndarray, lo: np.ndarray, step: np.ndarray) -> np.ndarray:
    return (lo + (codes.astype(np.float32) + 0.5) * step).astype(np.float32)


class SQQuantizer(QuantizerBase):
    name = "SQ"

    def __init__(self, bits: int = 4, scope: str = "dim", clip_pct: float | None = None) -> None:
        if not 1 <= bits <= 8:
            raise ValueError("bits must be in 1..8")
        if scope not in ("dim", "vector"):
            raise ValueError("scope must be 'dim' or 'vector'")
        self.bits, self.scope, self.clip_pct = bits, scope, clip_pct
        self._lo = self._hi = None
        self._config_str = f"{bits}b" if scope == "dim" else f"{bits}b-vec"
        if scope == "vector":
            self.name = "LVQ"
            self._config_str = f"{bits}b"

    def _range(self, X: np.ndarray, axis: int):
        if self.clip_pct is None:
            return X.min(axis=axis, keepdims=True), X.max(axis=axis, keepdims=True)
        p = self.clip_pct
        return (np.percentile(X, p, axis=axis, keepdims=True),
                np.percentile(X, 100 - p, axis=axis, keepdims=True))

    def fit(self, corpus: np.ndarray) -> None:
        if self.scope == "dim":
            self._lo, self._hi = self._range(corpus.astype(np.float32), axis=0)

    def encode(self, corpus: np.ndarray) -> _SQCodes:
        X = corpus.astype(np.float32)
        if self.scope == "dim":
            if self._lo is None:
                self.fit(X)
            lo, hi = self._lo, self._hi
        else:
            lo, hi = self._range(X, axis=1)
        codes, lo, step = uniform_encode(X, lo, hi, self.bits)
        return _SQCodes(codes, lo, step)

    def search(self, queries: np.ndarray, codes: _SQCodes, k: int) -> np.ndarray:
        q = queries.astype(np.float32)
        n = codes.codes.shape[0]
        scores = np.empty((q.shape[0], n), dtype=np.float32)
        for s in range(0, n, 16384):
            e = min(n, s + 16384)
            lo = codes.lo if codes.lo.shape[0] != n else codes.lo[s:e]
            st = codes.step if codes.step.shape[0] != n else codes.step[s:e]
            scores[:, s:e] = q @ uniform_decode(codes.codes[s:e], lo, st).T
        return self._topk_from_scores(scores, k)

    def bits_per_vec(self, d: int) -> float:
        return float(self.bits * d)
