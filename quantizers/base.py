"""
quantizers/base.py
==================
Abstract base class for all quantizers in the multi-quantizer study.

Every quantizer exposes a uniform interface so the experiment runner can treat
them interchangeably:

    q = SomeQuantizer(...)
    q.fit(corpus_f32)           # train codebooks / rotation (may be a no-op)
    codes = q.encode(corpus)    # compress corpus to quantizer-specific codes
    top_k = q.search(queries, codes, k)   # brute-force asymmetric search
    bpv   = q.bits_per_vec(d)             # memory cost in bits per vector

Notes
-----
* ``fit`` and ``encode`` always receive *normalised* float32 arrays.
* ``search`` returns a (nq, k) int64 array of corpus indices.
* ``bits_per_vec`` may depend on the retained dimensionality ``d`` (e.g.
  scalar quantizers) or be independent of it (e.g. PQ with fixed M).
* All quantizers target **inner-product / cosine** similarity on unit vectors.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class QuantizerBase(ABC):
    """Uniform interface for all quantizers."""

    name: str = "Quantizer"
    _config_str: str = ""

    def fit(self, corpus: np.ndarray) -> None:  # noqa: B027
        """Train on corpus (n × d float32 unit-normalised). No-op for training-free quantizers."""

    @abstractmethod
    def encode(self, corpus: np.ndarray) -> Any:
        """Compress corpus. Returns an opaque codes object passed to search."""

    @abstractmethod
    def search(self, queries: np.ndarray, codes: Any, k: int) -> np.ndarray:
        """Brute-force search. Returns (nq, k) int64 corpus indices, descending score."""

    @abstractmethod
    def bits_per_vec(self, d: int) -> float:
        """Memory cost per compressed vector in bits for dimensionality d."""

    def config_str(self) -> str:
        return self._config_str or self.name

    def label(self) -> str:
        cfg = self.config_str()
        return f"{self.name} ({cfg})" if cfg and cfg != self.name else self.name

    @staticmethod
    def _topk_from_scores(scores: np.ndarray, k: int) -> np.ndarray:
        """(nq, n) score matrix → (nq, k) int64 indices, descending."""
        nq = scores.shape[0]
        k = min(k, scores.shape[1])
        top_k = np.empty((nq, k), dtype=np.int64)
        for qi in range(nq):
            idx = np.argpartition(-scores[qi], k)[:k]
            top_k[qi] = idx[np.argsort(-scores[qi, idx])]
        return top_k

    @staticmethod
    def _decode_and_search(queries: np.ndarray, decoded: np.ndarray, k: int) -> np.ndarray:
        """Asymmetric dot-product search: full-precision query × decoded corpus."""
        scores = queries.astype(np.float32) @ decoded.T
        return QuantizerBase._topk_from_scores(scores, k)
