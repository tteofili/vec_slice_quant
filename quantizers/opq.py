"""
quantizers/opq.py
=================
Optimized Product Quantization (Ge et al., CVPR 2013 / TPAMI 2014): a learned
orthogonal rotation that balances variance across PQ sub-spaces (faiss
``OPQMatrix``), followed by standard PQ in the rotated space.

Renamed from "TurboRVQ": the previous class was plain OPQ and the cited
"TurboRVQ (Ejaasaari et al., CVPR 2023)" reference could not be verified.
Memory convention is identical to PQ (see quantizers/pq.py).
"""

from __future__ import annotations

import numpy as np

from ._common import assign_codes, pad_to_multiple, resolve_num_subvectors
from .base import QuantizerBase
from .pq import _import_faiss, _PQCodes, pq_scores, train_pq_codebooks


class OPQQuantizer(QuantizerBase):
    name = "OPQ"

    def __init__(self, M: int | None = None, nbits: int = 8, bits_per_dim: float | None = None,
                 niter: int = 10, max_train_points: int = 25_000, seed: int = 0) -> None:
        self._M_req, self.nbits, self._bpd = M, nbits, bits_per_dim
        self.niter, self.seed = niter, seed
        self.max_train_points = max_train_points
        self._M = None
        self._R = None            # (d, d) rotation, applied as x @ R.T
        self._centroids = None

    def fit(self, corpus: np.ndarray) -> None:
        faiss = _import_faiss()
        X = np.ascontiguousarray(corpus, dtype=np.float32)
        d = X.shape[1]
        self._M = resolve_num_subvectors(d, self._M_req, self._bpd, self.nbits)
        X = np.ascontiguousarray(pad_to_multiple(X, self._M))
        d = X.shape[1]
        self._config_str = f"M{self._M}-nb{self.nbits}"
        opq = faiss.OPQMatrix(d, self._M)
        opq.niter = self.niter
        opq.max_train_points = self.max_train_points   # faiss subsamples the training set
        opq.train(X)
        self._R = faiss.vector_to_array(opq.A).reshape(d, d).astype(np.float32)
        rot = X @ self._R.T
        self._centroids = train_pq_codebooks(rot, self._M, self.nbits, self.niter, self.seed)

    def encode(self, corpus: np.ndarray) -> _PQCodes:
        if self._centroids is None:
            self.fit(corpus)
        rot = pad_to_multiple(corpus.astype(np.float32), self._M) @ self._R.T
        return _PQCodes(assign_codes(rot, self._centroids), self._centroids)

    def search(self, queries: np.ndarray, codes: _PQCodes, k: int) -> np.ndarray:
        q = pad_to_multiple(queries.astype(np.float32), self._M) @ self._R.T
        return self._topk_from_scores(pq_scores(q, codes), k)

    def bits_per_vec(self, d: int) -> float:
        M = self._M if self._M is not None else resolve_num_subvectors(d, self._M_req, self._bpd, self.nbits)
        return float(M * self.nbits)
