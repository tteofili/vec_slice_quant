from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA


@dataclass
class SliceResult:
    vectors: np.ndarray
    indices: Optional[np.ndarray] = None
    projector: Optional[PCA] = None


def _retained_dims(d: int, p: float) -> int:
    if p <= 0 or p > 100:
        raise ValueError("retention percentage p must be in (0, 100]")
    return max(1, int(round((p / 100.0) * d)))


def prefix_slice(x: np.ndarray, p: float) -> SliceResult:
    d = x.shape[1]
    k = _retained_dims(d, p)
    idx = np.arange(k, dtype=np.int32)
    return SliceResult(vectors=x[:, idx], indices=idx)


def suffix_slice(x: np.ndarray, p: float) -> SliceResult:
    d = x.shape[1]
    k = _retained_dims(d, p)
    idx = np.arange(d - k, d, dtype=np.int32)
    return SliceResult(vectors=x[:, idx], indices=idx)


def random_slice(x: np.ndarray, p: float, seed: int) -> SliceResult:
    d = x.shape[1]
    k = _retained_dims(d, p)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(d, size=k, replace=False).astype(np.int32))
    return SliceResult(vectors=x[:, idx], indices=idx)


def pca_slice(
    x_train: np.ndarray,
    x_test: np.ndarray,
    p: float,
    random_state: int = 0,
) -> Tuple[SliceResult, SliceResult]:
    d = x_train.shape[1]
    k = _retained_dims(d, p)
    pca = PCA(n_components=k, random_state=random_state)
    train_proj = pca.fit_transform(x_train)
    test_proj = pca.transform(x_test)
    return (
        SliceResult(vectors=train_proj.astype(np.float32), projector=pca),
        SliceResult(vectors=test_proj.astype(np.float32), projector=pca),
    )


def variance_slice(x: np.ndarray, p: float) -> SliceResult:
    d = x.shape[1]
    k = _retained_dims(d, p)
    variances = np.var(x, axis=0)
    idx = np.argsort(variances)[::-1][:k].astype(np.int32)
    idx.sort()
    return SliceResult(vectors=x[:, idx], indices=idx)


def attribution_slice(
    x: np.ndarray,
    pairs: Iterable[Tuple[int, int, float]],
    p: float,
) -> SliceResult:
    """
    SHAP-style proxy: aggregate absolute feature contributions on labeled pairs.
    Each pair is (i, j, label) with label in [0, 1].
    """
    d = x.shape[1]
    k = _retained_dims(d, p)
    scores = np.zeros(d, dtype=np.float64)
    for i, j, label in pairs:
        contrib = np.abs(x[i] * x[j]) * float(label)
        scores += contrib
    if np.allclose(scores, 0):
        scores = np.var(x, axis=0)
    idx = np.argsort(scores)[::-1][:k].astype(np.int32)
    idx.sort()
    return SliceResult(vectors=x[:, idx], indices=idx)


def apply_index_subset(x: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return x[:, indices]


def retained_variance_fraction(
    full_vectors: np.ndarray,
    kept_indices: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Fraction of total per-dimension variance retained by the selected indices."""
    variances = np.var(full_vectors, axis=0)
    total = float(np.sum(variances))
    if total <= eps:
        return 1.0
    return float(np.sum(variances[kept_indices]) / total)
