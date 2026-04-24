from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def per_dim_variance(x: np.ndarray) -> np.ndarray:
    return np.var(np.asarray(x, dtype=np.float32), axis=0)


def isotropy_index(x: np.ndarray, eps: float = 1e-12) -> float:
    m = np.asarray(x, dtype=np.float64)
    m = m - np.mean(m, axis=0, keepdims=True)
    cov = np.cov(m, rowvar=False)
    vals = eigh(cov, eigvals_only=True)
    vals = np.maximum(vals, eps)
    return float(np.mean(vals) / np.max(vals))


def random_dot_variance(x: np.ndarray, n_pairs: int = 50_000, seed: int = 0) -> float:
    m = np.asarray(x, dtype=np.float32)
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
    rng = np.random.default_rng(seed)
    n = m.shape[0]
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    dots = np.sum(m[i] * m[j], axis=1)
    return float(np.var(dots))
