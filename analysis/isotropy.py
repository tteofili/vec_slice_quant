from __future__ import annotations

import numpy as np
from scipy.linalg import eigh


def per_dim_variance(x: np.ndarray) -> np.ndarray:
    return np.var(np.asarray(x, dtype=np.float32), axis=0)


def isotropy_index(x: np.ndarray, eps: float = 1e-12) -> float:
    """
    Computes the isotropy index for the given dataset. The isotropy index is a measure
    that evaluates the uniformity of data dispersion across dimensions by comparing
    eigenvalues of the covariance matrix.

    The function calculates the covariance matrix of the mean-centered dataset, extracts
    its eigenvalues, and evaluates the isotropy index based on the ratio of the mean
    eigenvalue to the maximum eigenvalue. Eigenvalues below the specified threshold (eps)
    are clipped to ensure numerical stability.

    :param x: The input dataset as a 2D NumPy array, where rows represent samples and
        columns represent features.
    :param eps: A small positive float value used as a lower bound to ensure numerical
        stability when calculating eigenvalues. Default is 1e-12.
    :return: A float representing the isotropy index of the dataset.
    """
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
