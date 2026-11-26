"""
quantizers/_common.py
=====================
Helpers shared by the quantizer implementations.

Memory-accounting convention (applies to every quantizer in this package)
-------------------------------------------------------------------------
``bits_per_vec(d)`` counts the bits of the *per-vector code* that must be
stored for every document, for a vector with ``d`` retained dimensions.
Per-vector scalar side information (norms, correction factors, min/max
values) is **not** counted -- OSQ's corrective terms are not counted either --
and neither is any state shared by the whole corpus (codebooks, rotation
matrices, centroids).  The only exception is coarse-cell ids of IVF-style
quantizers, which are per-vector indices and are counted (``ceil(log2 nlist)``).
"""

from __future__ import annotations

import numpy as np


def closest_divisor(d: int, target: float) -> int:
    """Divisor of ``d`` closest to ``target`` (ties -> the smaller divisor)."""
    target = max(1.0, float(target))
    best, best_gap = 1, float("inf")
    for m in range(1, d + 1):
        if d % m:
            continue
        gap = abs(m - target)
        if gap < best_gap - 1e-9:
            best, best_gap = m, gap
    return best


def resolve_num_subvectors(
    d: int,
    M: int | None,
    bits_per_dim: float | None,
    nbits: int,
    default_bits_per_dim: float = 2.0,
) -> int:
    """
    Number of PQ sub-vectors for a ``d``-dimensional input.

    ``M`` given            -> M (capped at d).
    ``bits_per_dim`` given -> M = round(bits_per_dim * d / nbits), so memory is
                              ``M * nbits ~= bits_per_dim * d`` exactly (up to
                              rounding of M); no divisibility constraint --
                              vectors are zero-padded to a multiple of M by
                              ``pad_to_multiple`` (zero padding leaves dot
                              products unchanged).

    (An earlier version snapped M to a divisor of d.  For awkward d -- e.g. 691
    retained dimensions, which is prime -- that collapsed M to 1 and silently
    changed the memory budget by orders of magnitude.)
    """
    if M is not None:
        return max(1, min(int(M), d))
    bpd = default_bits_per_dim if bits_per_dim is None else bits_per_dim
    return max(1, min(d, int(round(bpd * d / nbits))))


def padded_dim(d: int, M: int) -> int:
    return -(-d // M) * M


def pad_to_multiple(X: np.ndarray, M: int) -> np.ndarray:
    """Zero-pad the last axis so that it is divisible by M."""
    d = X.shape[-1]
    dp = padded_dim(d, M)
    if dp == d:
        return X
    out = np.zeros(X.shape[:-1] + (dp,), dtype=X.dtype)
    out[..., :d] = X
    return out


def assign_codes(X: np.ndarray, centroids: np.ndarray, chunk: int = 16384) -> np.ndarray:
    """
    Nearest-centroid (L2) sub-vector codes.

    X          (n, M*dsub) float32
    centroids  (M, K, dsub) float32
    returns    (n, M) uint8 (K <= 256)
    """
    M, K, dsub = centroids.shape
    n = X.shape[0]
    out = np.empty((n, M), dtype=np.uint8 if K <= 256 else np.uint16)
    c_sq = (centroids ** 2).sum(axis=2)  # (M, K)
    for s in range(0, n, chunk):
        xs = X[s:s + chunk]
        for m in range(M):
            sub = xs[:, m * dsub:(m + 1) * dsub]
            # argmin ||x-c||^2 == argmin (||c||^2 - 2 x.c)
            out[s:s + chunk, m] = np.argmin(c_sq[m][None, :] - 2.0 * sub @ centroids[m].T, axis=1)
    return out


def random_orthogonal(d: int, seed: int) -> np.ndarray:
    """Haar-distributed random orthogonal matrix (QR of a Gaussian matrix)."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(G)
    Q = Q * np.sign(np.diag(R))[None, :]   # fix sign ambiguity -> Haar measure
    return Q.astype(np.float32)
