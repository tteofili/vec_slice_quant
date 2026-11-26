"""
Sanity tests for the quantizers/ package on small synthetic data (no datasets,
no embeddings).  They check the properties the multi-quantizer study relies on:
recall is monotone in bits, memory accounting is honest, estimators are unbiased,
and rotation helps on anisotropic data.

Run:  python -m pytest tests/test_quantizers.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from quantizers import (
    IVFPQQuantizer, LeanVecQuantizer, OPQQuantizer, PQQuantizer,
    RaBitQQuantizer, RotSQQuantizer, SQQuantizer,
)
from quantizers._common import pad_to_multiple, resolve_num_subvectors


def _data(n=3000, d=96, nq=60, anisotropic=True, seed=0):
    rng = np.random.default_rng(seed)
    scale = np.exp(-np.linspace(0, 3, d)) if anisotropic else np.ones(d)
    mean = rng.standard_normal(d) * (0.5 if anisotropic else 0.0)
    X = rng.standard_normal((n + nq, d)) * scale + mean
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X[:n].astype(np.float32), X[n:].astype(np.float32)


def _recall(q, X, quantizer, k=10):
    gt = np.argsort(-(q @ X.T), axis=1)[:, :k]
    quantizer.fit(X)
    top = quantizer.search(q, quantizer.encode(X), k)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(top, gt)]))


@pytest.mark.parametrize("make", [
    lambda b: SQQuantizer(bits=b, scope="dim"),
    lambda b: SQQuantizer(bits=b, scope="vector"),
    lambda b: RotSQQuantizer(bits=b),
    lambda b: RaBitQQuantizer(bits=b),
])
def test_recall_monotone_in_bits(make):
    X, q = _data()
    r = [_recall(q, X, make(b)) for b in (1, 2, 4, 6)]
    assert all(r[i] <= r[i + 1] + 0.02 for i in range(len(r) - 1)), r
    assert r[-1] > 0.9, r


def test_high_bit_quantizers_near_lossless():
    X, q = _data()
    for qz in (SQQuantizer(8), RotSQQuantizer(8), RaBitQQuantizer(7)):
        assert _recall(q, X, qz) > 0.97, qz.label()


def test_rotation_helps_on_anisotropic_data():
    X, q = _data(anisotropic=True)
    plain = _recall(q, X, SQQuantizer(bits=2, scope="dim"))
    rot = _recall(q, X, RotSQQuantizer(bits=2))
    assert rot >= plain - 0.02, (plain, rot)


def test_rotsq_range_search_beats_fixed_3sigma_at_low_bits():
    X, _ = _data(anisotropic=False)
    qz = RotSQQuantizer(bits=1)
    qz.fit(X)
    assert qz.alpha_ < 2.0   # MSE-optimal 1-bit half-range is ~0.8 sigma-ish, not 3


def test_rabitq_estimator_unbiased_and_sharpens_with_bits():
    X, q = _data(n=4000, d=128, nq=20, anisotropic=False, seed=3)
    corr = []
    for bits in (1, 4):
        qz = RaBitQQuantizer(bits=bits)
        qz.fit(X)
        codes = qz.encode(X)
        est = ((q @ codes.P) @ (codes.v.astype(np.float32) * 0.5).T) * codes.factors[None, :]
        true = q @ (X - qz._c).T          # the estimator targets q.(x-c)
        assert abs(np.mean(est - true)) < 5e-3, bits
        corr.append(np.corrcoef(est.ravel(), true.ravel())[0, 1])
    assert corr[0] > 0.7 and corr[1] > 0.97 and corr[1] > corr[0], corr


def test_memory_accounting():
    d = 96
    assert SQQuantizer(4).bits_per_vec(d) == 4 * d
    assert RotSQQuantizer(2).bits_per_vec(d) == 2 * d
    assert RaBitQQuantizer(3).bits_per_vec(d) == 3 * d
    assert LeanVecQuantizer(0.5, bits=4).bits_per_vec(d) == 4 * 48
    for c in (1, 2, 4):
        pq = PQQuantizer(bits_per_dim=c, nbits=8)
        assert abs(pq.bits_per_vec(d) - c * d) <= 8, (c, pq.bits_per_vec(d))
    assert IVFPQQuantizer(nlist=256, M=12, nbits=8).bits_per_vec(d) == 12 * 8 + 8


def test_memory_scales_with_retained_dims():
    # same bits_per_dim knob at 50% retention must halve the memory
    for d_full in (384, 768, 1024):
        for c in (1, 2, 4):
            full = PQQuantizer(bits_per_dim=c).bits_per_vec(d_full)
            half = PQQuantizer(bits_per_dim=c).bits_per_vec(d_full // 2)
            assert 0.4 < half / full < 0.6, (d_full, c, full, half)


def test_pq_budget_independent_of_divisibility():
    # 691 is prime: the old divisor snapping collapsed M to 1 here.
    for d in (96, 192, 268, 345, 384, 691, 768):
        for c in (1, 2, 4):
            M = resolve_num_subvectors(d, None, c, 8)
            assert abs(M * 8 - c * d) <= 8, (d, c, M)
    assert pad_to_multiple(np.ones((2, 7), np.float32), 3).shape == (2, 9)


def test_pq_odd_dimension_recall_unaffected_by_padding():
    pytest.importorskip("faiss")
    X, q = _data(n=3000, d=97)
    assert _recall(q, X, PQQuantizer(bits_per_dim=4, nbits=8)) > 0.45


@pytest.mark.parametrize("make", [
    lambda: PQQuantizer(bits_per_dim=4, nbits=8),
    lambda: OPQQuantizer(bits_per_dim=4, nbits=8),
    lambda: IVFPQQuantizer(nlist=16, bits_per_dim=4, nbits=8),
])
def test_pq_family_reasonable_recall(make):
    pytest.importorskip("faiss")
    X, q = _data(n=4000)
    assert _recall(q, X, make()) > 0.5


def test_pq_recall_monotone_in_budget():
    pytest.importorskip("faiss")
    X, q = _data(n=4000)
    r = [_recall(q, X, PQQuantizer(bits_per_dim=c, nbits=8)) for c in (1, 2, 4)]
    assert r[0] <= r[1] + 0.02 <= r[2] + 0.04, r


def test_leanvec_improves_with_bits():
    X, q = _data()
    r = [_recall(q, X, LeanVecQuantizer(0.5, bits=b)) for b in (2, 4, 8)]
    assert r[0] <= r[1] + 0.02 <= r[2] + 0.04, r


def test_recall_truncates_ground_truth_to_k():
    """Regression: recall@k must compare top-k with top-k, not with top-max_k."""
    from experiments.multi_quantizer_eval import _recall
    gt = np.arange(100)[None, :]                 # exact ranking 0..99
    retrieved = np.arange(10, 110)[None, :]      # misses the true top-10 completely
    assert _recall(retrieved, gt, 10) == 0.0     # old code returned 1.0
    assert _recall(retrieved, gt, 100) == 0.9
    assert _recall(gt.copy(), gt, 10) == 1.0


def test_leanvec_full_rank_high_bits_is_near_lossless_with_large_mean():
    """Regression: centring the query used to add a doc-dependent bias."""
    X, q = _data(anisotropic=True)
    X = X + 2.0 / np.sqrt(X.shape[1])               # large common mean component
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    q = q + 2.0 / np.sqrt(q.shape[1])
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    assert _recall(q, X, LeanVecQuantizer(d_out_frac=1.0, bits=8)) > 0.95


def test_add_recalls_full_space_vs_slice_space():
    from experiments.multi_quantizer_eval import _add_recalls
    gt_slice = np.arange(10)[None, :]
    gt_full = np.arange(5, 15)[None, :]          # slicing changed half the neighbours
    res = {}
    _add_recalls(res, gt_slice.copy(), gt_slice, gt_full, [10])
    assert res["recall_slice@10"] == 1.0         # perfect fidelity inside the sliced space
    assert res["recall@10"] == 0.5               # but half the true neighbours were lost


def test_drop_self_and_exact_topk_exclude_self():
    from experiments.multi_quantizer_eval import _drop_self, _exact_topk
    rng = np.random.default_rng(0)
    C = rng.normal(size=(50, 8)).astype(np.float32)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    Q = C[:5].copy()                      # queries identical to docs 0..4
    self_idx = np.arange(5)
    top = _exact_topk(Q, C, 10, self_idx=self_idx)
    assert all(top[i, 0] != i and i not in top[i] for i in range(5))
    raw = _exact_topk(Q, C, 11)
    assert (raw[:, 0] == np.arange(5)).all()
    assert (_drop_self(raw, self_idx, 10) == top).all()


def test_pca_slice_branch_and_attribution_error():
    import pytest
    from experiments.multi_quantizer_eval import _apply_slice
    rng = np.random.default_rng(0)
    C = rng.normal(size=(200, 16)).astype(np.float32); Q = rng.normal(size=(5, 16)).astype(np.float32)
    c, q = _apply_slice(C, Q, "pca", 50)
    assert c.shape == (200, 8) and q.shape == (5, 8)
    with pytest.raises(NotImplementedError):
        _apply_slice(C, Q, "attribution", 50)


def test_pca_projection_preserves_inner_products_in_subspace():
    from experiments.multi_quantizer_eval import _apply_slice
    rng = np.random.default_rng(1)
    base = rng.normal(size=(500, 4)) @ rng.normal(size=(4, 16)) + 3.0   # rank-4 + big mean
    C = base.astype(np.float32); Q = C[:5]
    c, q = _apply_slice(C, Q, "pca", 50)
    full = Q @ C.T; proj = q @ c.T
    assert np.corrcoef(full.ravel(), proj.ravel())[0, 1] > 0.99
