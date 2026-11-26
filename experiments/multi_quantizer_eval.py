"""
experiments/multi_quantizer_eval.py
====================================
Multi-quantizer × dimensionality-reduction experiment.

Research question
-----------------
Does the asymmetry observed for OSQ — quantization bit-width dominates recall
while dimension reduction is substantially cheaper — generalise to other
quantizer families: SQ, RotSQ, RaBitQ, PQ, IVFPQ, OPQ, LeanVec?

Experimental design
-------------------
For each combination of (quantizer, slicing_method, retention_pct, model, dataset)
we run brute-force ANN recall vs float32 ground truth on the same sliced+normalised
space and record:

  {dataset, model, quantizer, quantizer_config, slicing_method, retention_pct,
   d_retained, bits_per_vec, bits_per_dim_equiv, recall@10, recall@50, recall@100,
   fit_time_s, search_time_s}

``bits_per_vec`` is the common comparison axis across quantizers.

Usage (from repo root)
----------------------
# Smoke test
python -m experiments.multi_quantizer_eval --datasets fiqa --models jina --n-query 100

# Only numpy-only quantizers (no faiss needed)
python -m experiments.multi_quantizer_eval --quantizers OSQ SQ RotSQ RaBitQ

# Full run
python -m experiments.multi_quantizer_eval --out results/multi_quantizer_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Repo-root imports
from slicing import (
    SliceResult,
    attribution_slice,
    pca_slice,
    prefix_slice,
    random_slice,
    suffix_slice,
    variance_slice,
)
from experiments.common import load_or_generate_embeddings

# Model registry (same as other experiment scripts in this repo)
MODEL_SLUG: Dict[str, str] = {
    "e5":    "intfloat_e5-small-v2",
    "gte":   "Alibaba-NLP_gte-base-en-v1.5",
    "jina":  "jinaai_jina-embeddings-v3",
    "nomic": "nomic-ai_nomic-embed-text-v1.5",
    "arctic": "Snowflake_arctic-embed",
    "bge": "BAAI_bge-large-en-v1.5",
    # controlled isotropy interventions on E5-small-v2 (see experiments/isotropy_predictor.py)
    "e5-center": "intfloat_e5-small-v2_center",
    "e5-abtt10": "intfloat_e5-small-v2_abtt10",
    "e5-whiten": "intfloat_e5-small-v2_whiten",
}
MODEL_FULL_NAME: Dict[str, str] = {
    "e5":    "intfloat/e5-small-v2",
    "gte":   "Alibaba-NLP/gte-base-en-v1.5",
    "jina":  "jinaai/jina-embeddings-v3",
    "nomic": "nomic-ai/nomic-embed-text-v1.5",
    "bge": "BAAI/bge-large-en-v1.5",
    "arctic": "Snowflake/arctic-embed",   # imported from ES qa/vector .data (exact variant unrecorded)
    "e5-center": "intfloat/e5-small-v2+center",
    "e5-abtt10": "intfloat/e5-small-v2+abtt10",
    "e5-whiten": "intfloat/e5-small-v2+whiten",
}
from quantizers import (
    IVFPQQuantizer,
    LeanVecQuantizer,
    OPQQuantizer,
    OSQQuantizer,
    PQQuantizer,
    QuantizerBase,
    RaBitQQuantizer,
    RotSQQuantizer,
    SQQuantizer,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATASETS = ["fiqa", "trec-covid", "quora", "nfcorpus", "arguana", "scidocs"]
SLICING_METHODS = ["none", "prefix", "suffix", "random", "variance"]
RETENTION_LEVELS = [50, 70, 90, 100]
KS = [10, 50, 100]
N_QUERY_DEFAULT = 300
RESULTS_DIR = Path("results")

# ---------------------------------------------------------------------------
# Quantizer grid
# ---------------------------------------------------------------------------

ALL_QUANTIZERS = ["OSQ", "SQ", "LVQ", "RotSQ", "RaBitQ", "PQ", "IVFPQ", "OPQ", "LeanVec"]
DEFAULT_QUANTIZERS = ["OSQ", "SQ", "RotSQ", "RaBitQ", "PQ", "OPQ", "LeanVec"]

# Operating points shared by every family, in bits per *retained* dimension.
# Memory of a configuration is  bits_per_dim * d_retained  for all families, so
# (quantizer, retention) cells are comparable on the bits_per_vec axis exactly
# like the OSQ (b, p) grid.
BITS_PER_DIM = (1, 2, 4)


def _build_quantizer_grid(
    quantizer_names: List[str],
    use_ivf: bool = False,
    osq_query_bits=None,
) -> Dict[str, List[QuantizerBase]]:
    """
    Quantizer sweep.  Every family is instantiated at BITS_PER_DIM (1, 2, 4) bits
    per retained dimension:

      scalar     OSQ / SQ / LVQ / RotSQ / RaBitQ   bits = 1, 2, 4
      PQ family  PQ / IVFPQ / OPQ                  M*nbits ~= c*d, nbits=8
                 (M snapped to a divisor of d; realised bits_per_vec reported)
      LeanVec    d_out = d/2, LVQ bits = 2c        memory = c*d

    ``bits_per_vec`` is recorded per record, so matched-memory comparisons are
    done on the realised value, not on the nominal one.
    """
    full_grid: Dict[str, List[QuantizerBase]] = {
        "OSQ":     [OSQQuantizer(bits=b, use_ivf=use_ivf, query_bits=osq_query_bits) for b in BITS_PER_DIM],
        "SQ":      [SQQuantizer(bits=b, scope="dim") for b in BITS_PER_DIM],
        "LVQ":     [SQQuantizer(bits=b, scope="vector") for b in BITS_PER_DIM],
        "RotSQ":   [RotSQQuantizer(bits=b) for b in BITS_PER_DIM],
        "RaBitQ":  [RaBitQQuantizer(bits=b) for b in BITS_PER_DIM],
        "PQ":      [PQQuantizer(bits_per_dim=c, nbits=8) for c in BITS_PER_DIM],
        "IVFPQ":   [IVFPQQuantizer(nlist=256, bits_per_dim=c, nbits=8) for c in BITS_PER_DIM],
        "OPQ":     [OPQQuantizer(bits_per_dim=c, nbits=8) for c in BITS_PER_DIM],
        "LeanVec": [LeanVecQuantizer(d_out_frac=0.5, bits=2 * c) for c in BITS_PER_DIM],
    }
    return {k: v for k, v in full_grid.items() if k in quantizer_names}


# ---------------------------------------------------------------------------
# Slicing helpers
# ---------------------------------------------------------------------------

def _apply_slice(
    corpus: np.ndarray,
    queries: np.ndarray,
    method: str,
    retention_pct: int,
    seed: int = 13,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (corpus_sliced, queries_sliced) using corpus-derived indices."""
    p = float(retention_pct)
    if retention_pct >= 100 or method == "none":
        return corpus, queries

    if method == "prefix":
        r = prefix_slice(corpus, p)
    elif method == "suffix":
        r = suffix_slice(corpus, p)
    elif method == "random":
        r = random_slice(corpus, p, seed=seed)
    elif method == "variance":
        r = variance_slice(corpus, p)
    elif method == "pca":
        # Orthogonal projection onto the top-k principal directions of the corpus (fit on the
        # corpus only).  UNCENTRED: x @ W.T, so inner products inside the subspace are exactly
        # preserved (centring would silently change the similarity being searched).
        from sklearn.decomposition import PCA
        k = max(1, int(round(corpus.shape[1] * p / 100.0)))
        W = PCA(n_components=k, random_state=0, svd_solver="randomized").fit(corpus).components_.astype(np.float32)
        return (corpus @ W.T).astype(np.float32), (queries @ W.T).astype(np.float32)
    elif method == "attribution":
        raise NotImplementedError(
            "attribution slicing needs (query, doc, relevance) triples and is not part of "
            "the multi-quantizer protocol; it used to silently fall back to variance slicing.")
    else:
        raise ValueError(f"Unknown slicing method: {method!r}")

    c_sliced = r.vectors
    if r.projector is not None:
        # PCA: project queries with the same fitted projector
        q_sliced = r.projector.transform(queries).astype(np.float32)
    elif r.indices is not None:
        q_sliced = queries[:, r.indices]
    else:
        q_sliced = queries

    return c_sliced, q_sliced


def _normalise(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (X / norms).astype(np.float32)


# ---------------------------------------------------------------------------
# Recall evaluation
# ---------------------------------------------------------------------------

_self_cache: dict = {}


def self_match_index(dataset: str, n_query: int) -> np.ndarray:
    """
    Corpus row of each query's own document (-1 if none).  In ArguAna the query *is* a
    corpus document (identical id AND identical text); retrieving it is trivial and BEIR
    ignores it.  Matches are accepted only when id AND text agree: in FiQA, ids merely
    collide numerically (621 shared ids, 0 identical texts), and those must not be
    dropped.  Queries follow qrels order (as stored in the embedding files).
    """
    if dataset not in _self_cache:
        from analysis.multi_quantizer_ndcg import _graded_qrels
        from experiments.downstream_retrieval import BEIR_ALIAS, BEIR_DATA
        corpus_ids, qids, _ = _graded_qrels(dataset)
        d = BEIR_DATA / BEIR_ALIAS[dataset]
        pos = {c: i for i, c in enumerate(corpus_ids)}
        qtext = {}
        for l in open(d / "queries.jsonl", encoding="utf-8"):
            j = json.loads(l); qtext[j["_id"]] = j["text"].strip()
        want = {c: qtext[c] for c in qids if c in pos}
        ctext = {}
        for l in open(d / "corpus.jsonl", encoding="utf-8"):
            j = json.loads(l)
            if j["_id"] in want:
                ctext[j["_id"]] = j.get("text", "").strip()
        _self_cache[dataset] = np.array(
            [pos[q] if (q in want and ctext.get(q) == want[q]) else -1 for q in qids], dtype=np.int64)
    return _self_cache[dataset][:n_query]


def _drop_self(topk: np.ndarray, self_idx: np.ndarray | None, k: int) -> np.ndarray:
    """Remove each query's own corpus row from its ranked list and keep the first k."""
    if self_idx is None or not (self_idx >= 0).any():
        return topk[:, :k]
    out = np.empty((len(topk), k), dtype=topk.dtype)
    for i in range(len(topk)):
        row = topk[i]
        row = row[row != self_idx[i]]
        out[i] = row[:k]
    return out


def _exact_topk(queries: np.ndarray, corpus: np.ndarray, k: int,
                self_idx: np.ndarray | None = None) -> np.ndarray:
    k = min(k, corpus.shape[0] - 1)
    scores = queries @ corpus.T   # (nq, n)
    if self_idx is not None:
        m = self_idx >= 0
        scores[np.nonzero(m)[0], self_idx[m]] = -np.inf
    top_k = np.argpartition(-scores, k, axis=1)[:, :k]
    for i in range(len(queries)):
        top_k[i] = top_k[i][np.argsort(-scores[i, top_k[i]])]
    return top_k.astype(np.int64)


def _recall(retrieved: np.ndarray, gt: np.ndarray, k: int) -> float:
    """
    recall@k = |top-k retrieved  ∩  top-k exact| / k, averaged over queries.

    ``gt`` may hold more than k columns (it is computed once at max_k); both
    sides are truncated to k.  (A previous version compared the top-k retrieved
    against the *full* max_k ground truth, which inflates recall@k for k < max_k
    -- e.g. recall@10 was "top-10 retrieved inside true top-100".)
    """
    nq = len(retrieved)
    return float(np.mean([
        len(set(retrieved[i, :k].tolist()) & set(gt[i, :k].tolist())) / k
        for i in range(nq)
    ]))


# ---------------------------------------------------------------------------
# Per-quantizer evaluation
# ---------------------------------------------------------------------------

def _add_recalls(result: Dict[str, Any], retrieved: np.ndarray, gt_slice: np.ndarray,
                 gt_full: np.ndarray | None, ks: List[int]) -> None:
    """
    recall@k          vs exact float32 neighbours in the FULL (unsliced) space
                      -> charges slicing information loss *and* quantization error
                      (primary metric; falls back to slice-space truth if gt_full is None)
    recall_slice@k    vs exact float32 neighbours in the same sliced space
                      -> quantization fidelity only (the main paper's "ANN fidelity")
    """
    for k in ks:
        result[f"recall_slice@{k}"] = round(_recall(retrieved, gt_slice, k), 4)
        ref = gt_full if gt_full is not None else gt_slice
        result[f"recall@{k}"] = round(_recall(retrieved, ref, k), 4)


def _eval_quantizer(
    quantizer: QuantizerBase,
    corpus: np.ndarray,
    queries: np.ndarray,
    gt: np.ndarray,
    ks: List[int],
    gt_full: np.ndarray | None = None,
    self_idx: np.ndarray | None = None,
) -> Dict[str, Any]:
    d = corpus.shape[1]
    t0 = time.perf_counter()
    try:
        quantizer.fit(corpus)
        codes = quantizer.encode(corpus)
        fit_time = time.perf_counter() - t0
    except Exception as exc:
        return {"error": str(exc), "fit_time_s": round(time.perf_counter() - t0, 3)}

    bpv = quantizer.bits_per_vec(d)
    result: Dict[str, Any] = {
        "bits_per_vec": bpv,
        "bits_per_dim_equiv": bpv / d,
        "fit_time_s": round(fit_time, 3),
    }

    max_k = max(ks)
    try:
        t1 = time.perf_counter()
        extra = 1 if (self_idx is not None and (self_idx >= 0).any()) else 0
        top_k_all = quantizer.search(queries, codes, k=min(max_k + extra, len(corpus)))
        top_k_all = _drop_self(top_k_all, self_idx, max_k)
        result["search_time_s"] = round(time.perf_counter() - t1, 3)
    except Exception as exc:
        result["error"] = str(exc)
        return result

    _add_recalls(result, top_k_all, gt, gt_full, ks)
    result["_topk"] = top_k_all
    return result


def topk_name(dataset, model_key, q_name, qi, method, ret, tag="") -> str:
    t = f"__{tag}" if tag else ""
    return f"{dataset}__{model_key}__{q_name}{qi}__{method}__{ret}{t}.npy"


def make_tag(n_query, max_corpus, seed, osq_mode, matched_only=False) -> str:
    """Everything that changes a cell's value but is not in the (dataset, model, cell) key."""
    return f"nq{n_query}-mc{max_corpus or 'all'}-s{seed}-{osq_mode}"


def isotropy_stats(X_norm: np.ndarray, prefix: str, n: int = 20000) -> Dict[str, float]:
    """Isotropy statistics of a (normalised) space on a fixed 20k-row subsample:
    iso_idx (mean/max eigenvalue), eff_rank (participation ratio / d), mean_energy
    (|mean|^2 / mean |x|^2), coord_cv, top10_coord (variance share of the top 10% coordinates)."""
    from experiments.isotropy_predictor import stats
    sub = X_norm if len(X_norm) <= n else X_norm[np.sort(np.random.default_rng(0).choice(len(X_norm), n, replace=False))]
    return {f"{prefix}_{k}": round(float(v), 5) for k, v in stats(sub).items() if k != "d"}


class TimeBudgetExceeded(Exception):
    """Raised when --time-budget is used up; the run is resumable."""


# ---------------------------------------------------------------------------
# Per-dataset × model loop
# ---------------------------------------------------------------------------

def run_dataset_model(
    dataset: str,
    model: str,
    model_key: str,
    quantizer_grid: Dict[str, List[QuantizerBase]],
    slicing_methods: List[str],
    retention_levels: List[int],
    ks: List[int],
    n_query: int,
    max_corpus: int | None = None,
    seed: int = 13,
    done: set | None = None,
    emit=None,
    deadline: float | None = None,
    topk_dir: Path | None = None,
    matched_only: bool = False,
    tag: str = "",
    fp32_only: bool = False,
    **load_kwargs,
) -> List[Dict]:
    try:
        corpus_full, queries_full = load_or_generate_embeddings(
            dataset, seed, model, **load_kwargs
        )
    except Exception as exc:
        print(f"  [SKIP] {dataset}/{model}: {exc}")
        return []

    corpus_full = corpus_full.astype(np.float32)
    queries_full = queries_full[:n_query].astype(np.float32)
    if max_corpus is not None and len(corpus_full) > max_corpus:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(corpus_full), size=max_corpus, replace=False))
        corpus_full = corpus_full[idx]
        sub_map = {int(o): n for n, o in enumerate(idx)}
    else:
        sub_map = None
    try:
        self_idx = self_match_index(dataset, len(queries_full))
        if sub_map is not None:
            self_idx = np.array([sub_map.get(int(j), -1) if j >= 0 else -1 for j in self_idx])
        if len(self_idx) != len(queries_full):
            raise ValueError(f"query count {len(queries_full)} != qrels count {len(self_idx)}")
    except (FileNotFoundError, KeyError):
        self_idx = None      # no BEIR files for this dataset: cannot detect self matches
    n_self = 0 if self_idx is None else int((self_idx >= 0).sum())
    print(f"  corpus={corpus_full.shape}  nq={len(queries_full)}  self-matches excluded={n_self}")

    records: List[Dict] = []
    errors: List[Dict] = []
    max_k = max(ks)
    # Exact float32 neighbours in the full, unsliced space: the common reference
    # that makes slicing, quantization and PCA-style reduction directly comparable.
    cn_full, qn_full = _normalise(corpus_full), _normalise(queries_full)
    gt_full = _exact_topk(qn_full, cn_full, k=max_k, self_idx=self_idx)
    iso_full = isotropy_stats(cn_full, "iso_full")
    del cn_full, qn_full

    done = done if done is not None else set()
    for method in slicing_methods:
        for ret in retention_levels:
            if (method == "none") != (ret == 100):
                continue    # none <=> 100% retention; other cells are duplicates
            todo = [(q_name, qi, quantizer)
                    for q_name, q_list in quantizer_grid.items()
                    for qi, quantizer in enumerate(q_list)
                    if (dataset, model_key, q_name, qi, method, ret, tag) not in done
                    and (not matched_only or (ret == 100 and qi in (0, 1)) or (ret == 50 and qi in (1, 2)))]
            if fp32_only:
                todo = []
            fp32_key = (dataset, model_key, "FP32", 0, method, ret, tag)
            need_fp32 = fp32_key not in done
            if not todo and not need_fp32:
                continue
            if deadline is not None and time.time() > deadline:
                raise TimeBudgetExceeded()
            c_sliced, q_sliced = _apply_slice(
                corpus_full, queries_full, method, ret, seed=seed
            )
            c_norm = _normalise(c_sliced)
            q_norm = _normalise(q_sliced)
            d_retained = c_norm.shape[1]
            iso = {**iso_full, **isotropy_stats(c_norm, "iso_slice")}
            gt = _exact_topk(q_norm, c_norm, k=max_k, self_idx=self_idx)

            if need_fp32:
                # slicing-only ceiling: exact float32 search on the sliced space
                ref = {"bits_per_vec": 32.0 * d_retained, "bits_per_dim_equiv": 32.0,
                       "fit_time_s": 0.0, "search_time_s": None}
                _add_recalls(ref, gt, gt, gt_full, ks)
                rec = {"dataset": dataset, "model": model, "model_key": model_key,
                       "quantizer": "FP32", "grid_idx": 0, "settings": tag, "quantizer_config": "fp32",
                       "quantizer_label": "FP32 (sliced)", "slicing_method": method,
                       "retention_pct": ret, "d_retained": d_retained,
                       "n_corpus": int(len(c_norm)), "n_query": int(len(q_norm)),
                       **iso, **{k: v for k, v in ref.items()}}
                if topk_dir is not None:
                    topk_dir.mkdir(parents=True, exist_ok=True)
                    np.save(topk_dir / topk_name(dataset, model_key, "FP32", 0, method, ret, tag),
                            gt.astype(np.int32))
                records.append(rec)
                if emit is not None:
                    emit(rec)

            for q_name, qi, quantizer in todo:
                if deadline is not None and time.time() > deadline:
                    raise TimeBudgetExceeded()
                label = f"{q_name}/{quantizer.config_str()}"
                print(f"    [{method:9s} {ret:3d}%]  {label:<26s} ", end="", flush=True)

                ev = _eval_quantizer(quantizer, c_norm, q_norm, gt, ks, gt_full=gt_full,
                                     self_idx=self_idx)
                topk = ev.pop("_topk", None)
                if topk is not None and topk_dir is not None:
                    topk_dir.mkdir(parents=True, exist_ok=True)
                    np.save(topk_dir / topk_name(dataset, model_key, q_name, qi, method, ret, tag),
                            topk.astype(np.int32))
                if "error" in ev:
                    print(f"ERROR: {ev['error']}")
                    errors.append({"dataset": dataset, "model_key": model_key, "quantizer": q_name,
                                   "grid_idx": qi, "slicing_method": method, "retention_pct": ret,
                                   "settings": tag, "error": ev["error"]})
                    continue

                recall_str = "  ".join(
                    f"R@{k}={ev.get(f'recall@{k}', float('nan')):.3f}" for k in ks
                )
                print(f"bpv={ev['bits_per_vec']:.0f}  {recall_str}"
                      f"  [fit={ev['fit_time_s']:.1f}s]", flush=True)

                rec = {
                    "dataset": dataset,
                    "model": model,
                    "model_key": model_key,
                    "quantizer": q_name,
                    "settings": tag,
                    "grid_idx": qi,
                    "quantizer_config": quantizer.config_str(),
                    "quantizer_label": quantizer.label(),
                    "slicing_method": method,
                    "retention_pct": ret,
                    "d_retained": d_retained,
                    "n_corpus": int(len(c_norm)),
                    "n_query": int(len(q_norm)),
                    **iso,
                    "bits_per_vec": ev["bits_per_vec"],
                    "bits_per_dim_equiv": ev["bits_per_dim_equiv"],
                    **{f"recall@{k}": ev.get(f"recall@{k}") for k in ks},
                    **{f"recall_slice@{k}": ev.get(f"recall_slice@{k}") for k in ks},
                    "fit_time_s": ev["fit_time_s"],
                    "search_time_s": ev.get("search_time_s"),
                }
                records.append(rec)
                if emit is not None:
                    emit(rec)

    if errors:
        err_path = Path("results") / "multi_quantizer_errors.json"
        prev = json.loads(err_path.read_text()) if err_path.exists() else []
        err_path.write_text(json.dumps(prev + errors, indent=1))
        print(f"  {len(errors)} cell(s) failed -> {err_path}")
    return records


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _print_summary(records: List[Dict], k: int = 10) -> None:
    from collections import defaultdict
    key = f"recall@{k}"
    grouped: Dict[tuple, List[float]] = defaultdict(list)
    for r in records:
        if r.get(key) is not None:
            grouped[(r["quantizer"], r["quantizer_config"],
                     r["slicing_method"], r["retention_pct"])].append(r[key])

    print(f"\n{'='*80}")
    print(f"SUMMARY — mean recall@{k} across datasets and models")
    print(f"{'='*80}")
    print(f"{'Quantizer':>20}  {'Config':>12}  {'Method':>10}  {'Ret':>4}  {'Recall':>8}")
    print("-" * 80)
    for (qname, qcfg, method, ret), vals in sorted(grouped.items()):
        print(f"{qname:>20}  {qcfg:>12}  {method:>10}  {ret:>3}%  {np.mean(vals):>8.4f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-quantizer × dimensionality-reduction study."
    )
    parser.add_argument("--models", nargs="+",
                        default=list(MODEL_SLUG.keys()),
                        choices=list(MODEL_SLUG.keys()))
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--quantizers", nargs="+",
                        default=DEFAULT_QUANTIZERS,
                        choices=ALL_QUANTIZERS,
                        help="Quantizers to evaluate.")
    parser.add_argument("--methods", nargs="+", default=SLICING_METHODS)
    parser.add_argument("--retention", nargs="+", type=int, default=RETENTION_LEVELS)
    parser.add_argument("--ks", nargs="+", type=int, default=KS)
    parser.add_argument("--n-query", type=int, default=N_QUERY_DEFAULT)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--use-ivf", action="store_true",
                        help="Run OSQ through the repo's hierarchical-k-means residual-OSQ index "
                             "(the pipeline of the main paper experiments; note it scores every "
                             "document, it does not prune).  Other quantizers are unaffected.")
    parser.add_argument("--osq-query", choices=["float", "policy"], default="float",
                        help="Brute-force OSQ query handling: 'float' = unquantized query "
                             "(same asymmetric protocol as all other quantizers; default), "
                             "'policy' = production policy (4-bit query for doc bits<=4).")
    parser.add_argument("--max-corpus", type=int, default=None,
                        help="Cap corpus size (random subsample). Useful for smoke tests "
                             "with the pure-Python OSQ brute-force loop (default: no cap).")
    parser.add_argument("--out", default=None)
    parser.add_argument("--matched-only", action="store_true",
                        help="Only evaluate cells that form matched-memory pairs "
                             "(bits b @100%% vs 2b @50%%): idx 0,1 at 100%%, idx 1,2 at 50%%. "
                             "Use for the expensive PQ family.")
    parser.add_argument("--topk-dir", default="results/multi_quantizer_topk",
                        help="Directory for the retrieved top-k id arrays of every cell, so "
                             "metrics (e.g. NDCG vs qrels) can be recomputed without rerunning.")
    parser.add_argument("--fp32-only", action="store_true",
                        help="Only record the exact-float32 slicing-only ceilings (cheap).")
    parser.add_argument("--resume", action="store_true",
                        help="Append to --out and skip cells already present (checkpointed "
                             "after every cell).")
    parser.add_argument("--time-budget", type=float, default=None,
                        help="Stop cleanly after this many seconds (exit code 3); rerun with "
                             "--resume to continue.")
    # GCP support (passed through to load_or_generate_embeddings)
    parser.add_argument("--gcp-bucket", default=None)
    parser.add_argument("--gcp-prefix", default=None)
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else RESULTS_DIR / "multi_quantizer_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print("Multi-Quantizer × Dimensionality Reduction Study")
    print(f"Models:     {args.models}")
    print(f"Datasets:   {args.datasets}")
    print(f"Quantizers: {args.quantizers}")
    print(f"Methods:    {args.methods}")
    print(f"Retention:  {args.retention}")
    print(f"OSQ mode:   {'hkmeans residual-OSQ (paper pipeline)' if args.use_ivf else 'exhaustive, query=' + args.osq_query}")
    print(f"Output:     {out_path}")
    print(f"{'='*70}\n")

    load_kwargs = {}
    if args.gcp_bucket:
        load_kwargs["gcp_bucket"] = args.gcp_bucket
    if args.gcp_prefix:
        load_kwargs["gcp_prefix"] = args.gcp_prefix

    all_records: List[Dict] = []
    if args.resume and out_path.exists():
        all_records = json.loads(out_path.read_text())
    osq_mode = "ivf" if args.use_ivf else args.osq_query
    tag = make_tag(args.n_query, args.max_corpus, args.seed, osq_mode, args.matched_only)
    done = {(r["dataset"], r["model_key"], r["quantizer"], r.get("grid_idx"),
             r["slicing_method"], r["retention_pct"], r.get("settings", "")) for r in all_records}
    deadline = time.time() + args.time_budget if args.time_budget else None

    def _emit(rec: Dict) -> None:
        all_records.append(rec)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_records, indent=1))
        tmp.replace(out_path)

    q_grid = _build_quantizer_grid(
        args.quantizers, use_ivf=args.use_ivf,
        osq_query_bits=None if args.osq_query == "float" else "policy",
    )

    try:
        for model_key in args.models:
            model = MODEL_FULL_NAME[model_key]
            print(f"\n{'─'*60}\nModel: {model}\n{'─'*60}")
            for dataset in args.datasets:
                print(f"\n  Dataset: {dataset}")
                run_dataset_model(
                    dataset=dataset,
                    model=model,
                    model_key=model_key,
                    quantizer_grid=q_grid,
                    slicing_methods=args.methods,
                    retention_levels=args.retention,
                    ks=args.ks,
                    n_query=args.n_query,
                    max_corpus=args.max_corpus,
                    seed=args.seed,
                    done=done,
                    emit=_emit,
                    deadline=deadline,
                    topk_dir=Path(args.topk_dir) if args.topk_dir else None,
                    matched_only=args.matched_only,
                    tag=tag,
                    fp32_only=args.fp32_only,
                    **load_kwargs,
                )
    except TimeBudgetExceeded:
        print(f"\nTime budget used up; {len(all_records)} records saved to {out_path}. "
              f"Rerun with --resume to continue.")
        sys.exit(3)

    _print_summary(all_records, k=args.ks[0])
    with out_path.open("w") as f:
        json.dump(all_records, f, indent=2)
    print(f"\nDone. {len(all_records)} records → {out_path}")


if __name__ == "__main__":
    main()
