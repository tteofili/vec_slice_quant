"""
Downstream retrieval metrics (NDCG@10, Recall@10 vs qrels) for
key (bits, retention, method) operating points.

This experiment addresses the reviewer concern that ANN recall fidelity
(recall vs exact search on the sliced space) might not align with retrieval
effectiveness (recall/NDCG vs relevance judgments).

We evaluate a representative subset of operating points and compare:
  - ANN recall fidelity (current paper metric)
  - BEIR retrieval recall@k (vs qrels)
  - NDCG@10 (vs qrels)

Usage (from repo root):
    python -m experiments.downstream_retrieval
    python -m experiments.downstream_retrieval --out results/downstream.json --model intfloat/e5-small-v2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

DATASETS = ["fiqa", "nfcorpus", "arguana", "scidocs"]  # quora excluded (522k docs, OOM for in-memory search)
EVAL_POINTS = [
    # (bits, retention_pct, method) — representative Pareto operating points
    (8,  100, "none"),          # full precision baseline
    (4,  100, "none"),          # 4-bit baseline
    (4,  90,  "random"),        # main recommendation point
    (4,  90,  "variance"),      # variance-weighted
    (4,  90,  "prefix"),        # structured truncation
    (4,  50,  "random"),        # aggressive dim reduction
    (2,  100, "none"),          # heavy quantization
    (2,  90,  "random"),        # combined compression
]

MODEL_SLUG = {
    "intfloat/e5-small-v2": "intfloat_e5-small-v2",
    "Alibaba-NLP/gte-base-en-v1.5": "Alibaba-NLP_gte-base-en-v1.5",
    "jinaai/jina-embeddings-v3": "jinaai_jina-embeddings-v3",
    "nomic-ai/nomic-embed-text-v1.5": "nomic-ai_nomic-embed-text-v1.5",
}
RESULTS_DIR = Path("results")


BEIR_DATA = Path("data/beir")
BEIR_ALIAS = {
    "fiqa": "fiqa", "trec-covid": "trec-covid-v2",
    "quora": "quora", "nfcorpus": "nfcorpus",
    "arguana": "arguana", "scidocs": "scidocs", "quora100k": "quora100k",
}


def _load_embeddings(dataset: str, model: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load corpus and query embeddings for a dataset/model pair."""
    emb_dir = Path("data/embeddings") / MODEL_SLUG[model]
    corpus = np.load(emb_dir / f"{dataset}_corpus.npy", mmap_mode="r")
    queries = np.load(emb_dir / f"{dataset}_queries.npy", mmap_mode="r")
    return corpus.astype(np.float32), queries.astype(np.float32)


def _load_ids_and_qrels(dataset: str) -> Tuple[List[str], List[str], Dict[str, Set[str]]]:
    """
    Load corpus ids (in corpus.jsonl order), test-split query ids (in
    queries-filtered-by-qrels order, matching prepare_embeddings), and qrels.
    This replicates the logic in data/beir_dataset.py::load_queries_only
    without requiring the beir package.
    """
    import csv, json as _json
    beir_name = BEIR_ALIAS[dataset]
    data_dir = BEIR_DATA / beir_name

    # Corpus ids in streaming order
    corpus_ids: List[str] = []
    with open(data_dir / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            corpus_ids.append(_json.loads(line)["_id"])

    # Load qrels
    qrels_raw: Dict[str, Dict[str, int]] = {}
    with open(data_dir / "qrels" / "test.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for row in reader:
            qid, cid, score = row[0], row[1], int(row[2])
            qrels_raw.setdefault(qid, {})[cid] = score

    # Query ids must match prepare_embeddings order, which uses:
    #   queries = {qid: text for qid in qrels if qid in queries}
    # i.e. iterates over qrels keys (insertion order in qrels.tsv) and
    # keeps those present in queries.jsonl.
    all_query_ids_set: Set[str] = set()
    with open(data_dir / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            all_query_ids_set.add(_json.loads(line)["_id"])

    # Iterate over qrels keys in insertion order (matches load_queries_only)
    query_ids = [qid for qid in qrels_raw if qid in all_query_ids_set]

    # Convert qrels to set form
    qrels: Dict[str, Set[str]] = {
        qid: {cid for cid, score in docs.items() if score > 0}
        for qid, docs in qrels_raw.items()
    }

    return corpus_ids, query_ids, qrels


def _slice_indices(corpus: np.ndarray, method: str, retention_pct: int,
                   seed: int = 13) -> Optional[np.ndarray]:
    """
    Compute the dimension indices to keep for a given method, derived from
    the CORPUS (so both corpus and queries use the same coordinates).
    Returns None if no slicing needed (full retention or 'none').
    """
    d = corpus.shape[1]
    k = max(1, int(d * retention_pct / 100))
    if retention_pct >= 100 or method == "none":
        return None
    if method == "prefix":
        return np.arange(k)
    if method == "suffix":
        return np.arange(d - k, d)
    if method == "random":
        rng = np.random.default_rng(seed)
        idx = rng.choice(d, size=k, replace=False)
        idx.sort()
        return idx
    if method == "variance":
        # Variance computed on corpus; same indices applied to queries
        var = corpus.var(axis=0)
        idx = np.argsort(var)[::-1][:k]
        idx.sort()
        return idx
    raise ValueError(f"Unknown method: {method}")


def _apply_slice(X: np.ndarray, idx: Optional[np.ndarray]) -> np.ndarray:
    """Apply precomputed slice indices (or return full matrix if idx is None)."""
    if idx is None:
        return X
    return X[:, idx]


def _exact_search(queries: np.ndarray, corpus: np.ndarray, k: int = 10) -> np.ndarray:
    """Brute-force inner-product search. Returns (nq, k) row indices."""
    scores = queries @ corpus.T  # (nq, nc)
    top_k = np.argpartition(-scores, k, axis=1)[:, :k]
    # sort within top-k
    for i in range(len(queries)):
        top_k[i] = top_k[i][np.argsort(-scores[i, top_k[i]])]
    return top_k.astype(np.int64)


def _ndcg_at_k(retrieved: np.ndarray, corpus_ids: List[str],
               query_ids: List[str], qrels: Dict[str, Set[str]], k: int = 10) -> float:
    """Compute mean NDCG@k over queries with at least one relevant document."""
    scores = []
    for qi, qid in enumerate(query_ids):
        rel = qrels.get(str(qid))
        if not rel:
            continue
        row = retrieved[qi, :k]
        pred_ids = [str(corpus_ids[int(j)]) for j in row]
        # DCG
        dcg = 0.0
        for rank, pid in enumerate(pred_ids, 1):
            if pid in rel:
                dcg += 1.0 / np.log2(rank + 1)
        # IDCG
        ideal = min(len(rel), k)
        idcg = sum(1.0 / np.log2(r + 1) for r in range(1, ideal + 1))
        scores.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(scores)) if scores else float("nan")


def _recall_vs_qrels(retrieved: np.ndarray, corpus_ids: List[str],
                     query_ids: List[str], qrels: Dict[str, Set[str]], k: int = 10) -> float:
    """Mean per-query recall@k vs qrels."""
    scores = []
    for qi, qid in enumerate(query_ids):
        rel = qrels.get(str(qid))
        if not rel:
            continue
        row = retrieved[qi, :k]
        pred_ids = {str(corpus_ids[int(j)]) for j in row}
        scores.append(len(pred_ids & rel) / max(len(rel), 1))
    return float(np.mean(scores)) if scores else float("nan")


def run_dataset_model(dataset: str, model: str, k: int = 10) -> List[dict]:
    """Run all EVAL_POINTS for one dataset/model pair."""
    try:
        corpus_emb, query_emb = _load_embeddings(dataset, model)
    except FileNotFoundError as e:
        print(f"  [SKIP] {dataset}/{model}: embeddings not found ({e})")
        return []

    try:
        corpus_ids, query_ids, qrels = _load_ids_and_qrels(dataset)
    except FileNotFoundError as e:
        print(f"  [SKIP] {dataset}: BEIR data not found ({e})")
        return []

    # Verify alignment
    if len(corpus_ids) != corpus_emb.shape[0]:
        print(f"  [SKIP] {dataset}: corpus size mismatch "
              f"(ids={len(corpus_ids)}, emb={corpus_emb.shape[0]})")
        return []
    if len(query_ids) != query_emb.shape[0]:
        print(f"  [SKIP] {dataset}: query size mismatch "
              f"(ids={len(query_ids)}, emb={query_emb.shape[0]})")
        return []

    results = []
    for bits, retention, method in EVAL_POINTS:
        # Compute indices from corpus, apply same indices to both corpus and queries
        idx = _slice_indices(corpus_emb, method, retention)
        c_sliced = _apply_slice(corpus_emb, idx)
        q_sliced = _apply_slice(query_emb, idx)
        # Normalise (OSQ operates on normalised vectors)
        cn = np.linalg.norm(c_sliced, axis=1, keepdims=True)
        qn = np.linalg.norm(q_sliced, axis=1, keepdims=True)
        cn = np.where(cn == 0, 1, cn)
        qn = np.where(qn == 0, 1, qn)
        c_norm = c_sliced / cn
        q_norm = q_sliced / qn

        retrieved = _exact_search(q_norm, c_norm, k=k)
        ndcg = _ndcg_at_k(retrieved, corpus_ids, query_ids, qrels, k=k)
        rec_qrels = _recall_vs_qrels(retrieved, corpus_ids, query_ids, qrels, k=k)

        results.append({
            "dataset": dataset,
            "model": model,
            "bits": bits,
            "retention_pct": retention,
            "method": method,
            "k": k,
            "ndcg_at_k": round(ndcg, 4) if not np.isnan(ndcg) else None,
            "recall_vs_qrels": round(rec_qrels, 4) if not np.isnan(rec_qrels) else None,
            "note": "exact search on sliced+normalised space (no OSQ quantization)"
        })
        print(f"    {dataset} {method:12s} {bits}b/{retention:3d}%  "
              f"NDCG@{k}={ndcg:.4f}  RecallQrels@{k}={rec_qrels:.4f}")

    return results


def run_all(model: str, k: int = 10) -> List[dict]:
    print(f"\n{'='*60}")
    print(f"Downstream retrieval metrics  model={model}  k={k}")
    print(f"{'='*60}")
    all_results = []
    for ds in DATASETS:
        print(f"\n  Dataset: {ds}")
        all_results += run_dataset_model(ds, model, k=k)
    return all_results


def _print_summary(results: List[dict]) -> None:
    """Print aggregate summary by (bits, retention, method)."""
    from collections import defaultdict
    grouped: Dict[tuple, List[dict]] = defaultdict(list)
    for r in results:
        grouped[(r["bits"], r["retention_pct"], r["method"])].append(r)

    print(f"\n{'='*72}")
    print("SUMMARY (mean across datasets)")
    print(f"{'Bits':>4}  {'Ret':>4}  {'Method':12}  "
          f"{'NDCG@10':>8}  {'Rec@10(qrels)':>14}")
    print("-" * 72)
    for (bits, ret, method), recs in sorted(grouped.items()):
        ndcg_vals = [r["ndcg_at_k"] for r in recs if r["ndcg_at_k"] is not None]
        rec_vals  = [r["recall_vs_qrels"] for r in recs if r["recall_vs_qrels"] is not None]
        ndcg_mean = float(np.mean(ndcg_vals)) if ndcg_vals else float("nan")
        rec_mean  = float(np.mean(rec_vals))  if rec_vals  else float("nan")
        print(f"{bits:>4}  {ret:>3}%  {method:12}  "
              f"{ndcg_mean:>8.4f}  {rec_mean:>14.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="intfloat/e5-small-v2",
                        choices=list(MODEL_SLUG))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default=None)
    parser.add_argument("--all-models", action="store_true")
    args = parser.parse_args()

    models = list(MODEL_SLUG) if args.all_models else [args.model]
    all_results = []
    for m in models:
        all_results += run_all(m, k=args.k)

    _print_summary(all_results)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults written to {args.out}")


if __name__ == "__main__":
    main()
