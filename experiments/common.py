from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from index import benchmark_qps, brute_force_ground_truth, build_index, recall_at_k, result_record, search
from slicing import (
    SliceResult,
    apply_index_subset,
    attribution_slice,
    pca_slice,
    prefix_slice,
    random_slice,
    suffix_slice,
    variance_slice,
)


DATASET_DEFAULTS = {
    "fiqa": {"corpus": 6000, "queries": 300},
    "trec-covid": {"corpus": 5000, "queries": 250},
    "quora": {"corpus": 8000, "queries": 400},
    "nfcorpus": {"corpus": 5000, "queries": 400},
    "arguana": {"corpus": 6000, "queries": 400},
    "scidocs": {"corpus": 10000, "queries": 400},
}

RETENTION_P_VALUES = [50, 60, 70, 80, 90, 95, 100]
QUANTIZATION_BITS = [1, 2, 4, 8]
TOP_KS = [10, 50, 100]


def parse_args(default_out: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["fiqa", "trec-covid", "quora", "nfcorpus", "arguana", "scidocs"],
    )
    parser.add_argument(
        "--model",
        default="jinaai/jina-embeddings-v3",
        help="HF/SentenceTransformers model id for embeddings; controls cache subfolder + synthetic dim heuristics.",
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=None,
        help="Override embedding dimension for synthetic data when a model is not recognized.",
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out", default=default_out)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def _model_slug(model: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip())
    s = s.replace("/", "__")
    return s or "model"


def _infer_synthetic_dim(model: str) -> int | None:
    m = model.lower()
    if ("jina" in m and "v3" in m) or ("cohere" in m):
        return 1024
    if "e5-small" in m:
        return 384
    if "e5-base" in m:
        return 768
    if "e5-large" in m:
        return 1024
    return None


def _resolve_embed_dim(model: str, override: int | None) -> int:
    if override is not None:
        return int(override)
    inferred = _infer_synthetic_dim(model)
    if inferred is not None:
        return inferred
    raise ValueError(
        f"Unknown model '{model}' for synthetic dim inference. "
        f"Pass --embed-dim explicitly, or add a rule in experiments/common._infer_synthetic_dim()."
    )


def _embed_dir(model: str) -> Path:
    return Path("data/embeddings") / _model_slug(model)


def _dataset_paths(dataset: str, model: str) -> Tuple[Path, Path]:
    base = _embed_dir(model)
    return base / f"{dataset}_corpus.npy", base / f"{dataset}_queries.npy"


def _synthetic_embeddings(dataset: str, seed: int, embed_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    if dataset not in DATASET_DEFAULTS:
        raise ValueError(f"Unknown dataset '{dataset}' for synthetic generation")
    cfg = DATASET_DEFAULTS[dataset]
    rng = np.random.default_rng(seed)
    corpus = rng.normal(size=(cfg["corpus"], embed_dim)).astype(np.float32)
    queries = rng.normal(size=(cfg["queries"], embed_dim)).astype(np.float32)
    return corpus, queries


def load_or_generate_embeddings(
    dataset: str,
    seed: int,
    model: str,
    embed_dim: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    dim = _resolve_embed_dim(model, embed_dim)
    corpus_path, queries_path = _dataset_paths(dataset, model)
    if corpus_path.exists() and queries_path.exists():
        return np.load(corpus_path), np.load(queries_path)
    corpus, queries = _synthetic_embeddings(dataset, seed=seed, embed_dim=dim)
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(corpus_path, corpus)
    np.save(queries_path, queries)
    return corpus, queries


def run_eval(
    dataset: str,
    corpus: np.ndarray,
    queries: np.ndarray,
    corpus_slice: SliceResult,
    query_slice: SliceResult,
    retention_pct: float,
    slicing_method: str,
    qb: int,
    run: int,
    k: int,
) -> Dict[str, float | int | str]:
    gt = brute_force_ground_truth(corpus_slice.vectors, query_slice.vectors, k=k)
    index = build_index(corpus_slice.vectors, qb=qb)
    result = search(query_slice.vectors, index=index, k=k, qb_query=4)
    rec = recall_at_k(result, gt, k=k)
    qps = benchmark_qps(query_slice.vectors, index=index, k=k, qb_query=4)
    return result_record(
        dataset=dataset,
        slicing_method=slicing_method,
        retention_pct=retention_pct,
        quantization_bits=qb,
        k=k,
        run=run,
        recall=rec,
        qps=qps,
        dims=corpus.shape[1],
    )


def make_proxy_pairs(x: np.ndarray, seed: int, pair_count: int = 1000):
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    pairs = []
    for _ in range(pair_count):
        i, j = rng.integers(0, n, size=2)
        label = float(np.dot(x[i], x[j]) > 0)
        pairs.append((int(i), int(j), label))
    return pairs


def get_slice(method: str, corpus: np.ndarray, queries: np.ndarray, p: float, seed: int):
    if method == "none":
        idx = np.arange(corpus.shape[1], dtype=np.int32)
        return SliceResult(corpus, idx), SliceResult(queries, idx)
    if method == "prefix":
        c = prefix_slice(corpus, p=p)
        q = SliceResult(apply_index_subset(queries, c.indices), c.indices)
        return c, q
    if method == "suffix":
        c = suffix_slice(corpus, p=p)
        q = SliceResult(apply_index_subset(queries, c.indices), c.indices)
        return c, q
    if method == "random":
        c = random_slice(corpus, p=p, seed=seed)
        q = SliceResult(apply_index_subset(queries, c.indices), c.indices)
        return c, q
    if method == "variance":
        c = variance_slice(corpus, p=p)
        q = SliceResult(apply_index_subset(queries, c.indices), c.indices)
        return c, q
    if method == "pca":
        return pca_slice(corpus, queries, p=p, random_state=seed)
    if method == "attribution":
        pairs = make_proxy_pairs(corpus, seed=seed)
        c = attribution_slice(corpus, pairs=pairs, p=p)
        q = SliceResult(apply_index_subset(queries, c.indices), c.indices)
        return c, q
    raise ValueError(f"Unknown method: {method}")


def save_json(records: List[Dict[str, float | int | str]], out_path: str) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


def progress_iter(total_items: int):
    return tqdm(total=total_items, desc="Experiment runs")
