"""BEIR-aligned recall@k vs qrels using embedding row ordering from prepare_embeddings."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Sequence, Set, Tuple

import numpy as np


def resolve_qb_query(qb_doc: int) -> Tuple[int, str]:
    """
    Hybrid policy: doc bits <= 4 use query quantization at 4 bits; otherwise match doc bits.

    quantization_mode distinguishes asymmetric (doc qb != query qb) from symmetric (equal).
    """
    qb_doc = int(qb_doc)
    if qb_doc <= 4:
        qb_query = 4
        mode = "symmetric" if qb_doc == qb_query else "asymmetric"
    else:
        qb_query = qb_doc
        mode = "symmetric"
    return qb_query, mode


def _qrels_file(dataset: str, split: str) -> Path:
    from data.beir_dataset import beir_data_dir

    return beir_data_dir(dataset) / "qrels" / f"{split}.tsv"


def load_qrels_by_query(dataset: str, split: str = "test") -> Dict[str, Set[str]]:
    """query_id -> set of corpus doc ids with positive relevance."""
    path = _qrels_file(dataset, split)
    if not path.exists():
        return {}
    rel: MutableMapping[str, Set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8") as f:
        header = f.readline()
        if not header or "query-id" not in header:
            raise ValueError(f"Unexpected qrels header in {path}")
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3:
                qid, cid, score = parts[0], parts[1], parts[2]
                try:
                    if float(score) > 0:
                        rel[qid].add(cid)
                except ValueError:
                    rel[qid].add(cid)
    return dict(rel)


def load_beir_id_order(
    dataset: str, split: str = "test"
) -> Tuple[List[str], List[str]] | None:
    """Corpus and query string ids in the same order as prepare_embeddings / .npy rows."""
    try:
        from data.beir_dataset import DATASET_ALIASES, load_beir_split

        if dataset not in DATASET_ALIASES:
            return None
        corpus, queries, _ = load_beir_split(dataset, split=split)
        return list(corpus.keys()), list(queries.keys())
    except Exception:
        return None


def recall_at_k_vs_qrels(
    retrieved_doc_row_indices: np.ndarray,
    corpus_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, Set[str]],
    k: int,
) -> float | None:
    """
    Mean per-query recall: for each query, |pred ∩ relevant| / |relevant|.
    Queries with no positives in qrels are skipped. Returns None if misaligned lengths.
    """
    ret = np.asarray(retrieved_doc_row_indices, dtype=np.int64)
    if ret.ndim != 2:
        return None
    nq, kk = ret.shape
    kk = min(int(k), kk)
    if nq != len(query_ids):
        return None

    scores: List[float] = []
    for qi in range(nq):
        qid = str(query_ids[qi])
        rel = qrels.get(qid)
        if not rel:
            continue
        row = ret[qi, :kk]
        pred_ids = set()
        for j in row.tolist():
            j = int(j)
            if 0 <= j < len(corpus_ids):
                pred_ids.add(str(corpus_ids[j]))
            else:
                return None
        hits = len(pred_ids & rel)
        scores.append(hits / max(len(rel), 1))

    if not scores:
        return None
    return float(np.mean(scores))


_BEIR_ID_QRELS_CACHE: Dict[str, Tuple[List[str], List[str], Dict[str, Set[str]]]] = {}


def beir_recall_if_aligned(
    dataset: str,
    retrieved_doc_row_indices: np.ndarray,
    *,
    corpus_row_count: int,
    query_row_count: int,
    k: int,
    qrels_split: str = "test",
) -> float | None:
    """
    BEIR relevance recall@k for rows aligned with prepare_embeddings (same id order as BEIR dicts).
    Returns None when local BEIR data is missing, sizes do not match prepared embeddings, or no overlap.
    """
    if dataset not in _BEIR_ID_QRELS_CACHE:
        cids, qids = load_beir_id_order(dataset, split=qrels_split) or (None, None)
        if cids is None or qids is None:
            _BEIR_ID_QRELS_CACHE[dataset] = ([], [], {})
            return None
        qrels = load_qrels_by_query(dataset, split=qrels_split)
        _BEIR_ID_QRELS_CACHE[dataset] = (cids, qids, qrels)
    corpus_ids, query_ids, qrels = _BEIR_ID_QRELS_CACHE[dataset]
    if not corpus_ids or not query_ids:
        return None
    if corpus_row_count != len(corpus_ids) or query_row_count > len(query_ids):
        return None
    qids_use = query_ids[:query_row_count]
    return recall_at_k_vs_qrels(
        retrieved_doc_row_indices,
        corpus_ids,
        qids_use,
        qrels,
        k=int(k),
    )
