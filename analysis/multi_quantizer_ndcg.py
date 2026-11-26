"""
analysis/multi_quantizer_ndcg.py
================================
End-to-end retrieval quality (NDCG@10 / Recall@100 vs BEIR qrels) of every
multi-quantizer cell, recomputed offline from the saved top-k id arrays
(results/multi_quantizer_topk/*.npy) -- no search is rerun.

Adds fields ``ndcg@10`` and ``qrel_recall@100`` to each record and writes
results/multi_quantizer_eval_v3_ndcg.json.  The FP32 / 100% cell is computed
from exact float32 search and stored as the full-precision reference.

Usage:  python -m analysis.multi_quantizer_ndcg
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.downstream_retrieval import BEIR_ALIAS, BEIR_DATA
from experiments.multi_quantizer_eval import topk_name

_cache: dict = {}


def _graded_qrels(dataset: str):
    """corpus ids (jsonl order), query ids (qrels order, present in queries), graded qrels."""
    if dataset in _cache:
        return _cache[dataset]
    d = BEIR_DATA / BEIR_ALIAS[dataset]
    corpus_ids = [json.loads(l)["_id"] for l in open(d / "corpus.jsonl", encoding="utf-8")]
    qrels: dict = {}
    with open(d / "qrels" / "test.tsv", encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for qid, cid, sc in ((r[0], r[1], int(r[2])) for r in rd):
            qrels.setdefault(qid, {})[cid] = sc
    qset = {json.loads(l)["_id"] for l in open(d / "queries.jsonl", encoding="utf-8")}
    qids = [q for q in qrels if q in qset]
    _cache[dataset] = (corpus_ids, qids, qrels)
    return _cache[dataset]


def ndcg_at(topk: np.ndarray, dataset: str, k: int = 10, recall_k: int = 100):
    corpus_ids, qids, qrels = _graded_qrels(dataset)
    nq = topk.shape[0]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    nd, rc = [], []
    for i in range(nq):
        rel = qrels[qids[i]]
        gains = np.array([max(rel.get(corpus_ids[j], 0), 0) for j in topk[i, :k]], dtype=float)
        ideal = np.sort(np.array([v for v in rel.values() if v > 0], dtype=float))[::-1][:k]
        idcg = float((ideal * disc[:len(ideal)]).sum())
        if idcg > 0:
            nd.append(float((gains * disc).sum()) / idcg)
        pos = {c for c, v in rel.items() if v > 0}
        if pos:
            rc.append(len({corpus_ids[j] for j in topk[i, :recall_k]} & pos) / len(pos))
    return float(np.mean(nd)), float(np.mean(rc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="results/multi_quantizer_eval_v3.json")
    ap.add_argument("--topk-dir", default="results/multi_quantizer_topk")
    ap.add_argument("--out", default="results/multi_quantizer_eval_v3_ndcg.json")
    a = ap.parse_args()
    recs = json.loads(Path(a.inp).read_text())
    topk_dir = Path(a.topk_dir)
    out = []
    for r in recs:
        ds, mk = r["dataset"], r["model_key"]
        f = topk_dir / topk_name(ds, mk, r["quantizer"], r["grid_idx"], r["slicing_method"],
                                 r["retention_pct"], r.get("settings", ""))
        if not f.exists():
            continue
        try:
            n_beir = len(_graded_qrels(ds)[0])
        except (KeyError, FileNotFoundError):
            continue   # no qrels for this dataset (e.g. dbpedia100k): recall metrics only
        if r.get("n_corpus") != n_beir:
            continue   # corpus was subsampled: row ids no longer index the BEIR corpus
        top = np.load(f)
        # top-k lists are saved already free of self-matches (BEIR convention)
        nd, rc = ndcg_at(top, ds)
        out.append({**r, "ndcg@10": round(nd, 4), "qrel_recall@100": round(rc, 4)})
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{len(out)} records -> {a.out}")


if __name__ == "__main__":
    main()
