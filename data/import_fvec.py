"""
data/import_fvec.py
===================
Import precomputed ``.fvec`` embeddings (Elasticsearch qa/vector ``.data`` layout:
``corpus-<ds>-<model>[-N].fvec`` parts + ``queries-<ds>-<model>[-N].fvec``) into the
repo's ``data/embeddings/<model_slug>/<dataset>_{corpus,queries}.npy`` layout.

* corpus rows are in BEIR ``corpus.jsonl`` order; parts are concatenated.
* the fvec query file holds ALL BEIR queries in ``queries.jsonl`` order; the repo
  convention is the *test* queries in qrels order (queries present in
  queries.jsonl), so queries are re-ordered accordingly.
* sanity checks: row counts vs BEIR, and a noise check (doc-doc nearest-neighbour
  cosine vs a random-Gaussian baseline) so synthetic data can never be imported
  unnoticed.

Usage:
  python -m data.import_fvec --src /path/to/.data --name fiqa-gte-base \
      --dataset fiqa --model Alibaba-NLP_gte-base-en-v1.5
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

BEIR_DIR = Path("data/beir")
ALIAS = {"trec-covid": "trec-covid-v2"}


def read_fvec(path: str) -> np.ndarray:
    raw = np.memmap(path, dtype=np.float32, mode="r")
    d = int(np.frombuffer(raw[:1].tobytes(), dtype=np.int32)[0])
    if raw.size % (d + 1):
        raise ValueError(f"{path}: size not a multiple of record length d+1={d + 1}")
    return raw.reshape(-1, d + 1)[:, 1:]


def noise_check(X: np.ndarray, n: int = 2000) -> tuple[float, float]:
    X = np.asarray(X[:n], dtype=np.float32)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    s = Xn @ Xn.T
    np.fill_diagonal(s, -1)
    r = np.random.default_rng(0).standard_normal(X.shape).astype(np.float32)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    sr = r @ r.T
    np.fill_diagonal(sr, -1)
    return float(s.max(1).mean()), float(sr.max(1).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="the .data directory")
    ap.add_argument("--name", required=True, help="subfolder, e.g. fiqa-gte-base")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, help="model slug used under data/embeddings/")
    ap.add_argument("--out", default="data/embeddings")
    a = ap.parse_args()

    parts = sorted(glob.glob(f"{a.src}/{a.name}/corpus-*.fvec"),
                   key=lambda p: int(p.rsplit("-", 1)[1].split(".")[0]) if p.rsplit("-", 1)[1].split(".")[0].isdigit() else 0)
    qfile = glob.glob(f"{a.src}/{a.name}/queries-*.fvec")[0]
    corpus = np.concatenate([np.asarray(read_fvec(p)) for p in parts], axis=0)
    queries_all = np.asarray(read_fvec(qfile))

    beir = BEIR_DIR / ALIAS.get(a.dataset, a.dataset)
    n_corpus = sum(1 for _ in open(beir / "corpus.jsonl", encoding="utf-8"))
    qids = [json.loads(l)["_id"] for l in open(beir / "queries.jsonl", encoding="utf-8")]
    if corpus.shape[0] != n_corpus:
        raise SystemExit(f"corpus rows {corpus.shape[0]} != BEIR corpus {n_corpus}")
    if queries_all.shape[0] != len(qids):
        raise SystemExit(f"query rows {queries_all.shape[0]} != BEIR queries {len(qids)}")

    pos = {q: i for i, q in enumerate(qids)}
    test = []
    with open(beir / "qrels" / "test.tsv", encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd)
        for r in rd:
            if r[0] in pos and r[0] not in test:
                test.append(r[0])
    queries = queries_all[[pos[q] for q in test]]

    nn, rnd = noise_check(corpus)
    print(f"{a.name}: corpus {corpus.shape}, queries {queries.shape} (test, qrels order)")
    print(f"  doc-doc NN cosine {nn:.3f} vs random-Gaussian {rnd:.3f}")
    if nn < rnd * 1.5:
        raise SystemExit("looks like Gaussian noise, refusing to import")
    out = Path(a.out) / a.model
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{a.dataset}_corpus.npy", corpus.astype(np.float32))
    np.save(out / f"{a.dataset}_queries.npy", queries.astype(np.float32))
    print(f"  wrote {out}/{a.dataset}_{{corpus,queries}}.npy")


if __name__ == "__main__":
    main()
