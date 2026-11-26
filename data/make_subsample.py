"""
data/make_subsample.py
======================
Create a *shared* corpus subsample of a large BEIR dataset so that every embedding model
can be evaluated on identical documents inside the 3.9 GB sandbox.

The subsample keeps (a) every document relevant to a test query, (b) every document that
is itself a test query (BEIR self-matches, excluded at evaluation time), (c) a seeded
random fill up to --n.  Consequence: fewer distractors than the full corpus, so absolute
recall/NDCG are optimistic; the *comparison between configurations* is what is studied.

Writes data/beir/<name>/{corpus.jsonl,queries.jsonl,qrels/test.tsv,rows.npy} and
data/embeddings/<slug>/<name>_{corpus,queries}.npy for every source listed below.

  python -m data.make_subsample --dataset quora --name quora100k --n 100000
"""
from __future__ import annotations
import argparse, csv, json, shutil
import os
from pathlib import Path
import numpy as np
from data.import_fvec import read_fvec

BEIR = Path("data/beir")
EMB = Path("data/embeddings")
# (model slug, source kind, source)  -- npy: repo embeddings; fvec: ES .data folder
SOURCES = {
    "quora": [
        ("intfloat_e5-small-v2", "npy", None),
        ("nomic-ai_nomic-embed-text-v1.5", "npy", None),
        ("jinaai_jina-embeddings-v3", "npy", None),
        ("Alibaba-NLP_gte-base-en-v1.5", "fvec", "quora-gte-base"),
        ("Snowflake_arctic-embed", "fvec", "quora-arctic"),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="quora")
    ap.add_argument("--name", default="quora100k")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--src", default=os.environ.get("FVEC_DIR"), required=not os.environ.get("FVEC_DIR"),
                    help="directory with the Elasticsearch qa/vector .data fvec folders (or set FVEC_DIR)")
    ap.add_argument("--only", default=None, help="process only this model slug")
    a = ap.parse_args()
    src, dst = BEIR / a.dataset, BEIR / a.name
    ids = [json.loads(l)["_id"] for l in open(src / "corpus.jsonl", encoding="utf-8")]
    pos = {c: i for i, c in enumerate(ids)}
    qrels, test_q = [], []
    with open(src / "qrels" / "test.tsv", encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t"); next(rd)
        for r in rd:
            qrels.append(r)
            if r[0] not in test_q:
                test_q.append(r[0])
    rows_path = dst / "rows.npy"
    if rows_path.exists():
        rows = np.load(rows_path)
    else:
        keep = {pos[r[1]] for r in qrels if r[1] in pos and int(r[2]) > 0}
        keep |= {pos[q] for q in test_q if q in pos}
        rng = np.random.default_rng(a.seed)
        rest = np.setdiff1d(np.arange(len(ids)), np.fromiter(keep, dtype=np.int64))
        fill = rng.choice(rest, size=max(0, a.n - len(keep)), replace=False)
        rows = np.sort(np.concatenate([np.fromiter(keep, dtype=np.int64), fill]))
        (dst / "qrels").mkdir(parents=True, exist_ok=True)
        with open(src / "corpus.jsonl", encoding="utf-8") as fi, open(dst / "corpus.jsonl", "w", encoding="utf-8") as fo:
            rset = set(rows.tolist())
            for i, line in enumerate(fi):
                if i in rset:
                    fo.write(line)
        shutil.copy(src / "queries.jsonl", dst / "queries.jsonl")
        shutil.copy(src / "qrels" / "test.tsv", dst / "qrels" / "test.tsv")
        np.save(rows_path, rows)
        print(f"kept {len(keep)} must-have docs, subsample {len(rows)}")
    qids_all = [json.loads(l)["_id"] for l in open(src / "queries.jsonl", encoding="utf-8")]
    qpos = {q: i for i, q in enumerate(qids_all)}
    for slug, kind, name in SOURCES[a.dataset]:
        if a.only and slug != a.only:
            continue
        out = EMB / slug
        if (out / f"{a.name}_corpus.npy").exists():
            print("exists", slug); continue
        if kind == "npy":
            C = np.load(out / f"{a.dataset}_corpus.npy", mmap_mode="r")
            Q = np.load(out / f"{a.dataset}_queries.npy")
        else:
            d = Path(a.src) / name
            C = read_fvec(str(next(iter(sorted(d.glob("corpus-*.fvec"))))))
            Qall = np.asarray(read_fvec(str(next(iter(d.glob("queries-*.fvec"))))))
            Q = Qall[[qpos[q] for q in test_q if q in qpos]]
        assert C.shape[0] == len(ids), (slug, C.shape, len(ids))
        sub = np.asarray(C[rows], dtype=np.float32)
        np.save(out / f"{a.name}_corpus.npy", sub)
        np.save(out / f"{a.name}_queries.npy", np.asarray(Q, dtype=np.float32))
        print(slug, sub.shape, np.asarray(Q).shape)


if __name__ == "__main__":
    main()
