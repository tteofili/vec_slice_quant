"""
data/make_subsample_noqrels.py
==============================
Random n-document subsample (seeded, shared across models) of a big ES `.data` corpus
for which no BEIR qrels are available locally (dbpedia-entity, hotpotqa).  Only
full-space-recall metrics are meaningful for such sets (no NDCG).  Queries: the first
--n-query rows of the fvec query file (BEIR query order; no qrels reorder possible).

  python -m data.make_subsample_noqrels --name dbpedia-entity --out dbpedia100k \
      --model-dir gte-base:Alibaba-NLP_gte-base-en-v1.5 arctic:Snowflake_arctic-embed
"""
from __future__ import annotations
import argparse, glob
import os
from pathlib import Path
import numpy as np
from data.import_fvec import read_fvec, noise_check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)            # e.g. dbpedia-entity
    ap.add_argument("--out", required=True)             # e.g. dbpedia100k
    ap.add_argument("--model-dir", nargs="+", required=True)   # <fvec suffix>:<slug>
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--n-query", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--src", default=os.environ.get("FVEC_DIR"), required=not os.environ.get("FVEC_DIR"),
                    help="directory with the Elasticsearch qa/vector .data fvec folders (or set FVEC_DIR)")
    a = ap.parse_args()
    rows = None
    for spec in a.model_dir:
        suf, slug = spec.split(":")
        d = Path(a.src) / f"{a.name}-{suf}"
        parts = sorted(glob.glob(str(d / "corpus-*.fvec")), key=lambda p: int(p.rsplit("-", 1)[1].split(".")[0]))
        mm = [read_fvec(p) for p in parts]
        sizes = [m.shape[0] for m in mm]
        total = sum(sizes)
        if rows is None:
            rows = np.sort(np.random.default_rng(a.seed).choice(total, size=a.n, replace=False))
        off = np.concatenate([[0], np.cumsum(sizes)])
        C = np.concatenate([np.asarray(mm[i][rows[(rows >= off[i]) & (rows < off[i + 1])] - off[i]])
                            for i in range(len(mm))]).astype(np.float32)
        Q = np.asarray(read_fvec(glob.glob(str(d / "queries-*.fvec"))[0])[:a.n_query], dtype=np.float32)
        nn, rnd = noise_check(C)
        assert nn > 1.5 * rnd, "looks like noise"
        o = Path("data/embeddings") / slug
        np.save(o / f"{a.out}_corpus.npy", C); np.save(o / f"{a.out}_queries.npy", Q)
        print(slug, C.shape, Q.shape, f"total corpus {total}", f"NN cos {nn:.3f} vs noise {rnd:.3f}")


if __name__ == "__main__":
    main()
