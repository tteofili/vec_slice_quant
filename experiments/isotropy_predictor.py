"""
experiments/isotropy_predictor.py
=================================
Which embedding-space statistic predicts how much recall *slicing alone* costs,
and does the paper's isotropy index (mean(lambda)/max(lambda)) do any better?

For every embedding set (real models and non-text controls) we compute

  iso_idx     paper's index  mean(lambda)/max(lambda)  (covariance of unit-normalised vectors)
  eff_rank    participation ratio (sum lambda)^2 / sum lambda^2, divided by d
  mean_energy ||mu||^2 / E||x||^2   (share of energy in the common mean vector)
  coord_cv    std/mean of per-coordinate variance   (coordinate-level anisotropy)
  top10_coord share of total variance held by the top-10% coordinates

and the slicing-only ceiling: full-space recall@10 of exact float32 search on a
random (3 seeds) / variance-selected subset of 50% of the dimensions, against
exact search in the full space.  No quantization is involved, so this is cheap.
Spearman correlations between each statistic and the ceiling are printed.

Also supports interventions that change isotropy of one model in a controlled
way (mean-centring, ABTT top-PC removal, full whitening).

Usage:  python -m experiments.isotropy_predictor [--n-docs 50000] [--n-query 300]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import os
FVEC = Path(os.environ.get("FVEC_DIR", "../elasticsearch/qa/vector/.data"))   # or --fvec-dir
NPY = Path("data/embeddings")


def read_fvec(path, n=None):
    raw = np.memmap(path, dtype=np.float32, mode="r")
    d = int(np.frombuffer(raw[:1].tobytes(), dtype=np.int32)[0])
    a = raw.reshape(-1, d + 1)
    return np.asarray(a[:n, 1:] if n else a[:, 1:])


def unit(X):
    nr = np.linalg.norm(X, axis=1, keepdims=True)
    keep = nr[:, 0] > 1e-9
    return (X[keep] / nr[keep]).astype(np.float32), keep


def stats(Xn):
    X = Xn.astype(np.float64)
    d = X.shape[1]
    mu = X.mean(0)
    ev = np.clip(np.linalg.eigvalsh(np.cov(X.T)), 0, None)[::-1]
    var = X.var(0)
    return {
        "d": d,
        "iso_idx": float(ev.mean() / ev.max()),
        "eff_rank": float((ev.sum() ** 2 / (ev ** 2).sum()) / d),
        "mean_energy": float((mu @ mu) / (X ** 2).sum(1).mean()),
        "coord_cv": float(var.std() / var.mean()),
        "top10_coord": float(np.sort(var)[::-1][: max(1, d // 10)].sum() / var.sum()),
    }


def topk(Q, C, k=10):
    S = Q @ C.T
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    return idx


def recall(a, b):
    return float(np.mean([len(set(x) & set(y)) / a.shape[1] for x, y in zip(a, b)]))


def ceilings(C, Q, rets=(50, 70), seeds=(0, 1, 2)):
    gt = topk(Q, C)
    d = C.shape[1]
    out = {}
    for p in rets:
        k = max(1, int(d * p / 100))
        rs = []
        for s in seeds:
            idx = np.sort(np.random.default_rng(s).choice(d, k, replace=False))
            Cs, Qs = C[:, idx], Q[:, idx]
            Cs = Cs / np.linalg.norm(Cs, axis=1, keepdims=True)
            Qs = Qs / np.linalg.norm(Qs, axis=1, keepdims=True)
            rs.append(recall(topk(Qs, Cs), gt))
        idx = np.sort(np.argsort(C.var(0))[::-1][:k])
        Cs, Qs = C[:, idx], Q[:, idx]
        Cs = Cs / np.linalg.norm(Cs, axis=1, keepdims=True)
        Qs = Qs / np.linalg.norm(Qs, axis=1, keepdims=True)
        out[f"random{p}"] = float(np.mean(rs))
        out[f"variance{p}"] = recall(topk(Qs, Cs), gt)
    return out


# ---- interventions (applied to corpus and queries with corpus statistics) ----
def intervene(C, Q, kind):
    mu = C.mean(0, keepdims=True)
    if kind == "center":
        A, B = C - mu, Q - mu
    else:
        U, S, Vt = np.linalg.svd((C - mu)[:20000].astype(np.float64), full_matrices=False)
        if kind.startswith("abtt"):
            m = int(kind[4:])
            P = Vt[:m]
            A = (C - mu) - ((C - mu) @ P.T) @ P
            B = (Q - mu) - ((Q - mu) @ P.T) @ P
        elif kind == "whiten":
            W = Vt.T / (S / np.sqrt(len(U)) + 1e-6)
            A, B = (C - mu) @ W, (Q - mu) @ W
        else:
            raise ValueError(kind)
    return unit(A.astype(np.float32))[0], unit(B.astype(np.float32))[0]


def roster(fvec_dir, n_docs, n_query):
    sets = {}
    for m in ["intfloat_e5-small-v2", "Alibaba-NLP_gte-base-en-v1.5", "Snowflake_arctic-embed",
              "jinaai_jina-embeddings-v3", "nomic-ai_nomic-embed-text-v1.5", "BAAI_bge-large-en-v1.5"]:
        f = NPY / m / "fiqa_corpus.npy"
        if f.exists():
            sets[f"{m.split('_', 1)[-1]}/fiqa"] = (np.load(f, mmap_mode="r")[:n_docs],
                                                   np.load(NPY / m / "fiqa_queries.npy")[:n_query])
    spec = [("gte-base/hotpotqa", "hotpotqa-gte-base/corpus-hotpotqa-gte-base-0.fvec", "hotpotqa-gte-base/queries-hotpotqa-gte-base-0.fvec"),
            ("e5-small(ES)/hotpotqa", "hotpotqa-E5-small/corpus-hotpotqa-E5-small-0.fvec", "hotpotqa-E5-small/queries-hotpotqa-E5-small-0.fvec"),
            ("arctic/dbpedia", "dbpedia-entity-arctic/corpus-dbpedia-entity-arctic-0.fvec", "dbpedia-entity-arctic/queries-dbpedia-entity-arctic-0.fvec"),
            ("gte-base/dbpedia", "dbpedia-entity-gte-base/corpus-dbpedia-entity-gte-base-0.fvec", "dbpedia-entity-gte-base/queries-dbpedia-entity-gte-base-0.fvec"),
            ("gte-base/quora", "quora-gte-base/corpus-quora-gte-base-0.fvec", "quora-gte-base/queries-quora-gte-base-0.fvec"),
            ("arctic/quora", "quora-arctic/corpus-quora-arctic-0.fvec", "quora-arctic/queries-quora-arctic-0.fvec"),
            ("cohere-v3/wiki", "wiki-cohere/corpus-wiki-cohere.fvec", "wiki-cohere/queries-wiki-cohere.fvec"),
            ("jina-v3/trec-covid", "trec-covid-jinav3/corpus-trec-covid-jinav3.fvec", "trec-covid-jinav3/queries-trec-covid-jinav3.fvec"),
            ("[non-text] GIST-960", "ann-gist-1M/corpus-ann-gist-1M.fvec", "ann-gist-1M/queries-ann-gist-1M.fvec"),
            ("[non-text] Fashion-MNIST", "fashion-minst/fashion-minst-train.fvec", "fashion-minst/fashion-minst-test.fvec")]
    for name, c, q in spec:
        if (fvec_dir / c).exists():
            sets[name] = (read_fvec(fvec_dir / c, n_docs), read_fvec(fvec_dir / q, n_query))
    return sets


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fvec-dir", default=str(FVEC))
    ap.add_argument("--n-docs", type=int, default=50000)
    ap.add_argument("--n-query", type=int, default=300)
    ap.add_argument("--out", default="results/isotropy_predictor.json")
    a = ap.parse_args()
    rows = []
    for name, (C, Q) in roster(Path(a.fvec_dir), a.n_docs, a.n_query).items():
        Cn, _ = unit(np.asarray(C, dtype=np.float32))
        Qn, _ = unit(np.asarray(Q, dtype=np.float32))
        r = {"set": name, "n": len(Cn), **stats(Cn), **ceilings(Cn, Qn)}
        rows.append(r)
        print(f"{name:30s} d={r['d']:5d} effRank={r['eff_rank']:.3f} meanE={r['mean_energy']:.2f} "
              f"coordCV={r['coord_cv']:.2f} iso={r['iso_idx']:.3f} | R@10 slicing-only 50%: random {r['random50']:.2f} variance {r['variance50']:.2f}", flush=True)
    Path(a.out).parent.mkdir(exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)
    print("\nSpearman(statistic, slicing-only recall@10 at 50% random) over", len(rows), "sets")
    y = np.array([r["random50"] for r in rows])
    for k in ["iso_idx", "eff_rank", "mean_energy", "coord_cv", "top10_coord"]:
        print(f"  {k:12s} {spearman(np.array([r[k] for r in rows]), y):+.2f}")
    text = [r for r in rows if not r["set"].startswith("[non-text]")]
    y = np.array([r["random50"] for r in text])
    print("text embeddings only (", len(text), ")")
    for k in ["iso_idx", "eff_rank", "mean_energy", "coord_cv", "top10_coord"]:
        print(f"  {k:12s} {spearman(np.array([r[k] for r in text]), y):+.2f}")


if __name__ == "__main__":
    main()
