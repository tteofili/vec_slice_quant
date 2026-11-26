"""
analysis/dataset_triage.py
==========================
Descriptive triage of every (embedding model, dataset) pair available locally:
corpus/query size, qrels density, self-match count, isotropy statistics and the
slicing-only ceiling (exact float32 recall@10 in the FULL space of a 50% slice:
random mean of 3 seeds / variance / prefix).  Resumable; writes results/dataset_triage.json.

  python -m analysis.dataset_triage [--n-query 300]
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from experiments.isotropy_predictor import stats, unit
from experiments.multi_quantizer_eval import (MODEL_SLUG, _exact_topk, _normalise, self_match_index)
from analysis.multi_quantizer_ndcg import _graded_qrels
from slicing import prefix_slice, random_slice, variance_slice

EMB = Path("data/embeddings")
DATASETS = ["fiqa", "scidocs", "nfcorpus", "arguana", "trec-covid", "quora100k", "dbpedia100k"]
OUT = Path("results/dataset_triage.json")


def rec10(a, b):
    return float(np.mean([len(set(x[:10]) & set(y[:10])) / 10 for x, y in zip(a, b)]))


def one(mk, ds, nq):
    slug = MODEL_SLUG[mk]
    cf, qf = EMB / slug / f"{ds}_corpus.npy", EMB / slug / f"{ds}_queries.npy"
    if not cf.exists():
        return None
    C = np.load(cf, mmap_mode="r"); Q = np.asarray(np.load(qf)[:nq], dtype=np.float32)
    n, d = C.shape
    sub = np.sort(np.random.default_rng(0).choice(n, size=min(n, 20000), replace=False))
    st = stats(_normalise(np.asarray(C[sub], dtype=np.float32)))
    C = np.asarray(C, dtype=np.float32)
    try:
        si = self_match_index(ds, len(Q)); _, qids, qrels = _graded_qrels(ds)
        rel_per_q = float(np.mean([sum(v > 0 for v in qrels[q].values()) for q in qids[:len(Q)]]))
        graded = any(v > 1 for q in qids for v in qrels[q].values())
    except (FileNotFoundError, KeyError):
        si, rel_per_q, graded = None, None, None
    Cn, Qn = _normalise(C), _normalise(Q)
    gt = _exact_topk(Qn, Cn, 10, self_idx=si)
    out = {"model": mk, "dataset": ds, "n_corpus": n, "n_query_used": len(Q), "d": d,
           "rel_per_query": rel_per_q, "graded_qrels": graded,
           "n_self_match": None if si is None else int((si >= 0).sum()), **st}
    for name, fn in (("prefix", lambda x: prefix_slice(x, 50.0)),
                     ("variance", lambda x: variance_slice(x, 50.0))):
        idx = fn(C).indices
        out[f"slice50_{name}"] = rec10(_exact_topk(_normalise(Q[:, idx]), _normalise(C[:, idx]), 10, self_idx=si), gt)
    rs = []
    for s in range(3):
        idx = random_slice(C, 50.0, seed=s).indices
        rs.append(rec10(_exact_topk(_normalise(Q[:, idx]), _normalise(C[:, idx]), 10, self_idx=si), gt))
    out["slice50_random"] = float(np.mean(rs)); out["slice50_random_sd"] = float(np.std(rs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-query", type=int, default=300)
    ap.add_argument("--models", nargs="+", default=["e5", "nomic", "jina", "gte", "arctic", "bge"])
    a = ap.parse_args()
    res = json.loads(OUT.read_text()) if OUT.exists() else []
    have = {(r["model"], r["dataset"]) for r in res}
    for mk in a.models:
        for ds in DATASETS:
            if (mk, ds) in have:
                continue
            r = one(mk, ds, a.n_query)
            if r is None:
                continue
            res.append(r); OUT.write_text(json.dumps(res, indent=1))
            print(f"{mk:6s}{ds:11s} n={r['n_corpus']:6d} eff={r['eff_rank']:.3f} cv={r['coord_cv']:.2f} "
                  f"E={r['mean_energy']:.2f} rnd50={r['slice50_random']:.3f} var50={r['slice50_variance']:.3f} "
                  f"pre50={r['slice50_prefix']:.3f} self={r['n_self_match']}", flush=True)


if __name__ == "__main__":
    main()
