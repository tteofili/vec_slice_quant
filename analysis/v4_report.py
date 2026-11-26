"""
analysis/v4_report.py
=====================
v4 report: matched-memory comparison (b bits @100% dims  vs  2b bits @50% dims, b in {1,2})
per embedding class x dataset, from the saved top-k lists.

 * metrics: recall@10 vs exact float32 in the FULL space (primary), NDCG@10 vs qrels
   (where qrels exist), recall_slice@10 (legacy slice-space metric, shown only as contrast)
 * delta per query = sliced(2b@50%) - full(b@100%), averaged over b in {1,2}
 * CIs: query bootstrap within each dataset; class/model aggregates weight every dataset
   equally (bootstrap resamples queries inside each dataset independently).
 * slicing-only ceilings: FP32 recall@10 of the 50% slice, by method.

Usage: python -m analysis.v4_report  -> results/v4/report.json, results/v4/REPORT.md
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from analysis.multi_quantizer_bootstrap import per_query_ndcg, per_query_recall
from experiments.multi_quantizer_eval import topk_name

V4 = Path("results/v4"); TK = V4 / "topk"
CLASS = {"e5": "A: E5-like (non-MRL, flat, high eff-rank)", "nomic": "B: MRL-trained", "jina": "B: MRL-trained",
         "gte": "C: general non-MRL, low rank", "arctic": "C: general non-MRL, low rank", "bge": "C: general non-MRL, low rank",
         "e5-center": "A*: E5 + centring", "e5-abtt10": "A*: E5 + ABTT-10", "e5-whiten": "A*: E5 + whitening"}
FILES = ["scalar_text", "scalar_C", "method_text", "method_C", "bge", "interv", "pca_text", "pca_C"]
rng = np.random.default_rng(0)


def load_records():
    recs = []
    for f in FILES:
        recs += json.loads((V4 / f"{f}.json").read_text())
    return {(r["model_key"], r["dataset"], r["quantizer"], r["grid_idx"], r["slicing_method"], r["retention_pct"]): r
            for r in recs}


def tk(r):
    return np.load(TK / topk_name(r["dataset"], r["model_key"], r["quantizer"], r["grid_idx"],
                                  r["slicing_method"], r["retention_pct"], r.get("settings", "")))


def has_qrels(ds):
    from analysis.multi_quantizer_ndcg import _graded_qrels
    try:
        _graded_qrels(ds); return True
    except (KeyError, FileNotFoundError):
        return False


def deltas(R, mk, ds, q, method):
    """per-query deltas (recall@10 full-space, ndcg@10, recall_slice@10) averaged over b."""
    gt = tk(R[(mk, ds, "FP32", 0, "none", 100)])
    gts = tk(R[(mk, ds, "FP32", 0, method, 50)])
    out = {"recall": [], "ndcg": [], "recall_slice": []}
    for b in (0, 1):
        try:
            full, sl = R[(mk, ds, q, b, "none", 100)], R[(mk, ds, q, b + 1, method, 50)]
        except KeyError:
            return None
        F, S = tk(full), tk(sl)
        out["recall"].append(per_query_recall(S, gt) - per_query_recall(F, gt))
        out["recall_slice"].append(per_query_recall(S, gts) - per_query_recall(F, gt))
        out["ndcg"].append(per_query_ndcg(S, ds) - per_query_ndcg(F, ds) if has_qrels(ds) else None)
    res = {"recall": np.mean(out["recall"], axis=0), "recall_slice": np.mean(out["recall_slice"], axis=0)}
    res["ndcg"] = None if out["ndcg"][0] is None else np.mean(out["ndcg"], axis=0)
    return res


def boot_equal_weight(chunks, draws=2000):
    """chunks: list of per-dataset per-query arrays; mean over datasets of dataset means."""
    chunks = [c[~np.isnan(c)] for c in chunks]
    m = np.mean([c.mean() for c in chunks])
    bs = np.array([np.mean([c[rng.integers(0, len(c), len(c))].mean() for c in chunks]) for _ in range(draws)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(m), float(lo), float(hi)


def main():
    R = load_records()
    cells = sorted({(k[0], k[1]) for k in R})
    quants = ["OSQ", "RotSQ", "RaBitQ", "SQ"]
    report, md = [], []
    md.append("# v4 report: matched-memory slicing vs bit-width\n")
    md.append("delta = metric(2b-bit @ 50% dims) - metric(b-bit @ 100% dims), mean over b in {1,2}; "
              "negative = slicing hurts. 95% CI = query bootstrap (dataset-equal-weight for aggregates).\n")
    for method in ("random", "variance", "prefix", "pca"):
        md.append(f"\n## Slicing method: {method}\n")
        md.append("| class | model | quantizer | metric | datasets | delta | 95% CI |\n|---|---|---|---|---|---|---|")
        for mk in ["e5", "nomic", "jina", "gte", "arctic", "bge", "e5-center", "e5-abtt10", "e5-whiten"]:
            for q in quants:
                per = {"recall": {}, "ndcg": {}, "recall_slice": {}}
                for (m, ds) in cells:
                    if m != mk:
                        continue
                    if (mk, ds, q, 0, "none", 100) not in R or (mk, ds, q, 2, method, 50) not in R:
                        continue
                    d = deltas(R, mk, ds, q, method)
                    if d is None:
                        continue
                    for k, v in d.items():
                        if v is not None:
                            per[k][ds] = v
                for k, dsd in per.items():
                    if not dsd:
                        continue
                    mean, lo, hi = boot_equal_weight(list(dsd.values()))
                    md.append(f"| {CLASS[mk]} | {mk} | {q} | {k} | {','.join(dsd)} | {mean:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
                    report.append({"method": method, "model": mk, "quantizer": q, "metric": k, "datasets": list(dsd),
                                   "delta": mean, "lo": lo, "hi": hi,
                                   "per_dataset": {d_: float(np.nanmean(v)) for d_, v in dsd.items()}})
    (V4 / "report.json").write_text(json.dumps(report, indent=1))
    (V4 / "REPORT.md").write_text("\n".join(md))
    print(f"{len(report)} rows -> results/v4/REPORT.md")


if __name__ == "__main__":
    main()
