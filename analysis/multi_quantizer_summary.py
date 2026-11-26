"""
analysis/multi_quantizer_summary.py
===================================
Matched-memory summary of results/multi_quantizer_eval_v2*.json.

For every (dataset, model, quantizer, slicing method) it pairs a "more bits,
fewer dimensions" configuration with a "fewer bits, all dimensions" one at the
same *realised* ``bits_per_vec`` (within 1%), and reports

    delta = metric(sliced, more bits) - metric(full dims, fewer bits)

delta > 0 means slicing is the cheaper way to reach that memory budget.
The paper's headline asymmetry (bits dominate, dimensions are cheap) predicts
delta > 0.

Usage:  python -m analysis.multi_quantizer_summary [--metric recall@10] [--method random]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(paths):
    recs = []
    for p in paths:
        if Path(p).exists():
            recs += json.loads(Path(p).read_text())
    return recs


def matched_pairs(recs, key, method):
    full = defaultdict(list)     # (ds, model, quantizer) -> [(bpv, recall)] at 100%
    sliced = defaultdict(list)   # (ds, model, quantizer, ret) -> [(bpv, recall)]
    for r in recs:
        g = (r["dataset"], r["model_key"], r["quantizer"])
        if r["slicing_method"] == "none":
            full[g].append((r["bits_per_vec"], r[key]))
        elif r["slicing_method"] == method:
            sliced[g + (r["retention_pct"],)].append((r["bits_per_vec"], r[key]))
    out = []
    for gk, cells in sliced.items():
        g, ret = gk[:3], gk[3]
        for bpv_s, rec_s in cells:
            for bpv_f, rec_f in full.get(g, []):
                if abs(bpv_s - bpv_f) / bpv_f < 0.01:
                    out.append({"dataset": g[0], "model": g[1], "quantizer": g[2], "retention": ret,
                                "bpv": bpv_f, "full_dims": rec_f, "sliced": rec_s,
                                "delta": rec_s - rec_f})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="recall@10",
                    help="recall@10 (full-space truth, default), recall_slice@10 (paper's "
                         "slice-space fidelity), ndcg@10 (vs qrels, needs the _ndcg file)")
    ap.add_argument("--method", default="random")
    ap.add_argument("--ret", type=int, default=50)
    ap.add_argument("--files", nargs="+", default=["results/multi_quantizer_eval_v3_ndcg.json"])
    a = ap.parse_args()
    pairs = [p for p in matched_pairs([r for r in load(a.files) if r.get(a.metric) is not None], a.metric, a.method) if p["retention"] == a.ret]
    print(f"matched-memory pairs, {a.method} slicing at {a.ret}% retention vs full dims, {a.metric}")
    print("delta = recall(sliced, more bits) - recall(full dims, fewer bits)\n")
    print(f"{'dataset':9s} {'model':5s} {'quantizer':9s} {'bpv':>6s} {'full-dim':>9s} {'sliced':>8s} {'delta':>7s}")
    for p in sorted(pairs, key=lambda p: (p["dataset"], p["model"], p["quantizer"], p["bpv"])):
        print(f"{p['dataset']:9s} {p['model']:5s} {p['quantizer']:9s} {p['bpv']:6.0f} "
              f"{p['full_dims']:9.3f} {p['sliced']:8.3f} {p['delta']:+7.3f}")
    print("\nmean delta by model x quantizer (over datasets and memory points)")
    agg = defaultdict(list)
    for p in pairs:
        agg[(p["model"], p["quantizer"])].append(p["delta"])
    qs = sorted({q for _, q in agg})
    print(f"{'model':5s} " + " ".join(f"{q:>8s}" for q in qs))
    for m in sorted({m for m, _ in agg}):
        print(f"{m:5s} " + " ".join(f"{np.mean(agg[(m, q)]):+8.3f}" if (m, q) in agg else f"{'-':>8s}" for q in qs))


if __name__ == "__main__":
    main()
