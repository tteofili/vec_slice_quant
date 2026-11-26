"""
analysis/isotropy_vs_delta.py
Do isotropy statistics predict (a) the slicing-only ceiling and (b) the matched-memory delta?
Unit of analysis = (model, dataset, slicing method) cell at 50% retention (v4 records).
Spearman rho with a cell-bootstrap 95% CI.  Predictors: iso_full_* (full space) and iso_slice_*
(the sliced space, i.e. after the slicing method acted).    python -m analysis.isotropy_vs_delta
"""
import json
from pathlib import Path
import numpy as np
V4 = Path("results/v4"); rng = np.random.default_rng(0)
PRED = ["eff_rank", "iso_idx", "mean_energy", "coord_cv", "top10_coord"]


def rank(a): return np.argsort(np.argsort(a)).astype(float)
def sp(x, y): return float(np.corrcoef(rank(x), rank(y))[0, 1])


def boot(x, y, n=2000):
    idx = [rng.integers(0, len(x), len(x)) for _ in range(n)]
    v = [sp(x[i], y[i]) for i in idx if len(set(x[i])) > 2 and len(set(y[i])) > 2]
    return np.percentile(v, [2.5, 97.5])


recs = []
for f in ["ceil_text", "ceil_C"]:
    recs += json.loads((V4 / f"{f}.json").read_text())
ceil = {(r["model_key"], r["dataset"], r["slicing_method"]): r for r in recs
        if r["quantizer"] == "FP32" and r["retention_pct"] == 50 and r["slicing_method"] in ("random", "variance", "prefix")}
rep = json.loads((V4 / "report.json").read_text())
rows = []
for (mk, ds, m), r in ceil.items():
    if mk.startswith("e5-"):
        continue
    rows.append({"mk": mk, "ds": ds, "m": m, "ceiling": r["recall@10"],
                 **{f"full_{p}": r[f"iso_full_{p}"] for p in PRED}, **{f"slice_{p}": r[f"iso_slice_{p}"] for p in PRED}})
# attach deltas
for q in ("OSQ", "RotSQ"):
    for met in ("recall", "ndcg"):
        d = {(x["model"], ds, x["method"]): v for x in rep if x["quantizer"] == q and x["metric"] == met
             for ds, v in x["per_dataset"].items()}
        for row in rows:
            row[f"{q}_{met}"] = d.get((row["mk"], row["ds"], row["m"]))
out = []
def report(target, preds):
    sel = [r for r in rows if r.get(target) is not None]
    y = np.array([r[target] for r in sel])
    print(f"\n-- target {target}  (n={len(sel)} cells)")
    for p in preds:
        x = np.array([r[p] for r in sel]); rho = sp(x, y); lo, hi = boot(x, y)
        flag = "*" if lo * hi > 0 else " "
        print(f"   {p:22s} rho={rho:+.2f} [{lo:+.2f},{hi:+.2f}] {flag}")
        out.append({"target": target, "pred": p, "rho": rho, "lo": float(lo), "hi": float(hi), "n": len(sel)})
allp = [f"full_{p}" for p in PRED] + [f"slice_{p}" for p in PRED]
report("ceiling", allp)
for q in ("OSQ", "RotSQ"):
    for met in ("recall", "ndcg"):
        report(f"{q}_{met}", allp)
# within-method control (random only) to remove the method confound
rows_all = rows
rows = [r for r in rows_all if r["m"] == "random"]
print("\n=== random slicing only ===")
report("ceiling", [f"full_{p}" for p in PRED])
report("OSQ_recall", [f"full_{p}" for p in PRED]); report("RotSQ_recall", [f"full_{p}" for p in PRED])
(V4 / "isotropy_vs_delta.json").write_text(json.dumps(out, indent=1))
