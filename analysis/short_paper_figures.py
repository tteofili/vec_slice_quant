"""Figures + per-dataset table for paper/short.tex.   python -m analysis.short_paper_figures"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

V4 = Path("results/v4"); OUT = Path("paper/figures_short"); OUT.mkdir(exist_ok=True, parents=True)
R = json.load(open(V4 / "report.json"))
MODELS = ["e5", "nomic", "jina", "gte", "arctic", "bge"]
LAB = {"e5": "E5-small", "nomic": "nomic", "jina": "jina-v3", "gte": "GTE-base", "arctic": "Arctic", "bge": "BGE-large"}
def get(q, met, mk, method="random"):
    for r in R:
        if r["method"] == method and r["quantizer"] == q and r["metric"] == met and r["model"] == mk:
            return r
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

# Fig 1 (single column, two stacked panels)
fig, ax = plt.subplots(2, 1, figsize=(3.3, 4.1))
x = np.arange(len(MODELS)); w = 0.38
ax[0].bar(x - w/2, [get("OSQ", "recall_slice", m)["delta"] for m in MODELS], w, label="slice-space recall (contrast)", color="#c9c9c9")
ax[0].bar(x + w/2, [get("OSQ", "recall", m)["delta"] for m in MODELS], w, label="full-space recall", color="#3b6ea5")
ax[0].axhline(0, color="k", lw=.6); ax[0].set_xticks(x); ax[0].set_xticklabels([])
ax[0].set_ylabel(r"$\Delta$ recall@10 (OSQ)"); ax[0].set_ylim(-0.23, 0.24); ax[0].legend(frameon=False, fontsize=6.3, loc="upper right")
ax[0].set_title("(a) same cells, two metrics", fontsize=7.5)
cols = {"OSQ": "#3b6ea5", "SQ": "#8fb3d9", "RotSQ": "#d98c3b", "RaBitQ": "#6aa56a"}; w = 0.2
for i, q in enumerate(cols):
    rs = [get(q, "ndcg", m) for m in MODELS]
    ax[1].bar(x + (i - 1.5) * w, [r["delta"] for r in rs], w, label=q if q != "RaBitQ" else "RaBitQ-style", color=cols[q],
              yerr=[[r["delta"] - r["lo"] for r in rs], [r["hi"] - r["delta"] for r in rs]], error_kw={"lw": .5, "capsize": 0.8})
ax[1].axhline(0, color="k", lw=.6); ax[1].set_xticks(x); ax[1].set_xticklabels([LAB[m] for m in MODELS], rotation=30, ha="right")
ax[1].set_ylabel(r"$\Delta$ NDCG@10"); ax[1].set_ylim(-0.058, 0.058); ax[1].legend(frameon=False, fontsize=6.3, ncol=4, loc="upper center", columnspacing=.6, handlelength=.9, handletextpad=.3)
ax[1].set_title("(b) end-task cost by quantizer (95% CI)", fontsize=7.5)
plt.tight_layout(); plt.savefig(OUT / "fig_metric_flip.pdf"); plt.close()

# Fig 2: ceiling vs coordinate concentration
recs = json.load(open(V4 / "ceil_text.json")) + json.load(open(V4 / "ceil_C.json"))
pts = [r for r in recs if r["quantizer"] == "FP32" and r["retention_pct"] == 50 and r["slicing_method"] in ("random", "variance", "prefix") and not r["model_key"].startswith("e5-")]
fig, ax = plt.subplots(figsize=(3.3, 2.6))
mk = {"random": "o", "variance": "s", "prefix": "^"}; cm = dict(zip(MODELS, plt.cm.tab10.colors))
for r in pts:
    ax.scatter(r["iso_full_top10_coord"], r["recall@10"], c=[cm[r["model_key"]]], marker=mk[r["slicing_method"]], s=14, alpha=.8, lw=0)
for m in MODELS: ax.scatter([], [], c=[cm[m]], label=LAB[m], s=14)
for s, m_ in mk.items(): ax.scatter([], [], c="k", marker=m_, label=s, s=14)
x_ = np.array([r["iso_full_top10_coord"] for r in pts]); y_ = np.array([r["recall@10"] for r in pts])
rho = np.corrcoef(np.argsort(np.argsort(x_)), np.argsort(np.argsort(y_)))[0, 1]
ax.set_xlabel("variance share of top-10% coordinates"); ax.set_ylabel("slicing-only ceiling\n(float32 recall@10, 50% dims)")
ax.text(.97, .04, ha="right", s=rf"Spearman $\rho$={rho:+.2f} (n={len(pts)})", transform=ax.transAxes, fontsize=7)
ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="upper left", handletextpad=.1, columnspacing=.6)
plt.tight_layout(); plt.savefig(OUT / "fig_ceiling_vs_concentration.pdf"); plt.close()
print("rho", rho, len(pts))

# per-dataset table (random slicing): NDCG for OSQ / RotSQ, recall for dbpedia
lines = []
for m in MODELS:
    o, r_ = get("OSQ", "ndcg", m)["per_dataset"], get("RotSQ", "ndcg", m)["per_dataset"]
    orc, rrc = get("OSQ", "recall", m)["per_dataset"], get("RotSQ", "recall", m)["per_dataset"]
    for ds in orc:
        f = lambda d: f"${d[ds]:+.3f}$" if ds in d else "--"
        lines.append(f"{LAB[m]} & {ds} & {f(orc)} & {f(rrc)} & {f(o)} & {f(r_)} \\\\")
Path(OUT / "per_dataset_rows.tex").write_text("\n".join(lines))
print(len(lines), "rows")

# ---------------- Fig 3: ceiling vs retention, random vs PCA ----------------
recs_all = json.load(open(V4 / "ceil_text.json")) + json.load(open(V4 / "ceil_C.json"))
D2 = {'e5': ['fiqa','scidocs','arguana','nfcorpus','quora100k'], 'nomic': ['fiqa','scidocs','arguana','nfcorpus','quora100k'],
      'jina': ['fiqa','scidocs','arguana','nfcorpus','quora100k'], 'gte': ['fiqa','quora100k','dbpedia100k'], 'arctic': ['fiqa','quora100k','dbpedia100k']}
def ceil(m, meth, ret):
    v = [r["recall@10"] for r in recs_all if r["model_key"] == m and r["dataset"] in D2[m] and r["slicing_method"] == meth
         and r["retention_pct"] == ret and r["quantizer"] == "FP32"]
    return float(np.mean(v))
fig, ax = plt.subplots(figsize=(3.3, 2.5))
for m in D2:
    c = cm[m]
    ax.plot([50, 70, 90, 100], [ceil(m, "random", r) for r in (50, 70, 90)] + [1.0], "-o", ms=2.5, lw=1, color=c)
    ax.plot([50, 70, 90, 100], [ceil(m, "pca", r) for r in (50, 70, 90)] + [1.0], "--s", ms=2.5, lw=1, color=c)
    ax.plot([], [], color=c, label=LAB[m], lw=1)
ax.plot([], [], "k-o", ms=2.5, lw=1, label="random"); ax.plot([], [], "k--s", ms=2.5, lw=1, label="PCA")
ax.set_xlabel("dimensions retained (%)"); ax.set_ylabel("slicing-only ceiling\n(float32 recall@10)")
ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="lower right", handlelength=1.4, columnspacing=.8)
plt.tight_layout(); plt.savefig(OUT / "fig_ceiling_vs_retention.pdf"); plt.close()

# ---------------- table rows ----------------
DM = {'e5': ['fiqa','scidocs','arguana'], 'nomic': ['fiqa','scidocs','arguana'], 'jina': ['fiqa','scidocs','arguana'],
      'gte': ['fiqa','quora100k'], 'arctic': ['fiqa','quora100k'], 'bge': ['fiqa']}
def pdm(mk, q, met, meth):
    r = get(q, met, mk, meth); return float(np.mean([r["per_dataset"][d] for d in DM[mk] if d in r["per_dataset"]]))
QS = ["OSQ", "SQ", "RotSQ", "RaBitQ"]; QL = {"RaBitQ": "RaBitQ$^\\dagger$"}
ML = {"random": "random", "variance": "variance", "prefix": "prefix", "pca": "PCA"}
rows = []
for qi, q in enumerate(QS):
    for mi, m_ in enumerate(ML):
        lab = (f"\\multirow{{4}}{{*}}{{{QL.get(q, q)}}}" if mi == 0 else "")
        vals = [pdm(mk, q, "ndcg", m_) for mk in MODELS]
        rows.append(f"{lab} & {ML[m_]} & " + " & ".join(f"${v:+.3f}$" for v in vals) + " \\\\")
    if qi < len(QS) - 1: rows.append("\\midrule")
Path(OUT / "method_rows.tex").write_text("\n".join(rows))
rec_rows = []
for mk in MODELS:
    vals = [pdm(mk, q, "recall", m_) for q in ("OSQ", "RotSQ") for m_ in ("random", "variance", "prefix", "pca")]
    rec_rows.append(vals)
Path(OUT / "method_recall.json").write_text(json.dumps(dict(zip(MODELS, rec_rows)), indent=1))

# interventions
V = {"e5": "raw", "e5-center": "centred", "e5-abtt10": "ABTT-10", "e5-whiten": "whitened"}
rows = []
for mk, name in V.items():
    vals = []
    for q in ("OSQ", "RotSQ", "RaBitQ"):
        for met in ("recall", "ndcg"):
            r = get(q, met, mk)
            vals.append(r["per_dataset"]["fiqa"])
    rows.append(f"{name} & " + " & ".join(f"${v:+.3f}$" for v in vals) + " \\\\")
Path(OUT / "interv_rows.tex").write_text("\n".join(rows))

# absolute numbers at 2 bits/dim-equivalent memory
nd = {}
for f in ["scalar_text", "scalar_C", "pca_text", "pca_C", "bge", "method_text", "method_C"]:
    for r in json.load(open(V4 / f"{f}_ndcg.json")):
        nd[(r["model_key"], r["dataset"], r["quantizer"], r["grid_idx"], r["slicing_method"], r["retention_pct"])] = r
def absval(mk, q, key, meth, ret, idx, met):
    v = [nd[(mk, d, q, idx, meth, ret)][met] for d in DM[mk] if (mk, d, q, idx, meth, ret) in nd]
    return float(np.mean(v)) if v else None
rows = []
for met, nm in (("recall@10", "recall@10"), ("ndcg@10", "NDCG@10")):
    rows.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{nm}}}}} \\\\")
    for qi, q in enumerate(QS):
        for ci, (meth, ret, idx, cl) in enumerate([("none", 100, 1, "full"), ("pca", 50, 2, "PCA")]):
            lab = (f"\\multirow{{2}}{{*}}{{{QL.get(q, q)}}}" if ci == 0 else "")
            vals = [absval(mk, q, None, meth, ret, idx, met) for mk in MODELS]
            fm = lambda v: "--" if v is None else f"{v:.3f}"
            rows.append(f"{lab} & {cl} & " + " & ".join(fm(v) for v in vals) + " \\\\")
    rows.append("\\midrule")
rows = rows[:-1]
Path(OUT / "abs_rows.tex").write_text("\n".join(rows))

# PCA ceilings for table (50%), same datasets as Table ceil
recs2 = recs_all + json.load(open(V4 / "pca_C.json"))
D3 = dict(D2); D3['bge'] = ['fiqa']
pc = {m: float(np.mean([r["recall@10"] for r in recs2 if r["model_key"] == m and r["dataset"] in D3[m] and r["slicing_method"] == "pca"
                        and r["retention_pct"] == 50 and r["quantizer"] == "FP32"])) for m in MODELS}
Path(OUT / "pca_ceiling.json").write_text(json.dumps(pc, indent=1)); print(pc)
