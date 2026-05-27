"""
Statistical significance tests for headline claims in
"Trading Bits for Dimensions: Scalar Quantization vs. Vector Slicing".

Runs paired two-sided t-tests (paired across datasets per model) and
reports mean differences, 95% CIs, p-values, and Cohen's d for the
four main claims:

  (A) Quantization cost >> dimension-reduction cost
  (B) Variance-weighted dominates coordinate-preserving methods
  (C) PCA is consistently inferior
  (D) Dimensional cost is larger for low-isotropy (E5-small) than high-isotropy models

Usage:
    python -m experiments.significance_tests
    python -m experiments.significance_tests --out results/significance.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

DATASETS = ["fiqa", "trec-covid", "quora", "nfcorpus", "arguana", "scidocs"]
MODELS = [
    "intfloat/e5-small-v2",
    "Alibaba-NLP/gte-base-en-v1.5",
    "jinaai/jina-embeddings-v3",
]
MODEL_SLUG = {
    "intfloat/e5-small-v2": "intfloat_e5-small-v2",
    "Alibaba-NLP/gte-base-en-v1.5": "Alibaba-NLP_gte-base-en-v1.5",
    "jinaai/jina-embeddings-v3": "jinaai_jina-embeddings-v3",
    "nomic-ai/nomic-embed-text-v1.5": "nomic-ai_nomic-embed-text-v1.5",
}
RESULTS_DIR = Path("results")


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _load_records(model: str) -> List[dict]:
    """Load equivalence + method_comparison records for a model (merged)."""
    slug = MODEL_SLUG[model]
    records: List[dict] = []
    for prefix in ("equivalence", "method_comparison"):
        path = RESULTS_DIR / f"{prefix}_{slug}.json"
        if not path.exists():
            path = RESULTS_DIR / f"{prefix}.json"
        if not path.exists():
            continue
        with path.open() as f:
            data = json.load(f)
        recs = data["records"] if isinstance(data, dict) else data
        records += [r for r in recs
                    if r.get("embedding_model", model) == model
                    or r.get("embedding_model") is None]
    return records


def _mean_recall(records: List[dict], *, dataset: str, method: str,
                 bits: int, retention: int, k: int = 10) -> float:
    vals = [
        r["recall"] for r in records
        if r["dataset"] == dataset
        and r["slicing_method"] == method
        and r["quantization_bits"] == bits
        and r["retention_pct"] == retention
        and r["k"] == k
    ]
    return float(np.mean(vals)) if vals else float("nan")


def _per_dataset_means(records: List[dict], *, method: str, bits: int,
                       retention: int, k: int = 10) -> np.ndarray:
    """Return mean recall for each dataset (length = len(DATASETS))."""
    return np.array([_mean_recall(records, dataset=ds, method=method,
                                  bits=bits, retention=retention, k=k)
                     for ds in DATASETS])


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def _paired_ttest(a: np.ndarray, b: np.ndarray
                  ) -> Tuple[float, float, float, float]:
    """
    Paired two-sided t-test of (a - b).

    Returns (mean_diff, ci_half, t_stat, p_value) where the 95% CI is
    mean_diff ± ci_half.  Drops NaN pairs.
    """
    mask = ~(np.isnan(a) | np.isnan(b))
    diff = (a - b)[mask]
    n = len(diff)
    if n < 2:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean_diff = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / math.sqrt(n))
    t_stat, p_value = stats.ttest_rel(a[mask], b[mask])
    ci_half = float(stats.t.ppf(0.975, df=n - 1) * se)
    return mean_diff, ci_half, float(t_stat), float(p_value)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    mask = ~(np.isnan(a) | np.isnan(b))
    diff = (a - b)[mask]
    if len(diff) < 2:
        return float("nan")
    return float(np.mean(diff) / np.std(diff, ddof=1))


def _summarise(label: str, a: np.ndarray, b: np.ndarray,
               a_label: str, b_label: str) -> dict:
    mean_diff, ci_half, t_stat, p_val = _paired_ttest(a, b)
    d = _cohens_d(a, b)
    return {
        "test": label,
        "comparison": f"{a_label} vs {b_label}",
        "mean_diff": round(mean_diff, 4),
        "ci_95_half": round(ci_half, 4),
        "t_stat": round(t_stat, 3),
        "p_value": round(p_val, 4),
        "cohens_d": round(d, 3),
        "significant_at_05": bool(p_val < 0.05) if not math.isnan(p_val) else None,
        "n_datasets": int((~np.isnan(a - b)).sum()),
    }


# ---------------------------------------------------------------------------
# Claim tests
# ---------------------------------------------------------------------------

def test_claim_A(records: List[dict], model: str, k: int = 10) -> List[dict]:
    """
    Claim A: Quantization bit-width drop costs much more than halving dimensions.

    Test: recall(4b, 100%) - recall(2b, 100%) >> recall(4b, 100%) - recall(4b, 50%)
    i.e. quant_cost > dim_cost across datasets.
    """
    ref = _per_dataset_means(records, method="none", bits=4, retention=100, k=k)
    r4b_100 = _per_dataset_means(records, method="random", bits=4, retention=100, k=k)
    r2b_100 = _per_dataset_means(records, method="random", bits=2, retention=100, k=k)
    r4b_50  = _per_dataset_means(records, method="random", bits=4, retention=50,  k=k)

    quant_cost = r4b_100 - r2b_100   # positive: loss from going 4→2 bit
    dim_cost   = r4b_100 - r4b_50    # positive: loss from going 100→50%

    return [_summarise(
        f"Claim A ({model}): quant cost > dim cost",
        quant_cost, dim_cost,
        "4b→2b recall drop", "100%→50% dim recall drop",
    )]


def test_claim_B(records: List[dict], model: str, k: int = 10) -> List[dict]:
    """
    Claim B: Variance-weighted is the most consistent coordinate-preserving method.

    Tests variance vs random, prefix, suffix at (4b, 90%) across datasets.
    """
    var = _per_dataset_means(records, method="variance", bits=4, retention=90, k=k)
    results = []
    for other in ["random", "prefix", "suffix"]:
        other_arr = _per_dataset_means(records, method=other, bits=4, retention=90, k=k)
        results.append(_summarise(
            f"Claim B ({model}): variance > {other} @ 4b/90%",
            var, other_arr,
            "variance-weighted", other,
        ))
    return results


def test_claim_C(records: List[dict], model: str, k: int = 10) -> List[dict]:
    """
    Claim C: PCA is consistently inferior to all coordinate-preserving methods.

    Tests best_coord_preserving - PCA at (4b, 90%) across datasets.
    """
    pca = _per_dataset_means(records, method="pca", bits=4, retention=90, k=k)
    results = []
    for other in ["random", "variance", "prefix", "suffix"]:
        other_arr = _per_dataset_means(records, method=other, bits=4, retention=90, k=k)
        results.append(_summarise(
            f"Claim C ({model}): {other} > PCA @ 4b/90%",
            other_arr, pca,
            other, "PCA",
        ))
    return results


def test_claim_D_cross_model(all_records: Dict[str, List[dict]],
                              k: int = 10) -> List[dict]:
    """
    Claim D: E5-small has significantly larger dimensional cost than GTE-base / JinaV3.

    Dimensional cost = recall(random, 4b, 100%) - recall(random, 4b, 50%) per dataset.
    Compare E5-small dim_cost vs GTE dim_cost and JinaV3 dim_cost (unpaired, across datasets).
    """
    def dim_cost(records: List[dict]) -> np.ndarray:
        full = _per_dataset_means(records, method="random", bits=4, retention=100, k=k)
        half = _per_dataset_means(records, method="random", bits=4, retention=50,  k=k)
        return full - half

    e5_cost  = dim_cost(all_records["intfloat/e5-small-v2"])
    gte_cost = dim_cost(all_records["Alibaba-NLP/gte-base-en-v1.5"])
    jin_cost = dim_cost(all_records["jinaai/jina-embeddings-v3"])

    results = []
    for high_iso_name, high_iso_cost in [
        ("GTE-base", gte_cost), ("JinaV3", jin_cost)
    ]:
        results.append(_summarise(
            f"Claim D: E5-small dim-cost > {high_iso_name} dim-cost",
            e5_cost, high_iso_cost,
            "E5-small dim-cost", f"{high_iso_name} dim-cost",
        ))
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_all(k: int = 10) -> List[dict]:
    all_records: Dict[str, List[dict]] = {}
    for model in MODELS:
        all_records[model] = _load_records(model)

    results: List[dict] = []
    for model in MODELS:
        records = all_records[model]
        results += test_claim_A(records, model, k=k)
        results += test_claim_B(records, model, k=k)
        results += test_claim_C(records, model, k=k)
    results += test_claim_D_cross_model(all_records, k=k)
    return results


def _print_results(results: List[dict]) -> None:
    print(f"\n{'='*80}")
    print("SIGNIFICANCE TEST RESULTS")
    print(f"{'='*80}\n")
    for r in results:
        sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 else "*" if r["p_value"] < 0.05 else "ns"
        print(f"[{sig:3s}] {r['test']}")
        print(f"      {r['comparison']}")
        print(f"      mean_diff={r['mean_diff']:+.4f}  95%CI=[{r['mean_diff']-r['ci_95_half']:.4f}, {r['mean_diff']+r['ci_95_half']:.4f}]")
        print(f"      p={r['p_value']:.4f}  t={r['t_stat']:.3f}  Cohen's d={r['cohens_d']:.3f}  n={r['n_datasets']}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    results = run_all(k=args.k)
    _print_results(results)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump(results, f, indent=2)
        print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
