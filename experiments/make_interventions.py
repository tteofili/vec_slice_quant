"""
experiments/make_interventions.py
=================================
Generate controlled-isotropy variants of a real embedding set (provenance for the
data/embeddings/<model>_{center,abtt10,whiten} directories).  Statistics (mean, SVD of
the first 20k centred corpus rows) come from the CORPUS only and are applied to corpus
and queries alike; outputs are re-normalised.

  python -m experiments.make_interventions --model intfloat_e5-small-v2 --dataset fiqa \
         --kinds center abtt10 whiten
"""
import argparse
from pathlib import Path
import numpy as np
from experiments.isotropy_predictor import intervene

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--kinds", nargs="+", default=["center", "abtt10", "whiten"])
ap.add_argument("--root", default="data/embeddings")
ap.add_argument("--check", action="store_true", help="only compare with existing files")
a = ap.parse_args()
root = Path(a.root)
C = np.load(root / a.model / f"{a.dataset}_corpus.npy").astype(np.float32)
Q = np.load(root / a.model / f"{a.dataset}_queries.npy").astype(np.float32)
for k in a.kinds:
    A, B = intervene(C, Q, k)
    out = root / f"{a.model}_{k}"
    if a.check:
        old = np.load(out / f"{a.dataset}_corpus.npy")
        print(k, "max |diff| corpus:", float(np.abs(old[:1000] - A[:1000]).max()))
        continue
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{a.dataset}_corpus.npy", A); np.save(out / f"{a.dataset}_queries.npy", B)
    print("wrote", out)
