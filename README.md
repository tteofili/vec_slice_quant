# Trading Bits for Dimensions in OSQ

**Scalar Quantization vs. Vector Slicing in OSQ**

---

Production ANN retrieval systems compress embeddings via two largely independent
strategies: **scalar quantization** (reducing bit width per dimension) and
**dimensionality reduction** (retaining a subset of dimensions). This repository
contains the full experimental code, results for a systematic study of how these 
two strategies interact across four embedding model families, six
BEIR datasets, and six dimension-selection methods for the OSQ quantizer (used 
in Apache Lucene and Elasticsearch).

## Key Finding

Quantization costs consistently dominate dimensionality costs, by a factor of
4-50×, depending on the model. Halving dimensions at 4-bit quantization costs
at most 3 recall points; halving bit-width at full dimensions costs 8-28 recall
points. The gap is mediated by **embedding isotropy**: high-isotropy models
(GTE-base, JinaV3) lose essentially nothing under aggressive dimension
reduction, while anisotropic models (E5-small, Nomic-v1.5) face a modest but
real cost.

![Quantization vs dimension cost across four models](quantization_vs_dim_cost_k10.png)

Among slicing strategies, PCA is the only consistent underperformer — and its
penalty is proportional to anisotropy. The five remaining methods (prefix,
suffix, random, variance-weighted, attribution) are broadly interchangeable at
90% retention.

## Repository Structure

```
experiments/        Experiment scripts (run as Python modules)
analysis/           Metrics, isotropy index, figure generation
data/               BEIR dataset utilities and embedding caches
results/            JSON result files (one per experiment × model)
pyosq.py            Python port of Lucene's OptimizedScalarQuantizer
run_all.py          End-to-end runner
regenerate_figures.py  Rebuild all figures from existing results/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Experiments

Each experiment is a self-contained Python module. Run from the repo root:

```bash
python -m experiments.phase1_replication        # baseline replication
python -m experiments.phase2a_k_sweep           # recall vs retention sweep
python -m experiments.phase2b_isotropy          # isotropy diagnostics
python -m experiments.phase2c_equivalence       # equivalence surface
python -m experiments.phase2d_principled        # method comparison
```

Results are written to `results/` as JSON. Run everything in one shot:

```bash
python run_all.py [--model MODEL] [--datasets DATASET ...] [--runs N]
```

**Smoke test** (fast, single dataset):

```bash
python run_all.py --datasets fiqa --runs 1 \
  --phases replication_baselines isotropy_diagnostics equivalence_curves
```


## Embedding Models

Model selection is controlled via `--model`. Embeddings are cached per model
under `data/embeddings/<model_slug>/`. The four models used in the paper:

| Model | Dims | Isotropy |
|---|---|---|
| `intfloat/e5-small-v2` | 384 | 0.06 (anisotropic) |
| `Alibaba-NLP/gte-base-en-v1.5` | 768 | 0.68 (isotropic) |
| `jinaai/jina-embeddings-v3` | 1024 | 0.51 (moderate) |
| `nomic-ai/nomic-embed-text-v1.5` | 768 | 0.03 (strongly anisotropic) |

Prepare real BEIR embeddings before running experiments:

```bash
python -m data.prepare_embeddings --model intfloat/e5-small-v2
python -m data.prepare_embeddings --model Alibaba-NLP/gte-base-en-v1.5
python -m data.prepare_embeddings --model jinaai/jina-embeddings-v3
python -m data.prepare_embeddings --model nomic-ai/nomic-embed-text-v1.5
```

If embeddings are missing, scripts fall back to reproducible synthetic vectors
so the full pipeline can run end-to-end without a GPU.

## Fetching Embeddings from GCS

```bash
python run_all.py --model intfloat/e5-small-v2 \
  --gcp-bucket my-embeddings-bucket \
  --gcp-prefix embeddings
```

Expected GCS layout:

```
<gcp-prefix>/<model_slug>/<dataset>_corpus.npy
<gcp-prefix>/<model_slug>/<dataset>_queries.npy
```

KNN tester `fvec` shards are also supported and are merged and cached as `.npy`
automatically on first use.

## Quantization Details

- `quantization_bits` denotes **corpus (document) bit width**.
- **Hybrid query policy**: corpus bits ∈ {1, 2, 4} → queries quantized at 4 bits
  (asymmetric); corpus bits ≥ 8 → queries match corpus bits (symmetric).
- `pyosq.py` is a Python port of Lucene's `OptimizedScalarQuantizer`, per-vector
  centroids, MSE grid initialisation, anisotropic interval refinement.
- `pyrabitq.py` is a simplified Python port of [RaBitQ](https://github.com/VectorDB-NTU/RaBitQ-Library).

## Metrics

| Metric | Description |
|---|---|
| `recall` / `recall_ann_fidelity` | Overlap between OSQ top-k and exact inner-product top-k on the sliced embeddings |
| `recall_beir_qrels` | Mean per-query BEIR relevance recall@k against `qrels/test.tsv` labels |

## License

[Apache 2.0](LICENSE).
