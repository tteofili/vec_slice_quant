# vec_slice_quant

Research scaffold for studying equivalence curves between vector dimension slicing and scalar quantization in ANN retrieval.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Datasets and embedding models

- **Default BEIR-style datasets**: `fiqa`, `trec-covid`, `quora`, `nfcorpus`, `arguana`, `scidocs`.
- **Model selection** is controlled with `--model` (also used by `run_all.py` and `data.prepare_embeddings`). Cache paths are per model under `data/embeddings/<model_slug>/` so different embedding spaces do not overwrite each other.
- **Examples**:
  - `jinaai/jina-embeddings-v3` (default)
  - `intfloat/e5-small-v2` (E5 small; `data/prepare_embeddings.py` adds E5 `query:` / `passage:` prefixes)
  - `Cohere/Cohere-embed-english-v3.0` (Cohere v3; `data/prepare_embeddings.py` uses `input_type=search_query|search_document` when the installed SentenceTransformers wrapper supports it)
- If you use synthetic vectors (no prepared `.npy` cache), you can set `--embed-dim` or rely on a small set of built-in heuristics in `experiments/common.py`.

Run each experiment module from repo root:

```bash
python -m experiments.phase1_replication
python -m experiments.phase2a_k_sweep
python -m experiments.phase2b_isotropy
python -m experiments.phase2c_equivalence
python -m experiments.phase2d_principled
```

Results are written under `results/` as JSON.

## Metrics and quantization

- **`recall` / `recall_ann_fidelity`**: Unordered overlap between the OSQ top‑`k` retrieval and the exact inner‑product (`q @ corpus.T`) top‑`k` on the **same** sliced embeddings (ANN fidelity vs exact similarity in embedding space).

- **`recall_beir_qrels`**: Mean per‑query BEIR relevance recall@`k`, using labels from `data/beir/<dataset>/qrels/test.tsv`. This is meaningful when query/corpus embedding rows align with **`python -m data.prepare_embeddings`** iteration order (`python -m experiments.*` consumes those caches). Rows are keyed with `qb_doc`, `qb_query`, and **`quantization_mode`**. When rows cannot be aligned to BEIR layouts, this field is `null` (e.g. synthetic vectors with matching sizes).

- **Quantization policy**: `quantization_bits` denotes **document (corpus) OSQ bits**. **Query bits** follow a hybrid schedule: doc bits ∈ {1,2,4} ⇒ **queries are quantized at 4 bits**; doc bits ∈ {8, …} ⇒ **queries match corpus bits**. `quantization_mode` is **`asymmetric`** when doc vs query widths differ (1‑ or 2‑bit corpus with 4‑bit queries) and **`symmetric`** otherwise (≥4‑bit corpus with matched query widths).

Plots under `paper/figures/` include **`phase*_..._recall_vs_memory`** (ANN fidelity) plus optional **`phase*_beir_recall_vs_memory`** when BEIR relevance recall is populated. Tradeoff plots use linestyle by **`quantization_mode`** where it varies.

Run all phases plus summary plotting:

```bash
python run_all.py
```

Descriptive experiment names for `--phases`:

- `replication_baselines` (legacy alias: `phase1`)
- `method_sweep_multi_k` (legacy alias: `phase2a`)
- `isotropy_diagnostics` (legacy alias: `phase2b`)
- `equivalence_curves` (legacy alias: `phase2c`)
- `principled_method_comparison` (legacy alias: `phase2d`)

Run a faster smoke workflow:

```bash
python run_all.py --datasets fiqa --runs 1 --phases phase1 phase2b phase2c
python run_all.py --datasets fiqa --runs 1 --phases replication_baselines isotropy_diagnostics equivalence_curves
```

Fetch embeddings from GCS before synthetic fallback:

```bash
python run_all.py --model jinaai/jina-embeddings-v3 --gcp-bucket gs://my-embeddings-bucket
python run_all.py --model intfloat/e5-small-v2 --gcp-bucket my-embeddings-bucket --gcp-prefix embeddings
```

Expected object layout in GCS:

- `<gcp-prefix>/<model_slug>/<dataset>_corpus.npy`
- `<gcp-prefix>/<model_slug>/<dataset>_queries.npy`

(`model_slug` matches local cache naming, e.g. `jinaai__jina-embeddings-v3`.)

KNN index tester `fvec` layout is also supported (download + local conversion):

- `<gcp-prefix>/<datasetAlias>-<modelAlias>/queries-<datasetAlias>-<modelAlias>-0.fvec`
- `<gcp-prefix>/<datasetAlias>-<modelAlias>/corpus-<datasetAlias>-<modelAlias>-0.fvec`
- `<gcp-prefix>/<datasetAlias>-<modelAlias>/corpus-<datasetAlias>-<modelAlias>-1.fvec`
- `...` (contiguous shard indices)

For example:

- `embeddings/fiqa-E5-small/queries-fiqa-E5-small-0.fvec`
- `embeddings/fiqa-E5-small/corpus-fiqa-E5-small-0.fvec`
- `embeddings/fiqa-E5-small/corpus-fiqa-E5-small-1.fvec`

When `fvec` files are found, scripts convert them once into:

- `data/embeddings/<model_slug>/<dataset>_corpus.npy`
- `data/embeddings/<model_slug>/<dataset>_queries.npy`

and then reuse those cached `.npy` files on subsequent runs.

Regenerate Matplotlib figures from existing `results/*.json`:

```bash
python regenerate_figures.py
python regenerate_figures.py --phases phase1 phase2c --results-dir results --output-dir paper/figures
python regenerate_figures.py --phases replication_baselines equivalence_curves --results-dir results --output-dir paper/figures
python regenerate_figures.py --ks 10 50 100 --max-plots-per-phase 24
```

To generate real BEIR embeddings with Jina v3 before running experiments:

```bash
pip install -r requirements.txt
python -m data.prepare_embeddings --model jinaai/jina-embeddings-v3
python -m data.prepare_embeddings --model intfloat/e5-small-v2
python -m data.prepare_embeddings --model Cohere/Cohere-embed-english-v3.0
```

## Notes

- If embeddings are missing in `data/embeddings`, experiment scripts generate reproducible synthetic vectors so the pipeline can run end-to-end.
- With `--gcp-bucket`, experiment scripts first try downloading missing `.npy` files from `https://storage.googleapis.com/<bucket>/...`; if `google-cloud-storage` is installed, they use the GCS client (ADC/service account) first.
- If model-scoped `.npy` files are not available in GCS, scripts then try the KNN tester `fvec` layout and merge corpus shards in numeric order before caching locally as `.npy`.
- Default runs include six BEIR-style dataset ids; for meaningful retrieval metrics, materialize `data/embeddings/...` first via `data.prepare_embeddings`.
- `pyosq.py` is a Python port of Lucene’s `OptimizedScalarQuantizer` (per-vector centroids, MSE grid init, anisotropic interval refinement). `index.py` uses `scalar_quantize` + `reconstruct_dot_product` for approximate dot scores.
- `run_all.py` and `regenerate_figures.py` write Matplotlib PNG figures to `paper/figures`.

## Figure Types

- **Tradeoff errorbar plots**: points are per-configuration means across runs; vertical error bars show run-to-run standard deviation. This reduces overlap and preserves uncertainty. **Full-dimension baseline** (`slicing_method=none`, 100% retention) appears as **black stars** with the same error bars when those rows exist in the results JSON (re-run experiments after adding the baseline runs if needed). **ANN** curves use `recall` (exact‑IP fidelity); **`phase*_beir_recall_vs_memory`** use `recall_beir_qrels`. Linestyle distinguishes **`quantization_mode`** (asymmetric vs symmetric query/doc bit widths).
- **Retention sweep plots**: `retention_pct` on the x-axis with one colored line+errorbar series per `slicing_method`, comparing strategies at a fixed `dataset`, `k`, and `quantization_bits`. For Phase 2A, y-values are **mean** recall with vertical bars for **std across runs** (aggregated in `analysis/figure_generation.py` with `_phase2a_recall_retention_group_cols`). A **dashed horizontal line** marks the **full-dimension** reference (`none` @ 100% retention) when present in the Phase 2A JSON.
- **Phase 2A recall-vs-retention plots**: `paper/figures/phase2a_recall_vs_retention_{dataset}_qb{qb}_k{k}.png`. Legends include the Phase 2A method grid: `prefix`, `suffix`, `random`, `variance`, `pca`, and `attribution` (or whatever you configure in the sweep).
- **Phase 2B geometry plots**: variance profile by dimension (full raw embedding; legend/title label it as full-dim), isotropy-vs-retention, and dot-product-variance-vs-retention; the **unsliced corpus** reference is a **dashed horizontal line** when a `none` / 100% row is in the aggregated table.
- **Phase 2C equivalence plots**: recall-memory tradeoff plots by `k` (with the same **none** baseline stars as other tradeoffs) plus iso-recall equivalence contours when available; the Phase 2C iso-recall figure includes a **vertical line at 100% retention** to mark full-dimension (all axes kept) on the retention axis.
- **Phase 2C recall surfaces (quantization vs retention)**: heatmaps and filled contours on the `(quantization_bits, retention_pct)` grid. **ANN** (default): `phase2c_equivalence_surface_{heatmap,contour}_{dataset}_{method}_k{k}.png`. **BEIR** (when `recall_beir_qrels_mean` is populated): parallel `phase2c_equivalence_surface_{heatmap,contour}_beir_{dataset}_{method}_k{k}.png`. **Per-method** aggregates across datasets (full-dim normalized): `..._heatmap_aggregate_{method}_k{k}.png` (ANN) and `..._heatmap_aggregate_beir_{method}_k{k}.png` (BEIR). **Grand** aggregate: `..._heatmap_aggregate_all_k{k}.png` / `..._contour_aggregate_all_k{k}.png`. **Per-method iso-recall** small multiples: `phase2c_iso_recall_per_method_k{k}.png`. **Cross-model** grand surface: `python regenerate_figures.py --phases equivalence_curves --cross-model-equivalence MODEL1 MODEL2 ...` → `phase2c_equivalence_surface_{heatmap,contour}_aggregate_all_models_k{k}.png`.
- **Naming convention**: files in `paper/figures` follow `phaseX_<plot_type>_<facets>.png`, with dataset-specific tradeoff files like `phase2a_recall_vs_memory_errorbar_k50_fiqa.png`.
- If you changed the Phase 2A method grid, re-run `python -m experiments.phase2a_k_sweep` before regenerating figures so the new methods appear in `phase2a` plots.
