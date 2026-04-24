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

Run all phases plus summary plotting:

```bash
python run_all.py
```

Run a faster smoke workflow:

```bash
python run_all.py --datasets fiqa --runs 1 --phases phase1 phase2b phase2c
```

Regenerate Matplotlib figures from existing `results/*.json`:

```bash
python regenerate_figures.py
python regenerate_figures.py --phases phase1 phase2c --results-dir results --output-dir paper/figures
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
- Default runs include six BEIR-style dataset ids; for meaningful retrieval metrics, materialize `data/embeddings/...` first via `data.prepare_embeddings`.
- `pyosq.py` is a Python port of Lucene’s `OptimizedScalarQuantizer` (per-vector centroids, MSE grid init, anisotropic interval refinement). `index.py` uses `scalar_quantize` + `reconstruct_dot_product` for approximate dot scores.
- `run_all.py` and `regenerate_figures.py` write Matplotlib PNG figures to `paper/figures`.

## Figure Types

- **Tradeoff errorbar plots**: points are per-configuration means across runs; vertical error bars show run-to-run standard deviation. This reduces overlap and preserves uncertainty. **Full-dimension baseline** (`slicing_method=none`, 100% retention) appears as **black stars** with the same error bars when those rows exist in the results JSON (re-run experiments after adding the baseline runs if needed).
- **Retention sweep plots**: `retention_pct` on the x-axis with one colored line+errorbar series per `slicing_method`, comparing strategies at a fixed `dataset`, `k`, and `quantization_bits`. For Phase 2A, y-values are **mean** recall with vertical bars for **std across runs** (aggregated in `analysis/figure_generation.py` with `_phase2a_recall_retention_group_cols`). A **dashed horizontal line** marks the **full-dimension** reference (`none` @ 100% retention) when present in the Phase 2A JSON.
- **Phase 2A recall-vs-retention plots**: `paper/figures/phase2a_recall_vs_retention_{dataset}_qb{qb}_k{k}.png`. Legends include the Phase 2A method grid: `prefix`, `suffix`, `random`, `variance`, `pca`, and `attribution` (or whatever you configure in the sweep).
- **Phase 2B geometry plots**: variance profile by dimension (full raw embedding; legend/title label it as full-dim), isotropy-vs-retention, and dot-product-variance-vs-retention; the **unsliced corpus** reference is a **dashed horizontal line** when a `none` / 100% row is in the aggregated table.
- **Phase 2C equivalence plots**: recall-memory tradeoff plots by `k` (with the same **none** baseline stars as other tradeoffs) plus iso-recall equivalence contours when available; the Phase 2C iso-recall figure includes a **vertical line at 100% retention** to mark full-dimension (all axes kept) on the retention axis.
- **Naming convention**: files in `paper/figures` follow `phaseX_<plot_type>_<facets>.png`, with dataset-specific tradeoff files like `phase2a_recall_vs_memory_errorbar_k50_fiqa.png`.
- If you changed the Phase 2A method grid, re-run `python -m experiments.phase2a_k_sweep` before regenerating figures so the new methods appear in `phase2a` plots.
