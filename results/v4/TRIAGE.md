# Dataset / embedding triage (v4)

Source: `results/dataset_triage.json` (`python -m analysis.dataset_triage`), 300 queries, exact float32,
slice50 = recall@10 in the FULL space of a 50% slice (random = mean of 3 seeds).

## Classes (empirical, not by model name)

| class | models | defining signature | datasets used (qrels) |
|---|---|---|---|
| **A  E5-like** | e5-small-v2 | non-MRL, flat coordinates (cv 0.12-0.19), high effective rank (0.22-0.35), mean energy ~0.8; every slice method costs ~50% of neighbours at 50% dims, random ≈ variance ≈ prefix | fiqa, scidocs, arguana, nfcorpus, quora100k (trec-covid in triage only) |
| **B  MRL-trained** | nomic-v1.5, jina-v3 | prefix ≥ variance > random at 50% (nomic +0.03 over random, jina +0.14); jina additionally has concentrated coordinates (cv 0.8-1.0) | same five datasets |
| **C  general non-MRL, low rank** | gte-base-en-v1.5, arctic-embed, bge-large | low eff. rank (0.07-0.24); gte has outlier coordinates (cv 0.33, mean energy 0.2) → variance slicing helps (+0.05); arctic/bge flat (cv 0.1-0.2) → no method helps | fiqa, quora100k, dbpedia100k (gte, arctic; recall-only); bge: fiqa only |

Confounds to state: class B is MRL by training, A and C are not; within B and C the coordinate-concentration
signature differs (nomic flat vs jina concentrated, gte concentrated vs arctic/bge flat), which is what
the slicing-method ranking follows. One model is the only member of class A; bge is a single dataset.

## Dataset caveats (honest)

* **fiqa** (57k docs, 648 test queries): the cleanest set, present for all 6 models; 621 query ids numerically collide with corpus ids (accidental, NOT self-matches; not excluded).
* **scidocs / nfcorpus / arguana**: only e5, nomic, jina (no GTE/arctic/bge embeddings available locally). nfcorpus is tiny (3.6k docs, 323 queries) → PQ-family memorises; ceilings noisy.
* **arguana**: query IS a corpus doc for 1298/1406 queries (same id and text) → excluded from every ranked list (ground truth, quantised search, NDCG). Earlier results (v3) did not do this.
* **quora100k**: shared 100k-doc subsample of the 522k corpus (all qrels-relevant docs + seeded random fill, `data/make_subsample.py`); fewer distractors than full Quora → optimistic absolute numbers; near-duplicate questions under other ids are not excluded. Full Quora must be run on a bigger machine.
* **dbpedia100k**: random 100k of 4.6M docs, first 467 queries, NO qrels locally → full-space recall only, gte/arctic only. hotpotqa: not used (no qrels, large).
* **trec-covid**: 50 queries, 129k docs → only in triage ceilings, not in v4 quantiser runs.
* ES `.data` E5 is a different variant from the repo E5 → not mixed in.
* Ceilings are dataset dependent for the same model (GTE random50: quora 0.87, fiqa 0.75, dbpedia 0.63) → never pool without per-dataset reporting.
* Query counts: 300 per cell (TREC-COVID would be 50; quora100k 10k available); CIs are query-bootstrap only (no seed/corpus resampling).
