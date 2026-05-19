"""Shared BEIR download/load and corpus/query size introspection (test split by default)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

DATASET_ALIASES: Dict[str, str] = {
    "fiqa": "fiqa",
    "trec-covid": "trec-covid-v2",
    "quora": "quora",
    "nfcorpus": "nfcorpus",
    "arguana": "arguana",
    "scidocs": "scidocs",
}


def beir_data_dir(dataset: str) -> Path:
    beir_name = DATASET_ALIASES[dataset]
    return Path("data") / "beir" / beir_name


def load_beir_split(
    dataset: str, split: str = "test"
) -> Tuple[Dict[str, Any], Dict[str, str], Any]:
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader

    beir_name = DATASET_ALIASES[dataset]
    data_dir = beir_data_dir(dataset)
    if not data_dir.exists():
        url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{beir_name}.zip"
        data_dir = Path(util.download_and_unzip(url, "data/beir"))
    return GenericDataLoader(str(data_dir)).load(split=split)


def load_queries_only(
    dataset: str, split: str = "test"
) -> Tuple[Dict[str, str], Any]:
    """Load only queries + qrels for a dataset without loading the corpus into RAM.

    Returns (queries, qrels) where queries maps qid -> text (filtered to qids
    present in qrels, matching the behaviour of GenericDataLoader.load()).
    The dataset must already be downloaded; call load_beir_split() once first
    if you need to trigger the download.
    """
    import csv
    import json as _json

    data_dir = beir_data_dir(dataset)
    query_file = data_dir / "queries.jsonl"
    qrels_file = data_dir / "qrels" / f"{split}.tsv"

    if not query_file.exists() or not qrels_file.exists():
        raise FileNotFoundError(
            f"queries or qrels not found for dataset '{dataset}' split '{split}'. "
            f"Run load_beir_split() first to trigger download."
        )

    queries: Dict[str, str] = {}
    with open(query_file, encoding="utf-8") as fh:
        for line in fh:
            obj = _json.loads(line)
            queries[obj["_id"]] = obj.get("text", "")

    qrels: Dict[str, Dict[str, int]] = {}
    with open(qrels_file, encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)  # skip header
        for row in reader:
            qid, cid, score = row[0], row[1], int(row[2])
            qrels.setdefault(qid, {})[cid] = score

    # Filter queries to those that appear in qrels (same as GenericDataLoader).
    queries = {qid: queries[qid] for qid in qrels if qid in queries}
    return queries, qrels


def beir_corpus_query_counts(dataset: str, split: str = "test") -> Tuple[int, int]:
    """Return (n_corpus_docs, n_queries) for the given BEIR split (default: test)."""
    corpus, queries, _ = load_beir_split(dataset, split=split)
    return len(corpus), len(queries)
