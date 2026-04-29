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


def beir_corpus_query_counts(dataset: str, split: str = "test") -> Tuple[int, int]:
    """Return (n_corpus_docs, n_queries) for the given BEIR split (default: test)."""
    corpus, queries, _ = load_beir_split(dataset, split=split)
    return len(corpus), len(queries)
