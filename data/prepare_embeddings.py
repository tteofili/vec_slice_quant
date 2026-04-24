from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List

import numpy as np
from tqdm import tqdm


DATASET_ALIASES = {
    "fiqa": "fiqa",
    "trec-covid": "trec-covid-v2",
    "quora": "quora",
    "nfcorpus": "nfcorpus",
    "arguana": "arguana",
    "scidocs": "scidocs",
}


def _model_slug(model: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip())
    s = s.replace("/", "__")
    return s or "model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["fiqa", "trec-covid", "quora", "nfcorpus", "arguana", "scidocs"],
    )
    parser.add_argument("--out-dir", default="data/embeddings")
    parser.add_argument("--model", default="jinaai/jina-embeddings-v3")
    parser.add_argument("--query-limit", type=int, default=1000)
    return parser.parse_args()


def _load_beir_split(dataset: str):
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader

    beir_name = DATASET_ALIASES[dataset]
    data_dir = Path("data") / "beir" / beir_name
    if not data_dir.exists():
        url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{beir_name}.zip"
        data_dir = Path(util.download_and_unzip(url, "data/beir"))
    return GenericDataLoader(str(data_dir)).load(split="test")


def _is_e5_model(model_name: str) -> bool:
    return "e5" in model_name.lower()


def _is_cohere_model(model_name: str) -> bool:
    return "cohere" in model_name.lower()


def _encode_batch(model, model_id: str, batch: List[str], *, kind: str) -> np.ndarray:
    # E5 family (common convention)
    if _is_e5_model(model_id):
        if kind == "query":
            texts = [f"query: {t}" for t in batch]
        else:
            texts = [f"passage: {t}" for t in batch]
        return model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    # Cohere v3 (often expects input_type for search)
    if _is_cohere_model(model_id):
        input_type = "search_query" if kind == "query" else "search_document"
        try:
            return model.encode(
                batch,
                convert_to_numpy=True,
                show_progress_bar=False,
                input_type=input_type,
            ).astype(np.float32)
        except TypeError:
            # Fall back to plain encoding if the installed wrapper doesn't support input_type
            return model.encode(batch, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    return model.encode(batch, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def _encode_texts(model, model_id: str, texts: List[str], batch_size: int, kind: str) -> np.ndarray:
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding", leave=False):
        batch = texts[i : i + batch_size]
        emb = _encode_batch(model, model_id, batch, kind=kind)
        embeddings.append(emb)
    if not embeddings:
        return np.zeros((0, 0), dtype=np.float32)
    return np.vstack(embeddings)


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir) / _model_slug(args.model)
    out_root.mkdir(parents=True, exist_ok=True)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model, trust_remote_code=True)

    for dataset in args.datasets:
        corpus_path = out_root / f"{dataset}_corpus.npy"
        queries_path = out_root / f"{dataset}_queries.npy"
        if corpus_path.exists() and queries_path.exists():
            print(f"[skip] {dataset}: embeddings already exist for model={args.model}")
            continue

        corpus, queries, _ = _load_beir_split(dataset)
        corpus_texts = [doc.get("text", "") for doc in corpus.values()]
        query_texts = [q for q in queries.values()][: args.query_limit]

        print(f"[{dataset}] encoding corpus={len(corpus_texts)} queries={len(query_texts)}")
        corpus_emb = _encode_texts(model, args.model, corpus_texts, batch_size=128, kind="passage")
        query_emb = _encode_texts(model, args.model, query_texts, batch_size=128, kind="query")

        np.save(corpus_path, corpus_emb)
        np.save(queries_path, query_emb)
        print(f"[{dataset}] saved {corpus_path} and {queries_path}")


if __name__ == "__main__":
    main()
