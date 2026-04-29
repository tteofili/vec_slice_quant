from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import List

import numpy as np
from tqdm import tqdm

from data.beir_dataset import DATASET_ALIASES, load_beir_split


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
    parser.add_argument(
        "--query-limit",
        type=int,
        default=None,
        help="If set, cap the number of queries (default: all queries in the selected split).",
    )
    parser.add_argument(
        "--beir-split",
        default="test",
        help="BEIR data split for corpus+queries (default: test).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-encode and overwrite existing corpus/query .npy files.",
    )
    return parser.parse_args()


def _is_e5_model(model_name: str) -> bool:
    return "e5" in model_name.lower()


def _is_cohere_model(model_name: str) -> bool:
    return "cohere" in model_name.lower()


def _is_jina_v5_model(model_name: str) -> bool:
    m = model_name.lower()
    return "jina" in m and "v5" in m


def _cohere_model_name(model_id: str) -> str:
    # e.g. "Cohere/Cohere-embed-english-v3.0" -> "embed-english-v3.0"
    name = model_id.split("/")[-1]
    name = re.sub(r"^cohere-", "", name, flags=re.IGNORECASE)
    return name


def _load_model(model_id: str):
    if _is_cohere_model(model_id):
        try:
            import cohere
        except ImportError as exc:
            raise RuntimeError(
                "Cohere model requested but `cohere` package is not installed. "
                "Install it with `pip install cohere` and set COHERE_API_KEY."
            ) from exc
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Cohere model requested but COHERE_API_KEY is not set."
            )
        return {"provider": "cohere", "client": cohere.Client(api_key), "model_id": model_id}

    from sentence_transformers import SentenceTransformer

    kwargs = {"trust_remote_code": True}
    if _is_jina_v5_model(model_id):
        kwargs["model_kwargs"] = {"default_task": "retrieval"}
    return SentenceTransformer(model_id, **kwargs)


def _encode_batch(model, model_id: str, batch: List[str], *, kind: str) -> np.ndarray:
    if isinstance(model, dict) and model.get("provider") == "cohere":
        input_type = "search_query" if kind == "query" else "search_document"
        model_name = _cohere_model_name(str(model.get("model_id", model_id)))
        resp = model["client"].embed(
            texts=batch,
            model=model_name,
            input_type=input_type,
        )
        return np.asarray(resp.embeddings, dtype=np.float32)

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
            return model.encode(batch, convert_to_numpy=True, show_progress_bar=False).astype(
                np.float32
            )

    return model.encode(batch, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def _encode_texts(
    model, model_id: str, texts: List[str], batch_size: int, kind: str
) -> np.ndarray:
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

    model = _load_model(args.model)

    for dataset in args.datasets:
        corpus_path = out_root / f"{dataset}_corpus.npy"
        queries_path = out_root / f"{dataset}_queries.npy"
        if (
            not args.overwrite
            and corpus_path.exists()
            and queries_path.exists()
        ):
            print(f"[skip] {dataset}: embeddings already exist for model={args.model}")
            continue

        if dataset not in DATASET_ALIASES:
            raise ValueError(f"Unknown dataset '{dataset}' (not in {sorted(DATASET_ALIASES)})")
        corpus, queries, _ = load_beir_split(dataset, split=args.beir_split)
        corpus_texts = [doc.get("text", "") for doc in corpus.values()]
        query_texts = [q for q in queries.values()]
        if args.query_limit is not None:
            query_texts = query_texts[: int(args.query_limit)]

        print(f"[{dataset}] encoding corpus={len(corpus_texts)} queries={len(query_texts)}")
        corpus_emb = _encode_texts(
            model, args.model, corpus_texts, batch_size=128, kind="passage"
        )
        query_emb = _encode_texts(
            model, args.model, query_texts, batch_size=128, kind="query"
        )

        np.save(corpus_path, corpus_emb)
        np.save(queries_path, query_emb)
        print(f"[{dataset}] saved {corpus_path} and {queries_path}")


if __name__ == "__main__":
    main()
