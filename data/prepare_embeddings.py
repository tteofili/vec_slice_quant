from __future__ import annotations

import argparse
import gc
import os
import re
from pathlib import Path
from typing import List, Optional

import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm

from data.beir_dataset import DATASET_ALIASES, load_beir_split


def _clear_device_cache() -> None:
    """Release cached (but unused) tensors from the active PyTorch device.

    On Apple Silicon this drains the MPS allocator's pool; on CUDA it drains
    the CUDA cache.  Must be called periodically during long streaming loops
    to prevent the MPS allocator from accumulating memory until a hard crash.
    """
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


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
        "--batch-size",
        type=int,
        default=128,
        help="Encode batch size (lower uses less GPU memory; default 128).",
    )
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
    parser.add_argument(
        "--mmap-write",
        action="store_true",
        help=(
            "Write each embedding matrix via a memory-mapped .npy file to cap RAM during "
            "prepare_embeddings (eval code still uses np.load without mmap unless changed)."
        ),
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help=(
            "Load model weights in float16 to halve model RAM. "
            "Embeddings are still saved as float32. "
            "Recommended for large models (bge-large, jina-v3) on memory-constrained machines."
        ),
    )
    parser.add_argument(
        "--stream-corpus",
        action="store_true",
        help=(
            "Encode corpus documents one batch at a time without ever materialising the full "
            "text list in RAM. Implies --mmap-write for the corpus. "
            "Use for large corpora (>100k docs) with large models to avoid OOM."
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        help=(
            "PyTorch device for encoding, e.g. 'cpu', 'cuda', 'mps'. "
            "Defaults to auto-detect. Use 'cpu' if MPS causes segfaults on Apple Silicon."
        ),
    )
    parser.add_argument(
        "--corpus-sample",
        type=int,
        default=None,
        help=(
            "Subsample the corpus to at most this many documents. "
            "All documents referenced in qrels are always included so that "
            "evaluation remains valid; remaining slots are filled randomly (seed=42). "
            "A sidecar <dataset>_corpus_ids.json is written alongside the .npy so "
            "the evaluation pipeline knows which doc IDs were encoded."
        ),
    )
    return parser.parse_args()


def _is_e5_model(model_name: str) -> bool:
    return "e5" in model_name.lower()


def _is_cohere_model(model_name: str) -> bool:
    return "cohere" in model_name.lower()


def _is_jina_v5_model(model_name: str) -> bool:
    m = model_name.lower()
    return "jina" in m and "v5" in m


def _is_bge_model(model_name: str) -> bool:
    return "bge" in model_name.lower()


def _is_nomic_model(model_name: str) -> bool:
    return "nomic" in model_name.lower()


def _cohere_model_name(model_id: str) -> str:
    # e.g. "Cohere/Cohere-embed-english-v3.0" -> "embed-english-v3.0"
    name = model_id.split("/")[-1]
    name = re.sub(r"^cohere-", "", name, flags=re.IGNORECASE)
    return name


def _use_jina_api(model_id: str) -> bool:
    """Return True if JINA_API_KEY is set and model_id is a Jina model."""
    return "jina" in model_id.lower() and bool(os.getenv("JINA_API_KEY"))


def _load_model(model_id: str, half: bool = False, device: Optional[str] = None):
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

    # Jina API path — no local model loaded at all.
    if _use_jina_api(model_id):
        api_key = os.getenv("JINA_API_KEY")
        print(f"Using Jina Embedding API for {model_id} (no local model loaded)")
        return {"provider": "jina", "api_key": api_key, "model_id": model_id}

    from sentence_transformers import SentenceTransformer

    model_kwargs: dict = {}
    if half:
        import torch
        model_kwargs["torch_dtype"] = torch.float16
    if _is_jina_v5_model(model_id):
        model_kwargs["default_task"] = "retrieval"

    kwargs: dict = {"trust_remote_code": True}
    if model_kwargs:
        kwargs["model_kwargs"] = model_kwargs
    if device is not None:
        kwargs["device"] = device
    return SentenceTransformer(model_id, **kwargs)


def _encode_batch(model, model_id: str, batch: List[str], *, kind: str) -> np.ndarray:
    if isinstance(model, dict) and model.get("provider") == "jina":
        import time as _time
        import requests as _requests
        task = "retrieval.query" if kind == "query" else "retrieval.passage"
        api_model = model.get("model_id", model_id).split("/")[-1]
        api_key = model["api_key"].strip()
        payload = {"model": api_model, "input": batch, "task": task, "truncate": True}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        wait = 60  # seconds to wait on first 429
        for attempt in range(6):
            resp = _requests.post(
                "https://api.jina.ai/v1/embeddings",
                headers=headers,
                json=payload,
                timeout=120,
            )
            if resp.status_code == 429:
                # Honour Retry-After if present, otherwise back off exponentially.
                retry_after = int(resp.headers.get("Retry-After", wait))
                print(f"\n[rate limit] waiting {retry_after}s before retry (attempt {attempt+1}/6)...")
                _time.sleep(retry_after)
                wait = min(wait * 2, 300)
                continue
            if not resp.ok:
                raise RuntimeError(
                    f"Jina API error {resp.status_code} for model '{api_model}'.\n"
                    f"Response: {resp.text}\n"
                    f"Check JINA_API_KEY and model name. Get a free key at https://jina.ai/embeddings/"
                )
            data = resp.json()
            embeddings = [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]
            return np.asarray(embeddings, dtype=np.float32)
        raise RuntimeError(f"Jina API rate limit not resolved after 6 retries. Try a smaller --batch-size.")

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

    # BGE family: query-side instruction prefix; no prefix for corpus documents
    if _is_bge_model(model_id):
        if kind == "query":
            instruction = "Represent this sentence for searching relevant passages: "
            texts = [instruction + t for t in batch]
        else:
            texts = batch
        return model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    # Nomic embed: task-prefix convention for retrieval
    if _is_nomic_model(model_id):
        if kind == "query":
            texts = [f"search_query: {t}" for t in batch]
        else:
            texts = [f"search_document: {t}" for t in batch]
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
    model,
    model_id: str,
    texts: List[str],
    batch_size: int,
    kind: str,
    *,
    out_path: Optional[Path] = None,
    mmap_write: bool = False,
) -> Optional[np.ndarray]:
    """
    Encode texts in BEIR row order. Preallocates one (N, D) buffer (or memmap) instead of
    accumulating batches and vstacking, to reduce peak RAM.
    """
    n = len(texts)
    if n == 0:
        empty = np.zeros((0, 0), dtype=np.float32)
        if mmap_write and out_path is not None:
            np.save(out_path, empty)
            return None
        return empty

    batch_starts = list(range(0, n, batch_size))
    first = texts[0 : batch_size]
    emb0 = _encode_batch(model, model_id, first, kind=kind)
    d = int(emb0.shape[1])
    n0 = int(emb0.shape[0])

    if mmap_write and out_path is not None:
        mm = open_memmap(
            str(out_path),
            mode="w+",
            dtype=np.float32,
            shape=(n, d),
        )
        mm[0:n0] = emb0
        del emb0
        for i in tqdm(
            batch_starts[1:],
            desc="Encoding",
            leave=False,
            total=max(0, len(batch_starts) - 1),
        ):
            batch = texts[i : i + batch_size]
            emb = _encode_batch(model, model_id, batch, kind=kind)
            end = i + int(emb.shape[0])
            mm[i:end] = emb
            del emb
        mm.flush()
        del mm
        return None

    out = np.empty((n, d), dtype=np.float32)
    out[0:n0] = emb0
    del emb0
    for i in tqdm(
        batch_starts[1:],
        desc="Encoding",
        leave=False,
        total=max(0, len(batch_starts) - 1),
    ):
        batch = texts[i : i + batch_size]
        emb = _encode_batch(model, model_id, batch, kind=kind)
        end = i + int(emb.shape[0])
        out[i:end] = emb
        del emb
    return out


def _iter_corpus_jsonl(jsonl_path: Path):
    """Yield (doc_id, text) pairs from a BEIR corpus.jsonl one line at a time."""
    import json
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            title = doc.get("title", "") or ""
            text = doc.get("text", "") or ""
            combined = (title + " " + text).strip() if title else text
            yield doc.get("_id", ""), combined


def _sample_corpus_ids(
    corpus_jsonl: Path,
    n_sample: int,
    relevant_ids: set,
    seed: int = 42,
) -> list:
    """Return an ordered list of doc IDs to encode (subsample of corpus).

    Always includes every doc ID that appears in qrels so that evaluation
    remains valid.  The remaining slots are filled with a random draw from
    the non-relevant documents.  The returned list preserves the original
    JSONL order for reproducibility.
    """
    import json, random as _random

    all_ids: list = []
    with open(corpus_jsonl, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            all_ids.append(json.loads(line).get("_id", ""))

    relevant_present = [i for i in all_ids if i in relevant_ids]
    non_relevant     = [i for i in all_ids if i not in relevant_ids]

    n_fill = max(0, n_sample - len(relevant_present))
    rng = _random.Random(seed)
    sampled_fill = rng.sample(non_relevant, min(n_fill, len(non_relevant)))

    selected = set(relevant_present) | set(sampled_fill)
    # Return in original JSONL order so the memmap rows are deterministic.
    return [i for i in all_ids if i in selected]


def _count_jsonl_lines(jsonl_path: Path) -> int:
    """Count non-empty lines in a JSONL file without loading it into memory."""
    n = 0
    with open(jsonl_path, "rb") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


def _encode_corpus_streaming(
    model,
    model_id: str,
    corpus_jsonl: Path,
    batch_size: int,
    out_path: Path,
    selected_ids: Optional[List[str]] = None,
) -> None:
    """Encode a BEIR corpus.jsonl without ever loading the full dict into RAM.

    Streams one line at a time from the JSONL file, encodes ``batch_size``
    texts at a time, and writes results to a memory-mapped .npy file.

    If ``selected_ids`` is provided, only those documents are encoded (in the
    order they appear in the JSONL file).  Pass the output of
    ``_sample_corpus_ids()`` here for corpus subsampling.

    Checkpoint/resume: after every batch a ``<out_path>.ckpt`` file is written
    with the number of rows committed to disk.  If the process crashes and is
    restarted, encoding resumes from that row — rows already written are not
    re-encoded.  The checkpoint file is deleted on successful completion.
    """
    import itertools

    if not corpus_jsonl.exists():
        raise FileNotFoundError(f"corpus.jsonl not found: {corpus_jsonl}")

    # Build a fast-lookup set and ordered list for the selected subset.
    if selected_ids is not None:
        selected_set = set(selected_ids)
        n = len(selected_ids)
    else:
        selected_set = None
        n = _count_jsonl_lines(corpus_jsonl)

    if n == 0:
        np.save(str(out_path), np.zeros((0, 0), dtype=np.float32))
        return

    ckpt_path = Path(str(out_path) + ".ckpt")

    def _filtered_texts():
        """Yield texts from the JSONL, optionally restricted to selected_set."""
        for doc_id, text in _iter_corpus_jsonl(corpus_jsonl):
            if selected_set is None or doc_id in selected_set:
                yield text

    # ------------------------------------------------------------------ resume
    start_pos = 0
    d: Optional[int] = None
    if ckpt_path.exists() and out_path.exists():
        try:
            start_pos = int(ckpt_path.read_text().strip())
            existing = open_memmap(str(out_path), mode="r")
            d = int(existing.shape[1])
            del existing
            if start_pos >= n:
                print(f"  checkpoint says all {n} rows done; skipping encode")
                ckpt_path.unlink(missing_ok=True)
                return
            print(f"  resuming corpus encode from row {start_pos}/{n}")
        except Exception as exc:
            print(f"  checkpoint unreadable ({exc}); restarting from scratch")
            start_pos = 0
            d = None

    # ----------------------------------------------------------- fresh start
    if start_pos == 0 or d is None:
        label = f"{n} documents" if selected_set is None else f"{n} sampled documents"
        print(f"  streaming {label} from {corpus_jsonl.name}")
        gen = _filtered_texts()
        probe_texts = [next(gen) for _ in range(min(batch_size, n))]
        probe_emb = _encode_batch(model, model_id, probe_texts, kind="passage")
        del probe_texts
        d = int(probe_emb.shape[1])
        n0 = int(probe_emb.shape[0])
        mm = open_memmap(str(out_path), mode="w+", dtype=np.float32, shape=(n, d))
        mm[0:n0] = probe_emb
        mm.flush()
        del probe_emb
        gc.collect()
        start_pos = n0
        ckpt_path.write_text(str(start_pos))
    else:
        # --------------------------------------------------------- resume path
        print(f"  streaming from {corpus_jsonl.name} (skip first {start_pos})")
        mm = open_memmap(str(out_path), mode="r+", dtype=np.float32, shape=(n, d))
        gen = itertools.islice(_filtered_texts(), start_pos, None)

    # --------------------------------------------------------- encode loop
    pos = start_pos
    batch: list = []
    pbar = tqdm(total=n - start_pos, desc="Encoding corpus (streaming)", leave=False)
    for text in gen:
        batch.append(text)
        if len(batch) == batch_size:
            emb = _encode_batch(model, model_id, batch, kind="passage")
            end = pos + len(emb)
            mm[pos:end] = emb
            mm.flush()
            pos = end
            ckpt_path.write_text(str(pos))   # persist checkpoint
            del emb, batch
            batch = []
            pbar.update(batch_size)
            _clear_device_cache()
    if batch:   # final partial batch
        emb = _encode_batch(model, model_id, batch, kind="passage")
        n_written = len(emb)
        mm[pos:pos + n_written] = emb
        mm.flush()
        pos += n_written
        ckpt_path.write_text(str(pos))
        del emb, batch
        pbar.update(n_written)
    pbar.close()

    mm.flush()
    del mm
    gc.collect()
    ckpt_path.unlink(missing_ok=True)   # clean up on success


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir) / _model_slug(args.model)
    out_root.mkdir(parents=True, exist_ok=True)

    model = _load_model(args.model, half=args.half, device=args.device)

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

        bs = int(args.batch_size)
        mmap_w = bool(args.mmap_write)

        if args.stream_corpus:
            # Stream corpus directly from corpus.jsonl — never load the full dict.
            from data.beir_dataset import beir_data_dir, load_queries_only
            corpus_jsonl = beir_data_dir(dataset) / "corpus.jsonl"
            # Trigger dataset download if needed.
            if not corpus_jsonl.exists():
                print(f"[{dataset}] downloading dataset...")
                load_beir_split(dataset, split=args.beir_split)
                gc.collect()
            # Load only queries + qrels — no corpus dict ever enters RAM.
            queries, qrels = load_queries_only(dataset, split=args.beir_split)
            query_texts = list(queries.values())
            if args.query_limit is not None:
                query_texts = query_texts[: int(args.query_limit)]
            del queries
            gc.collect()

            # --corpus-sample: subsample corpus, always keeping relevant docs.
            selected_ids: Optional[List[str]] = None
            if args.corpus_sample is not None:
                relevant_ids = {cid for rels in qrels.values() for cid in rels}
                selected_ids = _sample_corpus_ids(
                    corpus_jsonl, args.corpus_sample, relevant_ids
                )
                ids_path = out_root / f"{dataset}_corpus_ids.json"
                import json as _json
                ids_path.write_text(_json.dumps(selected_ids))
                print(
                    f"[{dataset}] corpus sample: {len(selected_ids)} docs "
                    f"({len(relevant_ids)} relevant + random fill); "
                    f"ids saved to {ids_path.name}"
                )
            del qrels
            gc.collect()

            n_corpus_label = len(selected_ids) if selected_ids else "all"
            print(f"[{dataset}] streaming corpus={n_corpus_label}, queries={len(query_texts)}")
            _encode_corpus_streaming(
                model, args.model, corpus_jsonl, bs, corpus_path,
                selected_ids=selected_ids,
            )
            gc.collect()
        else:
            corpus, queries, _ = load_beir_split(dataset, split=args.beir_split)
            query_texts = [q for q in queries.values()]
            if args.query_limit is not None:
                query_texts = query_texts[: int(args.query_limit)]
            del queries
            gc.collect()
            corpus_texts = [doc.get("text", "") for doc in corpus.values()]
            n_corpus = len(corpus_texts)
            del corpus
            gc.collect()
            print(f"[{dataset}] encoding corpus={n_corpus} queries={len(query_texts)}")
            corpus_emb = _encode_texts(
                model,
                args.model,
                corpus_texts,
                bs,
                "passage",
                out_path=corpus_path if mmap_w else None,
                mmap_write=mmap_w,
            )
            del corpus_texts
            gc.collect()
            if not mmap_w:
                np.save(corpus_path, corpus_emb)

        query_emb = _encode_texts(
            model,
            args.model,
            query_texts,
            bs,
            "query",
            out_path=queries_path if mmap_w else None,
            mmap_write=mmap_w,
        )
        del query_texts
        gc.collect()

        # query_emb is None when mmap_write=True (_encode_texts wrote directly to disk).
        if not mmap_w:
            np.save(queries_path, query_emb)
        del query_emb

        print(f"[{dataset}] saved {corpus_path} and {queries_path}")


if __name__ == "__main__":
    main()
