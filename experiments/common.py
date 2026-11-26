from __future__ import annotations

import argparse
import copy
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from data.beir_eval import beir_recall_if_aligned, resolve_qb_query
from index import brute_force_ground_truth, build_index, recall_at_k, result_record, search
from slicing import (
    SliceResult,
    apply_index_subset,
    attribution_slice,
    pca_slice,
    prefix_slice,
    random_slice,
    suffix_slice,
    variance_slice,
)


# Used only if BEIR size lookup fails (e.g. offline) during synthetic generation.
_DATASET_DEFAULTS_SYNTHETIC_FALLBACK = {
    "fiqa": {"corpus": 6000, "queries": 300},
    "trec-covid": {"corpus": 5000, "queries": 250},
    "quora": {"corpus": 8000, "queries": 400},
    "nfcorpus": {"corpus": 5000, "queries": 400},
    "arguana": {"corpus": 6000, "queries": 400},
    "scidocs": {"corpus": 10000, "queries": 400},
}

RETENTION_P_VALUES = [50, 60, 70, 80, 90, 95, 100]
QUANTIZATION_BITS = [1, 2, 4, 8]
TOP_KS = [10, 50, 100]

# Union of the slicing methods used by the legacy shared-evaluation grid.
SHARED_EVAL_METHODS: List[str] = [
    "none",
    "prefix",
    "suffix",
    "random",
    "variance",
    "pca",
    "attribution",
]
SHARED_EVAL_VERSION = 4
DEFAULT_SHARED_EVAL_PATH = "results/shared_eval_records.json"


def parse_row_sample_spec(
    raw: str | float | int | None,
    *,
    option_label: str = "sample",
) -> float | int | None:
    """
    Parse row subsample mode for embedding matrices.

    - 0 < x <= 1 (float): fraction of rows to keep.
    - integer > 1: absolute row count to keep.
    """
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(
            f"{option_label}: must be a float in (0,1] or an integer > 1"
        )

    if isinstance(raw, int):
        if raw > 1:
            return int(raw)
        raise ValueError(f"{option_label}: integer value must be > 1")

    if isinstance(raw, float):
        if 0.0 < raw <= 1.0:
            return float(raw)
        if raw > 1.0 and float(raw).is_integer():
            return int(raw)
        raise ValueError(
            f"{option_label}: float must be in (0,1] or an integer-valued number > 1"
        )

    text = str(raw).strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --{option_label} '{raw}': "
            "expected float in (0,1] or integer > 1"
        ) from exc
    if 0.0 < value <= 1.0:
        return float(value)
    if value > 1.0 and value.is_integer():
        return int(value)
    raise ValueError(
        f"Invalid --{option_label} '{raw}': "
        "expected float in (0,1] or integer > 1"
    )


def parse_query_sample_spec(raw: str | float | int | None) -> float | int | None:
    """Parse `--query-sample` (same semantics as `parse_row_sample_spec`)."""
    return parse_row_sample_spec(raw, option_label="query-sample")


def parse_index_sample_spec(raw: str | float | int | None) -> float | int | None:
    """Parse `--index-sample` (same semantics as `parse_row_sample_spec`)."""
    return parse_row_sample_spec(raw, option_label="index-sample")


def apply_row_sample(
    vectors: np.ndarray,
    sample: float | int | None,
    *,
    seed: int,
) -> np.ndarray:
    """Uniformly subsample embedding rows according to ``sample`` modes."""
    if sample is None:
        return vectors
    x = np.asarray(vectors, dtype=np.float32)
    n = int(x.shape[0])
    if n == 0:
        return x
    if isinstance(sample, float):
        target = int(np.ceil(float(sample) * n))
        target = max(1, target)
    else:
        target = int(sample)
    target = min(target, n)
    if target >= n:
        return x
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=target, replace=False))
    return x[idx]


def apply_query_sample(
    queries: np.ndarray,
    query_sample: float | int | None,
    *,
    seed: int,
) -> np.ndarray:
    """Subsampling for query embedding rows."""
    return apply_row_sample(queries, query_sample, seed=seed)


def apply_index_sample(
    corpus: np.ndarray,
    index_sample: float | int | None,
    *,
    seed: int,
) -> np.ndarray:
    """Subsampling for corpus embedding rows before indexing / ground truth."""
    return apply_row_sample(corpus, index_sample, seed=seed)


def _experiment_logging_enabled() -> bool:
    raw = os.getenv("VSQ_LOG_EXPERIMENTS", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _experiment_log_mode() -> str:
    mode = os.getenv("VSQ_LOG_MODE", "detailed").strip().lower()
    if mode in {"compact", "summary"}:
        return "compact"
    return "detailed"


def _should_emit_event(event: str) -> bool:
    if _experiment_log_mode() != "compact":
        return True
    compact_events = {
        "shared_eval_build_start",
        "dataset_embeddings_ready",
        "dataset_run_start",
        "slice_ready",
        "eval_multi_k_start",
        "run_eval_multi_k_summary",
        "eval_multi_k_done",
        "shared_eval_build_done",
        "shared_eval_cache_hit",
        "shared_eval_cache_miss",
        "shared_eval_saved",
    }
    return event in compact_events


def _log_event(event: str, **fields: Any) -> None:
    if not _experiment_logging_enabled():
        return
    if not _should_emit_event(event):
        return
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    details = " ".join(f"{k}={v}" for k, v in fields.items())
    if details:
        print(f"[vsq][{ts}] {event} {details}")
    else:
        print(f"[vsq][{ts}] {event}")


def _normalize_retention_pct(p: float | int) -> float:
    return float(p)


def eval_record_key(rec: Dict[str, Any]) -> Tuple:
    return (
        str(rec["dataset"]),
        int(rec["run"]),
        str(rec["slicing_method"]),
        _normalize_retention_pct(rec["retention_pct"]),
        int(rec["quantization_bits"]),
        int(rec["k"]),
        bool(rec.get("l2_norm", False)),
        str(rec.get("indexing_mode", "global")),
    )


def load_shared_eval_records_file(path: str | Path) -> List[Dict[str, Any]]:
    """Load a list of run_eval records from a JSON file (raw list or wrapped with records key)."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "records" in payload:
        return list(payload["records"])
    raise ValueError(f"Unrecognized shared eval format in {path}")


def load_shared_eval_artifact(path: str | Path) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        return None, payload
    if isinstance(payload, dict) and "records" in payload:
        meta = {k: v for k, v in payload.items() if k != "records"}
        return meta, list(payload["records"])
    raise ValueError(f"Unrecognized shared eval artifact in {path}")


def _config_signature(
    datasets: List[str],
    model: str,
    embed_dim: int | None,
    runs: int,
    seed: int,
    l2_norm: bool = True,
    hkmeans: bool = True,
    query_sample: float | int | None = None,
    index_sample: float | int | None = None,
) -> Dict[str, Any]:
    return {
        "version": SHARED_EVAL_VERSION,
        "datasets": sorted(datasets),
        "model": model,
        "embed_dim": embed_dim,
        "runs": runs,
        "seed": seed,
        "query_sample": query_sample,
        "index_sample": index_sample,
        "l2_norm": l2_norm,
        "indexing_mode": "hkmeans" if hkmeans else "global",
        "methods": list(SHARED_EVAL_METHODS),
        "p_values": list(RETENTION_P_VALUES),
        "quantization_bits": list(QUANTIZATION_BITS),
        "ks": list(TOP_KS),
        "quantization_policy": "hybrid_doc_le4_q4_else_sym",
        "metrics": ["recall_ann_fidelity", "recall_beir_qrels"],
    }


def _configs_match(
    a: Optional[Dict[str, Any]], b: Dict[str, Any], records_a: List[Dict[str, Any]] | None = None
) -> bool:
    if not a or "config" not in a:
        return False
    ca, cb = a["config"], b
    for k in (
        "version",
        "datasets",
        "model",
        "embed_dim",
        "runs",
        "seed",
        "l2_norm",
        "methods",
        "p_values",
        "quantization_bits",
        "ks",
        "quantization_policy",
        "metrics",
        "indexing_mode",
        "query_sample",
        "index_sample",
    ):
        if ca.get(k) != cb.get(k):
            return False
    if records_a is not None:
        methods = list(ca.get("methods", []))
        nd = len(ca.get("datasets", []))
        r = int(ca.get("runs", 0))
        ps = _expected_p_steps(methods)
        nqb = len(ca.get("quantization_bits", []))
        nk = len(ca.get("ks", []))
        n_expected = nd * r * ps * nqb * nk
        if n_expected and len(records_a) != n_expected:
            return False
    return True


def _expected_p_steps(methods: List[str]) -> int:
    return sum(1 if m == "none" else len(RETENTION_P_VALUES) for m in methods)


def save_shared_eval_artifact(
    config: Dict[str, Any],
    records: List[Dict[str, Any]],
    out_path: str | Path,
) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": SHARED_EVAL_VERSION,
        "config": config,
        "records": records,
    }
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def build_shared_eval_records_in_memory(
    datasets: List[str],
    model: str,
    embed_dim: int | None,
    runs: int,
    seed: int,
    gcp_bucket: str | None = None,
    gcp_prefix: str = "",
    l2_norm: bool = True,
    hkmeans: bool = True,
    hk_target_size: int = 384,
    hk_query_clusters: int = 16,
    query_sample: float | int | None = None,
    index_sample: float | int | None = None,
) -> List[Dict[str, Any]]:
    p_values = RETENTION_P_VALUES
    qbits = QUANTIZATION_BITS
    ks = TOP_KS
    methods = SHARED_EVAL_METHODS
    p_steps = sum(1 if m == "none" else len(p_values) for m in methods)
    total = len(datasets) * runs * p_steps * len(qbits) * len(ks)
    progress = progress_iter(total)
    records: List[Dict[str, Any]] = []
    _log_event(
        "shared_eval_build_start",
        datasets=len(datasets),
        runs=runs,
        methods=len(methods),
        qbits=qbits,
        ks=ks,
        l2_norm=l2_norm,
        hkmeans=hkmeans,
        total_rows=total,
    )

    for dataset in datasets:
        corpus, queries = load_or_generate_embeddings(
            dataset,
            seed=seed,
            model=model,
            embed_dim=embed_dim,
            gcp_bucket=gcp_bucket,
            gcp_prefix=gcp_prefix,
        )
        _log_event(
            "dataset_embeddings_ready",
            dataset=dataset,
            corpus_rows=corpus.shape[0],
            query_rows=queries.shape[0],
            dims=corpus.shape[1],
        )
        sampled_corpus = apply_index_sample(
            corpus,
            index_sample,
            seed=seed,
        )
        _log_event(
            "dataset_corpus_sampled",
            dataset=dataset,
            index_sample=index_sample,
            sampled_corpus_rows=sampled_corpus.shape[0],
        )
        sampled_queries = apply_query_sample(
            queries,
            query_sample,
            seed=seed,
        )
        _log_event(
            "dataset_queries_sampled",
            dataset=dataset,
            query_sample=query_sample,
            sampled_query_rows=sampled_queries.shape[0],
        )
        for run in range(runs):
            rseed = seed + run
            _log_event(
                "dataset_run_start",
                dataset=dataset,
                run=run,
                run_seed=rseed,
            )
            for method in methods:
                p_loop = [100] if method == "none" else p_values
                for p in p_loop:
                    corpus_slice, query_slice = get_slice(
                        method, sampled_corpus, sampled_queries, p=p, seed=rseed
                    )
                    _log_event(
                        "slice_ready",
                        dataset=dataset,
                        run=run,
                        method=method,
                        retention_pct=p,
                        corpus_slice_rows=corpus_slice.vectors.shape[0],
                        query_slice_rows=query_slice.vectors.shape[0],
                        retained_dims=corpus_slice.vectors.shape[1],
                    )
                    for qb in qbits:
                        _log_event(
                            "eval_multi_k_start",
                            dataset=dataset,
                            run=run,
                            method=method,
                            retention_pct=p,
                            qb=qb,
                            ks=ks,
                        )
                        rows = run_eval_multi_k(
                            dataset=dataset,
                            corpus=sampled_corpus,
                            corpus_slice=corpus_slice,
                            query_slice=query_slice,
                            retention_pct=p,
                            slicing_method=method,
                            qb=qb,
                            run=run,
                            ks=ks,
                            embedding_model=model,
                            l2_norm=l2_norm,
                            hkmeans=hkmeans,
                            hk_target_size=hk_target_size,
                            hk_query_clusters=hk_query_clusters,
                        )
                        recall_by_k = {int(r["k"]): float(r["recall"]) for r in rows}
                        qps_by_k = {int(r["k"]): float(r["qps"]) for r in rows}
                        _log_event(
                            "eval_multi_k_done",
                            dataset=dataset,
                            run=run,
                            method=method,
                            retention_pct=p,
                            qb=qb,
                            recalls=recall_by_k,
                            qps=qps_by_k,
                        )
                        records.extend(rows)
                        progress.update(len(rows))
    progress.close()
    _log_event("shared_eval_build_done", record_count=len(records))
    return records


def run_shared_eval_build(
    datasets: List[str],
    model: str,
    embed_dim: int | None,
    runs: int,
    seed: int,
    gcp_bucket: str | None = None,
    gcp_prefix: str = "",
    l2_norm: bool = True,
    out_path: str = DEFAULT_SHARED_EVAL_PATH,
    force_refresh: bool = False,
    hkmeans: bool = True,
    hk_target_size: int = 384,
    hk_query_clusters: int = 16,
    query_sample: float | int | None = None,
    index_sample: float | int | None = None,
) -> str:
    """Run the full union grid, optionally skipping if the on-disk config matches (unless force_refresh)."""
    cfg = _config_signature(
        datasets,
        model,
        embed_dim,
        runs,
        seed,
        l2_norm=l2_norm,
        hkmeans=hkmeans,
        query_sample=query_sample,
        index_sample=index_sample,
    )
    out = Path(out_path)
    _log_event(
        "shared_eval_resolve",
        out_path=str(out),
        force_refresh=force_refresh,
        model=model,
    )
    if out.exists() and not force_refresh:
        meta, recs = load_shared_eval_artifact(out)
        if meta is not None and _configs_match(meta, cfg, recs):
            _log_event(
                "shared_eval_cache_hit",
                out_path=str(out.resolve()),
                record_count=len(recs),
            )
            return str(out.resolve())
        _log_event("shared_eval_cache_miss", reason="config_mismatch_or_legacy_payload")

    records = build_shared_eval_records_in_memory(
        datasets=datasets,
        model=model,
        embed_dim=embed_dim,
        runs=runs,
        seed=seed,
        gcp_bucket=gcp_bucket,
        gcp_prefix=gcp_prefix,
        l2_norm=l2_norm,
        hkmeans=hkmeans,
        hk_target_size=hk_target_size,
        hk_query_clusters=hk_query_clusters,
        query_sample=query_sample,
        index_sample=index_sample,
    )
    cfg["record_count"] = len(records)
    save_shared_eval_artifact(cfg, records, out)
    _log_event(
        "shared_eval_saved",
        out_path=str(out.resolve()),
        record_count=len(records),
    )
    return str(out.resolve())


def order_records_for_phase(
    all_records: List[Dict[str, Any]],
    datasets: List[str],
    runs: int,
    methods: List[str],
    p_values: List[float] | None = None,
    qbits: List[int] | None = None,
    ks: List[int] | None = None,
    l2_norm: bool = True,
    indexing_mode: str = "hkmeans",
) -> List[Dict[str, Any]]:
    """Subselect and order records to match historical nested-loop order; raises if any combination is missing."""
    if p_values is None:
        p_values = RETENTION_P_VALUES
    if qbits is None:
        qbits = QUANTIZATION_BITS
    if ks is None:
        ks = TOP_KS
    by_key: Dict[Tuple, Dict[str, Any]] = {}
    for r in all_records:
        by_key[eval_record_key(r)] = r
    out: List[Dict[str, Any]] = []
    missing: List[Tuple] = []
    for dataset in datasets:
        for run in range(runs):
            for method in methods:
                p_loop = [100] if method == "none" else p_values
                for p in p_loop:
                    for qb in qbits:
                        for k in ks:
                            key = (
                                dataset,
                                run,
                                method,
                                _normalize_retention_pct(p),
                                int(qb),
                                int(k),
                                l2_norm,
                                indexing_mode,
                            )
                            if key not in by_key:
                                missing.append(key)
                            else:
                                out.append(copy.deepcopy(by_key[key]))
    if missing:
        sample = missing[:5]
        raise ValueError(
            f"Shared eval is missing {len(missing)} expected rows (showing up to 5): {sample}"
        )
    return out


def parse_args(default_out: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["fiqa", "trec-covid", "quora", "nfcorpus", "arguana", "scidocs"],
    )
    parser.add_argument(
        "--model",
        default="jinaai/jina-embeddings-v3",
        help="HF/SentenceTransformers model id for embeddings; controls cache subfolder + synthetic dim heuristics.",
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=None,
        help="Override embedding dimension for synthetic data when a model is not recognized.",
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out", default=default_out)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--query-sample",
        default=None,
        help=(
            "Query sampling control: float in (0,1] keeps that fraction of queries; "
            "integer > 1 keeps exactly that many queries."
        ),
    )
    parser.add_argument(
        "--index-sample",
        default=None,
        help=(
            "Corpus (index) sampling control: float in (0,1] keeps that fraction of corpus rows; "
            "integer > 1 keeps exactly that many corpus rows."
        ),
    )
    parser.add_argument(
        "--gcp-bucket",
        default=None,
        help="Optional GCS bucket (name or gs://bucket) to fetch missing <dataset>_corpus.npy and <dataset>_queries.npy before synthetic fallback.",
    )
    parser.add_argument(
        "--gcp-prefix",
        default="",
        help="Optional object prefix inside --gcp-bucket (e.g. embeddings). Model slug is appended automatically.",
    )
    parser.add_argument(
        "--shared-eval-in",
        default=None,
        help="Path to precomputed shared eval JSON (list or {config, records}); filters to this phase without re-running run_eval.",
    )
    parser.add_argument(
        "--l2-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "L2-normalize vectors for OSQ, brute-force ground truth, and search "
            "(default: on; use --no-l2-norm to disable)."
        ),
    )
    parser.add_argument(
        "--hkmeans",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use hierarchical k-means + residual OSQ for the index (default: on; "
            "--no-hkmeans uses legacy single-centroid OSQ)."
        ),
    )
    args = parser.parse_args()
    args.query_sample = parse_query_sample_spec(args.query_sample)
    args.index_sample = parse_index_sample_spec(args.index_sample)
    args.out = resolve_model_output_path(args.out, args.model, default_out=default_out)
    return args


def _model_slug(model: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip())
    s = s.replace("/", "__")
    return s or "model"


def _with_model_slug_in_filename(path: str, model: str) -> str:
    p = Path(path)
    slug = _model_slug(model)
    if f"_{slug}" in p.stem:
        return str(p)
    return str(p.with_name(f"{p.stem}_{slug}{p.suffix}"))


def resolve_model_output_path(
    out_path: str,
    model: str,
    default_out: str | None = None,
) -> str:
    """
    Resolve output path with model-awareness.

    - If path contains `{model}`, replace it with a sanitized model slug.
    - If path equals the default output path, append `_<model-slug>` to filename.
    - Otherwise keep explicit user paths unchanged.
    """
    if "{model}" in out_path:
        return out_path.replace("{model}", _model_slug(model))
    if default_out is not None and out_path == default_out:
        return _with_model_slug_in_filename(out_path, model)
    return out_path


def _infer_synthetic_dim(model: str) -> int | None:
    m = model.lower()
    if ("jina" in m and "v3" in m) or ("cohere" in m):
        return 1024
    if "e5-small" in m:
        return 384
    if "e5-base" in m:
        return 768
    if "e5-large" in m:
        return 1024
    if "gte-base" in m or "nomic" in m:
        return 768
    return None


def _resolve_embed_dim(model: str, override: int | None) -> int:
    if override is not None:
        return int(override)
    inferred = _infer_synthetic_dim(model)
    if inferred is not None:
        return inferred
    raise ValueError(
        f"Unknown model '{model}' for synthetic dim inference. "
        f"Pass --embed-dim explicitly, or add a rule in experiments/common._infer_synthetic_dim()."
    )


def _embed_dir(model: str) -> Path:
    return Path("data/embeddings") / _model_slug(model)


def _dataset_paths(dataset: str, model: str) -> Tuple[Path, Path]:
    base = _embed_dir(model)
    return base / f"{dataset}_corpus.npy", base / f"{dataset}_queries.npy"


def _normalize_bucket_name(bucket: str) -> str:
    b = bucket.strip()
    if b.startswith("gs://"):
        b = b[len("gs://") :]
    return b.strip("/")


def _normalize_gcp_prefix(prefix: str) -> str:
    p = prefix.strip()
    return p.strip("/")


def _gcs_object_path(dataset: str, model: str, kind: str, gcp_prefix: str = "") -> str:
    slug = _model_slug(model)
    base_parts = [_normalize_gcp_prefix(gcp_prefix), slug]
    base = "/".join([part for part in base_parts if part])
    if base:
        return f"{base}/{dataset}_{kind}.npy"
    return f"{dataset}_{kind}.npy"


def _gcs_join(*parts: str) -> str:
    return "/".join([str(p).strip("/") for p in parts if str(p).strip("/")])


def _download_blob_https(
    bucket: str,
    object_path: str,
    dst_path: Path,
    *,
    strict: bool = True,
) -> bool:
    url = f"https://storage.googleapis.com/{bucket}/{object_path}"
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url) as src:
            dst_path.write_bytes(src.read())
        return True
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 404):
            return False
        if not strict:
            return False
        raise RuntimeError(f"GCS download failed for {url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        if not strict:
            return False
        raise RuntimeError(f"GCS download failed for {url}: {exc.reason}") from exc


def _download_blob_google_client(
    bucket: str,
    object_path: str,
    dst_path: Path,
    *,
    strict: bool = True,
) -> bool:
    try:
        from google.cloud import storage  # type: ignore
    except Exception:
        return _download_blob_https(bucket, object_path, dst_path, strict=strict)

    try:
        client = storage.Client()
        blob = client.bucket(bucket).blob(object_path)
        if not blob.exists(client=client):
            return False
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(dst_path))
        return True
    except Exception:
        if not strict:
            return False
        raise


def _fetch_embeddings_from_gcp(
    dataset: str,
    model: str,
    corpus_path: Path,
    queries_path: Path,
    gcp_bucket: str,
    gcp_prefix: str = "",
) -> bool:
    bucket = _normalize_bucket_name(gcp_bucket)
    if not bucket:
        return False
    corpus_obj = _gcs_object_path(dataset, model, "corpus", gcp_prefix=gcp_prefix)
    queries_obj = _gcs_object_path(dataset, model, "queries", gcp_prefix=gcp_prefix)
    got_corpus = _download_blob_google_client(bucket, corpus_obj, corpus_path, strict=False)
    got_queries = _download_blob_google_client(bucket, queries_obj, queries_path, strict=False)
    return got_corpus and got_queries


def _knn_dataset_aliases(dataset: str) -> List[str]:
    aliases = [dataset, dataset.replace("_", "-")]
    if dataset == "trec-covid":
        aliases.append("trec-covid-v2")
    out: List[str] = []
    for a in aliases:
        if a and a not in out:
            out.append(a)
    return out


def _knn_model_aliases(model: str) -> List[str]:
    m = model.lower()
    aliases: List[str] = [
        model,
        model.replace("/", "-"),
        _model_slug(model),
        model.split("/")[-1],
    ]
    if "e5-small" in m:
        aliases.extend(["E5-small", "e5-small"])
    if "e5-base" in m:
        aliases.extend(["E5-base", "e5-base"])
    if "e5-large" in m:
        aliases.extend(["E5-large", "e5-large"])
    if "gte-base" in m:
        aliases.extend(["gte-base", "GTE-base"])
    if "jina" in m and "v3" in m:
        aliases.extend(["jinav3", "jina-v3"])
    if "jina" in m and "v3" in m and "2" in m:
        aliases.extend(["jinav3-2", "jina-v3-2"])
    out: List[str] = []
    for a in aliases:
        if a and a not in out:
            out.append(a)
    return out


def _fvec_read(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    dim = int(raw[0])
    if dim <= 0:
        raise ValueError(f"Invalid fvec dimension in {path}: {dim}")
    row_size = dim + 1
    if raw.size % row_size != 0:
        raise ValueError(
            f"Malformed fvec file {path}: int32 count={raw.size} is not divisible by row size {row_size}"
        )
    rows = raw.reshape(-1, row_size)
    if not np.all(rows[:, 0] == dim):
        raise ValueError(f"Malformed fvec file {path}: inconsistent per-row dimensions")
    return rows[:, 1:].view(np.float32)


def _fvec_shape(path: Path) -> Tuple[int, int]:
    nbytes = path.stat().st_size
    if nbytes == 0:
        return 0, 0
    with path.open("rb") as f:
        dim_raw = f.read(4)
    if len(dim_raw) != 4:
        raise ValueError(f"Malformed fvec file {path}: missing 4-byte dimension header")
    dim = int(np.frombuffer(dim_raw, dtype=np.int32)[0])
    if dim <= 0:
        raise ValueError(f"Invalid fvec dimension in {path}: {dim}")
    row_bytes = (dim + 1) * 4
    if nbytes % row_bytes != 0:
        raise ValueError(
            f"Malformed fvec file {path}: size {nbytes} bytes not divisible by row width {row_bytes}"
        )
    return int(nbytes // row_bytes), dim


def _materialize_corpus_fvec_shards(shards: List[Path], out_path: Path) -> None:
    if not shards:
        raise ValueError("No corpus fvec shards were provided")
    shard_shapes = [_fvec_shape(p) for p in shards]
    dims = {d for _, d in shard_shapes}
    if len(dims) != 1:
        raise ValueError(f"Corpus shard dimensions do not match: {sorted(dims)}")
    dim = dims.pop()
    total_rows = int(sum(n for n, _ in shard_shapes))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(
        out_path,
        mode="w+",
        dtype=np.float32,
        shape=(total_rows, dim),
    )
    cursor = 0
    for shard in shards:
        arr = _fvec_read(shard)
        n = arr.shape[0]
        mm[cursor : cursor + n, :] = arr
        cursor += n
    del mm


def _try_download_knn_layout_fvec(
    dataset: str,
    model: str,
    corpus_path: Path,
    queries_path: Path,
    gcp_bucket: str,
    gcp_prefix: str = "",
    max_shards: int = 4096,
) -> bool:
    bucket = _normalize_bucket_name(gcp_bucket)
    if not bucket:
        return False
    roots: List[str] = []
    if gcp_prefix.strip():
        roots.append(_normalize_gcp_prefix(gcp_prefix))
    roots.append("")
    ds_aliases = _knn_dataset_aliases(dataset)
    model_aliases = _knn_model_aliases(model)

    with tempfile.TemporaryDirectory(prefix="gcs_fvec_") as tmpdir:
        tmp = Path(tmpdir)
        for root in roots:
            for ds_alias in ds_aliases:
                for model_alias in model_aliases:
                    folder = _gcs_join(root, f"{ds_alias}-{model_alias}")
                    base = f"{ds_alias}-{model_alias}"
                    q_obj = _gcs_join(folder, f"queries-{base}-0.fvec")
                    q_local = tmp / f"queries-{base}-0.fvec"
                    if not _download_blob_google_client(bucket, q_obj, q_local, strict=False):
                        continue

                    shard_paths: List[Path] = []
                    for shard_idx in range(max_shards):
                        c_obj = _gcs_join(folder, f"corpus-{base}-{shard_idx}.fvec")
                        c_local = tmp / f"corpus-{base}-{shard_idx}.fvec"
                        got = _download_blob_google_client(bucket, c_obj, c_local, strict=False)
                        if not got:
                            if shard_idx == 0:
                                shard_paths = []
                            break
                        shard_paths.append(c_local)
                    if not shard_paths:
                        continue

                    queries = _fvec_read(q_local).astype(np.float32, copy=False)
                    _, corpus_dim = _fvec_shape(shard_paths[0])
                    if queries.ndim == 2 and queries.shape[1] != corpus_dim:
                        raise ValueError(
                            f"Query/corpus dimension mismatch for {dataset}/{model}: "
                            f"queries={queries.shape[1]} vs corpus={corpus_dim}"
                        )
                    _materialize_corpus_fvec_shards(shard_paths, corpus_path)
                    queries_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(queries_path, queries)
                    return True
    return False


def _synthetic_corpus_query_counts(
    dataset: str, beir_split: str = "test"
) -> Tuple[int, int]:
    try:
        from data.beir_dataset import beir_corpus_query_counts

        return beir_corpus_query_counts(dataset, split=beir_split)
    except Exception:
        if dataset not in _DATASET_DEFAULTS_SYNTHETIC_FALLBACK:
            raise ValueError(f"Unknown dataset '{dataset}' for synthetic generation") from None
        fb = _DATASET_DEFAULTS_SYNTHETIC_FALLBACK[dataset]
        return int(fb["corpus"]), int(fb["queries"])


# Cap synthetic RNG allocation: full BEIR test (e.g. quora) is huge; use real .npy for that.
_MAX_SYNTHETIC_NBYTES = 512 * 1024**2


def _synthetic_embeddings(dataset: str, seed: int, embed_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    n_corpus, n_queries = _synthetic_corpus_query_counts(dataset)
    est = (n_corpus + n_queries) * int(embed_dim) * np.dtype(np.float32).itemsize
    if est > _MAX_SYNTHETIC_NBYTES:
        if dataset not in _DATASET_DEFAULTS_SYNTHETIC_FALLBACK:
            raise MemoryError(
                f"Synthetic data for {dataset!r} would use ~{est / 1e9:.1f} GiB; "
                "add precomputed embeddings or reduce embed_dim."
            )
        fb = _DATASET_DEFAULTS_SYNTHETIC_FALLBACK[dataset]
        warnings.warn(
            f"Synthetic data for {dataset!r} would need ~{est / 1e9:.1f} bytes at "
            f"BEIR test size ({n_corpus} corpus, {n_queries} queries) × {embed_dim} dim; "
            f"using compact fallback {fb['corpus']}/{fb['queries']}. "
            "Run `python -m data.prepare_embeddings` to materialize the full collection.",
            UserWarning,
            stacklevel=2,
        )
        n_corpus, n_queries = int(fb["corpus"]), int(fb["queries"])
    rng = np.random.default_rng(seed)
    corpus = rng.normal(size=(n_corpus, embed_dim)).astype(np.float32)
    queries = rng.normal(size=(n_queries, embed_dim)).astype(np.float32)
    return corpus, queries


def load_or_generate_embeddings(
    dataset: str,
    seed: int,
    model: str,
    embed_dim: int | None = None,
    gcp_bucket: str | None = None,
    gcp_prefix: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    corpus_path, queries_path = _dataset_paths(dataset, model)
    if corpus_path.exists() and queries_path.exists():
        return np.load(corpus_path), np.load(queries_path)
    if gcp_bucket:
        fetched_npy = _fetch_embeddings_from_gcp(
            dataset=dataset,
            model=model,
            corpus_path=corpus_path,
            queries_path=queries_path,
            gcp_bucket=gcp_bucket,
            gcp_prefix=gcp_prefix,
        )
        if fetched_npy and corpus_path.exists() and queries_path.exists():
            return np.load(corpus_path), np.load(queries_path)
        fetched_fvec = _try_download_knn_layout_fvec(
            dataset=dataset,
            model=model,
            corpus_path=corpus_path,
            queries_path=queries_path,
            gcp_bucket=gcp_bucket,
            gcp_prefix=gcp_prefix,
        )
        if fetched_fvec and corpus_path.exists() and queries_path.exists():
            return np.load(corpus_path), np.load(queries_path)
    # Synthetic Gaussian noise is NOT an embedding model.  It used to be generated
    # silently *and written into data/embeddings/<model>/*, which is how Gaussian
    # noise ended up posing as "GTE" in earlier results.  Opt in explicitly (smoke
    # tests only); synthetic data is never cached under the real embedding path.
    if os.environ.get("VSQ_ALLOW_SYNTHETIC") != "1":
        raise FileNotFoundError(
            f"No embeddings for dataset={dataset!r}, model={model!r} at {corpus_path} / "
            f"{queries_path}.  Provide real embeddings (python -m data.prepare_embeddings, "
            "python -m data.import_fvec, or --gcp-bucket), or set VSQ_ALLOW_SYNTHETIC=1 "
            "to use Gaussian noise for smoke tests."
        )
    warnings.warn(f"Using SYNTHETIC Gaussian embeddings for {dataset}/{model} "
                  "(VSQ_ALLOW_SYNTHETIC=1); results are not about any real model.",
                  UserWarning, stacklevel=2)
    return _synthetic_embeddings(dataset, seed=seed, embed_dim=_resolve_embed_dim(model, embed_dim))


def run_eval(
    dataset: str,
    corpus: np.ndarray,
    corpus_slice: SliceResult,
    query_slice: SliceResult,
    retention_pct: float,
    slicing_method: str,
    qb: int,
    run: int,
    k: int,
    embedding_model: str | None = None,
    l2_norm: bool = True,
    *,
    hkmeans: bool = True,
    hk_target_size: int = 384,
    hk_query_clusters: int = 16,
) -> Dict[str, float | int | str | bool]:
    return run_eval_multi_k(
        dataset=dataset,
        corpus=corpus,
        corpus_slice=corpus_slice,
        query_slice=query_slice,
        retention_pct=retention_pct,
        slicing_method=slicing_method,
        qb=qb,
        run=run,
        ks=[k],
        embedding_model=embedding_model,
        l2_norm=l2_norm,
        hkmeans=hkmeans,
        hk_target_size=hk_target_size,
        hk_query_clusters=hk_query_clusters,
    )[0]


def _timed_search_qps(
    query_vectors: np.ndarray,
    index: Any,
    k: int,
    qb_query: int = 4,
    warmup: int = 10,
    l2_norm: bool = True,
) -> Tuple[np.ndarray, float, float]:
    q = np.asarray(query_vectors, dtype=np.float32)
    if warmup > 0 and len(q) > 0:
        w = min(warmup, len(q))
        _ = search(q[:w], index=index, k=k, qb_query=qb_query, l2_norm=l2_norm)
    start = time.perf_counter()
    result = search(q, index=index, k=k, qb_query=qb_query, l2_norm=l2_norm)
    elapsed = time.perf_counter() - start
    qps = float(len(q) / max(elapsed, 1e-9))
    return result, qps, elapsed


def _maybe_log_stage_timings(
    dataset: str,
    slicing_method: str,
    retention_pct: float,
    qb: int,
    run: int,
    k: int,
    timings: Dict[str, float],
) -> None:
    enabled = os.getenv("VSQ_STAGE_TIMINGS", "").strip().lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return
    parts = [
        f"{name}={value:.4f}s"
        for name, value in timings.items()
        if name.endswith("_s")
    ]
    joined = " ".join(parts)
    print(
        f"[timing] dataset={dataset} run={run} method={slicing_method} p={retention_pct} qb={qb} k={k} {joined}"
    )


def run_eval_multi_k(
    dataset: str,
    corpus: np.ndarray,
    corpus_slice: SliceResult,
    query_slice: SliceResult,
    retention_pct: float,
    slicing_method: str,
    qb: int,
    run: int,
    ks: List[int],
    embedding_model: str | None = None,
    l2_norm: bool = True,
    *,
    hkmeans: bool = True,
    hk_target_size: int = 384,
    hk_query_clusters: int = 16,
) -> List[Dict[str, float | int | str | bool]]:
    if not ks:
        return []
    ordered_ks = [int(k) for k in ks]
    k_max = max(ordered_ks)
    qb_query, q_mode = resolve_qb_query(int(qb))
    _log_event(
        "run_eval_multi_k_start",
        dataset=dataset,
        run=run,
        method=slicing_method,
        retention_pct=retention_pct,
        qb=qb,
        qb_query=qb_query,
        quantization_mode=q_mode,
        indexing_mode=("hkmeans" if hkmeans else "global"),
        ks=ordered_ks,
        corpus_rows=corpus_slice.vectors.shape[0],
        query_rows=query_slice.vectors.shape[0],
        dims=corpus_slice.vectors.shape[1],
        l2_norm=l2_norm,
    )

    gt_start = time.perf_counter()
    gt_max = brute_force_ground_truth(
        corpus_slice.vectors, query_slice.vectors, k=k_max, l2_norm=l2_norm
    )
    gt_elapsed = time.perf_counter() - gt_start
    _log_event(
        "ground_truth_ready",
        dataset=dataset,
        run=run,
        method=slicing_method,
        retention_pct=retention_pct,
        qb=qb,
        k_max=k_max,
        elapsed_s=f"{gt_elapsed:.4f}",
    )

    index_start = time.perf_counter()
    index = build_index(
        corpus_slice.vectors,
        qb=qb,
        l2_norm=l2_norm,
        hkmeans=hkmeans,
        hk_target_size=hk_target_size,
        hk_query_clusters=hk_query_clusters,
    )
    index_elapsed = time.perf_counter() - index_start
    _log_event(
        "index_ready",
        dataset=dataset,
        run=run,
        method=slicing_method,
        retention_pct=retention_pct,
        qb=qb,
        elapsed_s=f"{index_elapsed:.4f}",
    )

    rows: List[Dict[str, float | int | str | bool]] = []
    search_elapsed_by_k: Dict[int, float] = {}
    recall_by_k: Dict[int, float] = {}
    qps_by_k: Dict[int, float] = {}
    for k in ordered_ks:
        search_result, qps, search_elapsed = _timed_search_qps(
            query_slice.vectors,
            index=index,
            k=k,
            qb_query=qb_query,
            l2_norm=l2_norm,
        )
        recall_start = time.perf_counter()
        rec = recall_at_k(search_result, gt_max, k=k)
        recall_elapsed = time.perf_counter() - recall_start
        beir_rec = beir_recall_if_aligned(
            dataset,
            search_result,
            corpus_row_count=int(corpus_slice.vectors.shape[0]),
            query_row_count=int(query_slice.vectors.shape[0]),
            k=int(k),
        )
        row = result_record(
            dataset=dataset,
            slicing_method=slicing_method,
            retention_pct=retention_pct,
            quantization_bits=qb,
            k=k,
            run=run,
            recall=rec,
            qps=qps,
            dims=corpus.shape[1],
            l2_norm=l2_norm,
            recall_ann_fidelity=float(rec),
            recall_beir_qrels=beir_rec,
            qb_doc=int(qb),
            qb_query=qb_query,
            quantization_mode=q_mode,
            indexing_mode=("hkmeans" if hkmeans else "global"),
        )
        if embedding_model is not None:
            row["embedding_model"] = embedding_model
        rows.append(row)
        search_elapsed_by_k[int(k)] = float(search_elapsed)
        recall_by_k[int(k)] = float(rec)
        qps_by_k[int(k)] = float(qps)
        _log_event(
            "run_eval_k_done",
            dataset=dataset,
            run=run,
            method=slicing_method,
            retention_pct=retention_pct,
            qb=qb,
            k=k,
            recall=f"{rec:.6f}",
            qps=f"{qps:.2f}",
            search_s=f"{search_elapsed:.4f}",
            recall_s=f"{recall_elapsed:.4f}",
        )
        _maybe_log_stage_timings(
            dataset=dataset,
            slicing_method=slicing_method,
            retention_pct=retention_pct,
            qb=qb,
            run=run,
            k=k,
            timings={
                "ground_truth_s": gt_elapsed,
                "build_index_s": index_elapsed,
                "search_s": search_elapsed,
                "recall_s": recall_elapsed,
            },
        )
    _log_event(
        "run_eval_multi_k_summary",
        dataset=dataset,
        run=run,
        method=slicing_method,
        retention_pct=retention_pct,
        qb=qb,
        gt_s=f"{gt_elapsed:.4f}",
        index_s=f"{index_elapsed:.4f}",
        search_s_by_k={k: f"{v:.4f}" for k, v in search_elapsed_by_k.items()},
        recall_by_k={k: f"{v:.6f}" for k, v in recall_by_k.items()},
        qps_by_k={k: f"{v:.2f}" for k, v in qps_by_k.items()},
    )
    _log_event(
        "run_eval_multi_k_done",
        dataset=dataset,
        run=run,
        method=slicing_method,
        retention_pct=retention_pct,
        qb=qb,
        rows=len(rows),
    )
    return rows


def make_proxy_pairs(x: np.ndarray, seed: int, pair_count: int = 1000):
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    pairs = []
    for _ in range(pair_count):
        i, j = rng.integers(0, n, size=2)
        label = float(np.dot(x[i], x[j]) > 0)
        pairs.append((int(i), int(j), label))
    return pairs


def get_slice(method: str, corpus: np.ndarray, queries: np.ndarray, p: float, seed: int):
    if method == "none":
        idx = np.arange(corpus.shape[1], dtype=np.int32)
        return SliceResult(corpus, idx), SliceResult(queries, idx)
    if method == "prefix":
        c = prefix_slice(corpus, p=p)
        q = SliceResult(apply_index_subset(queries, c.indices), c.indices)
        return c, q
    if method == "suffix":
        c = suffix_slice(corpus, p=p)
        q = SliceResult(apply_index_subset(queries, c.indices), c.indices)
        return c, q
    if method == "random":
        c = random_slice(corpus, p=p, seed=seed)
        q = SliceResult(apply_index_subset(queries, c.indices), c.indices)
        return c, q
    if method == "variance":
        c = variance_slice(corpus, p=p)
        q = SliceResult(apply_index_subset(queries, c.indices), c.indices)
        return c, q
    if method == "pca":
        return pca_slice(corpus, queries, p=p, random_state=seed)
    if method == "attribution":
        pairs = make_proxy_pairs(corpus, seed=seed)
        c = attribution_slice(corpus, pairs=pairs, p=p)
        q = SliceResult(apply_index_subset(queries, c.indices), c.indices)
        return c, q
    raise ValueError(f"Unknown method: {method}")


def save_json(records: List[Dict[str, float | int | str]], out_path: str) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


def progress_iter(total_items: int):
    return tqdm(total=total_items, desc="Experiment runs")
