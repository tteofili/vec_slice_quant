"""Print numpy shapes for saved embedding files (handy cache / provenance check)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(
        description="Print .npy shapes under data/embeddings (or a custom root)."
    )
    p.add_argument(
        "--root",
        type=Path,
        default=Path("data/embeddings"),
        help="Directory containing per-model subfolders (default: data/embeddings).",
    )
    p.add_argument(
        "--model-slug",
        default=None,
        help="If set, only list files under this subdirectory (e.g. jinaai_jina-embeddings-v3).",
    )
    args = p.parse_args()
    root: Path = args.root
    if not root.is_dir():
        print(f"[error] not a directory: {root}")
        return
    subdirs = [root / args.model_slug] if args.model_slug else sorted(d for d in root.iterdir() if d.is_dir())
    for d in subdirs:
        if not d.is_dir():
            print(f"[skip] {d} (not a directory)")
            continue
        files = sorted(d.glob("*.npy"))
        if not files:
            print(f"{d.name}/ (no .npy)")
            continue
        print(f"{d.name}/")
        for f in files:
            a = np.load(f, mmap_mode="r")
            print(f"  {f.name}: shape={a.shape} dtype={a.dtype}")


if __name__ == "__main__":
    main()
