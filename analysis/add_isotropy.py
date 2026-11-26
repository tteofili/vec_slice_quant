"""
analysis/add_isotropy.py
Backfill isotropy statistics (iso_full_*, iso_slice_*) into existing result files that were
produced before the evaluator recorded them.  One computation per (model, dataset, method,
retention) cell; the slicing is the same as in the evaluator (seed from record settings is
always 13 in v4).   python -m analysis.add_isotropy results/v4/scalar_text.json ...
"""
import json, sys
from pathlib import Path
import numpy as np
from experiments.common import load_or_generate_embeddings
from experiments.multi_quantizer_eval import MODEL_FULL_NAME, _apply_slice, _normalise, isotropy_stats

cache = {}
for f in sys.argv[1:]:
    recs = json.loads(Path(f).read_text()); todo = 0
    for r in recs:
        if "iso_full_eff_rank" in r:
            continue
        mk, ds = r["model_key"], r["dataset"]
        if (mk, ds) not in cache:
            cache.clear()
            C, Q = load_or_generate_embeddings(ds, 13, MODEL_FULL_NAME[mk])
            C = C.astype(np.float32)
            cache[(mk, ds)] = (C, Q[:r["n_query"]].astype(np.float32), {})
        C, Q, sl = cache[(mk, ds)]
        key = (r["slicing_method"], r["retention_pct"])
        if key not in sl:
            if "full" not in sl:
                sl["full"] = isotropy_stats(_normalise(C), "iso_full")
            c, _ = _apply_slice(C, Q, key[0], key[1], seed=13)
            sl[key] = {**sl["full"], **isotropy_stats(_normalise(c), "iso_slice")}
        r.update(sl[key]); todo += 1
    Path(f).write_text(json.dumps(recs, indent=1)); print(f, "updated", todo, flush=True)
