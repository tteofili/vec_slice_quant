#!/usr/bin/env bash
# Full v4 pipeline: data prep -> all stages (looped until done) -> NDCG -> isotropy backfill -> report.
# Usage:  FVEC_DIR=/path/to/elasticsearch/qa/vector/.data  [BUDGET=3000] [NQ=300] scripts/run_v4_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
FVEC_DIR=${FVEC_DIR:?set FVEC_DIR to the ES qa/vector .data folder}
export BUDGET=${BUDGET:-3000}
OUT=results/v4; mkdir -p $OUT

echo "== 1. data prep (idempotent) =="
python3 -m data.make_subsample --src "$FVEC_DIR"
python3 -m data.make_subsample_noqrels --src "$FVEC_DIR" --name dbpedia-entity --out dbpedia100k \
  --model-dir gte-base:Alibaba-NLP_gte-base-en-v1.5 arctic:Snowflake_arctic-embed
python3 -m analysis.dataset_triage            # results/dataset_triage.json (resumable)

echo "== 2. experiment stages (each loops until exit 0; exit 3 = time budget, resume) =="
for stage in ceil ceilC scalar scalarC method methodC bge pca pcaC lean interv; do
  echo "-- stage $stage"
  while true; do
    set +e; scripts/run_v4.sh $stage; rc=$?; set -e
    [ $rc -eq 0 ] && break
    [ $rc -eq 3 ] && continue
    echo "stage $stage failed (rc=$rc)"; exit $rc
  done
done

echo "== 3. isotropy backfill (no-op for records that already have it) =="
python3 -m analysis.add_isotropy $OUT/{ceil_text,ceil_C,scalar_text,scalar_C,method_text,method_C,bge,interv,pca_text,pca_C,lean_opq_text}.json

echo "== 4. NDCG + report =="
for f in ceil_text ceil_C scalar_text scalar_C method_text method_C bge interv pca_text pca_C lean_opq_text; do
  python3 -m analysis.multi_quantizer_ndcg --in $OUT/$f.json --topk-dir $OUT/topk --out $OUT/${f}_ndcg.json
done
python3 -m analysis.v4_report
echo "Done -> $OUT/REPORT.md  $OUT/TRIAGE.md  results/dataset_triage.json"
