#!/usr/bin/env bash
# v4 suite: classes x datasets, resumable.  Each call stops after --time-budget seconds
# (exit 3); rerun the same line until it exits 0.   Usage: scripts/run_v4.sh <stage> [extra args]
set -u
cd "$(dirname "$0")/.."
OUT=results/v4; TK=$OUT/topk; B=${BUDGET:-150}
COMMON="--n-query ${NQ:-300} --resume --time-budget $B --topk-dir $TK"
# class members / datasets (see results/dataset_triage.json, results/v4/TRIAGE.md)
A_MODELS="e5";           B_MODELS="nomic jina";     C_MODELS="gte arctic"
DS_TEXT="fiqa scidocs arguana nfcorpus quora100k"   # e5, nomic, jina
DS_C="fiqa quora100k dbpedia100k"                   # gte, arctic (dbpedia100k: recall only)
stage=$1; shift
case $stage in
 ceil)   # slicing-only float32 ceilings, all methods x retentions
   python3 -m experiments.multi_quantizer_eval --fp32-only --models e5 nomic jina --datasets $DS_TEXT \
     --methods none prefix suffix random variance pca --retention 50 70 90 100 --quantizers OSQ $COMMON --out $OUT/ceil_text.json "$@" ;;
 ceilC)
   python3 -m experiments.multi_quantizer_eval --fp32-only --models gte arctic --datasets $DS_C \
     --methods none prefix suffix random variance pca --retention 50 70 90 100 --quantizers OSQ $COMMON --out $OUT/ceil_C.json "$@" ;;
 scalar) # matched-memory scalar families, random slicing
   python3 -m experiments.multi_quantizer_eval --models e5 nomic jina --datasets $DS_TEXT --matched-only \
     --methods none random --retention 50 100 --quantizers OSQ RotSQ RaBitQ SQ $COMMON --out $OUT/scalar_text.json "$@" ;;
 scalarC)
   python3 -m experiments.multi_quantizer_eval --models gte arctic --datasets $DS_C --matched-only \
     --methods none random --retention 50 100 --quantizers OSQ RotSQ RaBitQ SQ $COMMON --out $OUT/scalar_C.json "$@" ;;
 method) # slicing-method comparison for quantised search (matched cells at 50%)
   python3 -m experiments.multi_quantizer_eval --models e5 nomic jina --datasets fiqa scidocs arguana --matched-only \
     --methods none variance prefix --retention 50 100 --quantizers OSQ RotSQ RaBitQ SQ $COMMON --out $OUT/method_text.json "$@" ;;
 methodC)
   python3 -m experiments.multi_quantizer_eval --models gte arctic --datasets fiqa quora100k --matched-only \
     --methods none variance prefix --retention 50 100 --quantizers OSQ RotSQ RaBitQ SQ $COMMON --out $OUT/method_C.json "$@" ;;
 bge)
   python3 -m experiments.multi_quantizer_eval --models bge --datasets fiqa --matched-only \
     --methods none random variance prefix --retention 50 100 --quantizers OSQ RotSQ RaBitQ SQ $COMMON --out $OUT/bge.json "$@" ;;
 pca)    # learned projection (uncentred PCA, corpus-fitted) vs slicing at matched memory
   python3 -m experiments.multi_quantizer_eval --models e5 nomic jina --datasets fiqa scidocs arguana nfcorpus --matched-only \
     --methods none pca --retention 50 100 --quantizers OSQ RotSQ RaBitQ SQ $COMMON --out $OUT/pca_text.json "$@" ;;
 pcaC)
   python3 -m experiments.multi_quantizer_eval --models gte arctic bge --datasets fiqa quora100k --matched-only \
     --methods none pca --retention 50 100 --quantizers OSQ RotSQ RaBitQ SQ $COMMON --out $OUT/pca_C.json "$@" ;;
 lean)   # LeanVec matched cells (PQ-family quantizers are available in experiments/multi_quantizer_eval.py but were not run for v4)
   python3 -m experiments.multi_quantizer_eval --models e5 nomic jina --datasets fiqa scidocs arguana nfcorpus --matched-only \
     --methods none random --retention 50 100 --quantizers LeanVec $COMMON --out $OUT/lean_opq_text.json "$@" ;;
 interv) # isotropy interventions on E5/FiQA
   python3 -m experiments.multi_quantizer_eval --models e5-center e5-abtt10 e5-whiten --datasets fiqa --matched-only \
     --methods none random variance --retention 50 100 --quantizers OSQ RotSQ RaBitQ $COMMON --out $OUT/interv.json "$@" ;;
 *) echo "unknown stage"; exit 2;;
esac
