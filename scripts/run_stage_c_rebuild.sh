#!/usr/bin/env bash
# Stage C 全量重建（服务器执行）
# 用法：bash scripts/run_stage_c_rebuild.sh [c2|c5|all]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source env.sh

STAGE="${1:-all}"
PY="${CLAIMARC_EMBED_PYTHON:-/root/miniconda3/envs/myconda/bin/python}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export CLAIMARC_OCR_ALL=1
export CLAIMARC_C3_PER_IMAGE=1
export CLAIMARC_C4_ALL=1
export CLAIMARC_C2_LLM_ALL=1

run_c2() {
  echo "=== C2 params (LLM force rebuild) ==="
  cd src
  "$PY" -m stage_c.c2_params --force
}

run_c5() {
  echo "=== C5 fact records + rescue ==="
  cd src
  "$PY" -m stage_c.c5_fact_records
}

run_join() {
  echo "=== C5 + labels + join + v4 ==="
  cd src
  "$PY" -m stage_c.c5_fact_records
  "$PY" -m labels.build_labels
  "$PY" -m final.join_split
  "$PY" -m final.build_claim_subset
  "$PY" -m final.build_v4_full
  "$PY" -m final.diagnose_evidence_gaps
}

case "$STAGE" in
  c2) run_c2 ;;
  c5) run_c5 ;;
  join) run_join ;;
  all) run_c2; run_c5; run_join ;;
  *) echo "usage: $0 [c2|c5|join|all]"; exit 1 ;;
esac
echo "[stage_c_rebuild] $STAGE done"
