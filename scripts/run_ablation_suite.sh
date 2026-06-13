#!/usr/bin/env bash
# 论文 §4.4.5 消融 + 稳健性批量实验（在 cv_eval 主结果完成后运行）
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh 2>/dev/null || true
cd src

DS="${1:-../data/final/v4/dataset_v4_full.jsonl}"
OUT="${2:-../data/final/v4/ablation_results.jsonl}"
PY="${CLAIMARC_PYTHON:-python}"

run_one() {
  local tag="$1"; shift
  echo "[abl] $tag"
  "$PY" -m models.train --dataset "$DS" --tag "$tag" --seed 0 1 2 "$@" \
    --save_emb "../data/final/v4/emb_${tag}.pt" 2>&1 | tail -5
}

: > "$OUT"

# 消融 3: RACL
for tag extra in \
  "abl_no_cl" "--no_cl" \
  "abl_global_neg" "--global_neg" \
  "abl_no_fusion" "--no_fusion" \
  "abl_bert" "--backbone bert" \
  "abl_no_weight" "--no_weight"; do
  run_one "$tag" $extra || true
done

echo "[abl] suite done -> $OUT"
