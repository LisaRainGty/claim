#!/bin/bash
# §4.4.1 RQ1: grouped 5-fold CV on dataset_v4_full.jsonl
set -euo pipefail
ROOT="/root/claimarc"
TMPDIR="$ROOT/data/final/v4/cv_tmp_2227"
LOG="$ROOT/data/final/v4/cv_v4_2227.log"
OUT="$ROOT/data/final/v4/cv_v4_2227.json"
PY="/root/miniconda3/envs/myconda/bin/python"

cd "$ROOT"
source env.sh

# 仅杀 duplicate cv_eval（精确匹配 python 进程，避免 pkill -f models.cv_eval 误伤 ssh）
_cv_pids() { pgrep -f '/root/miniconda3/envs/myconda/bin/python -u -m models.cv_eval' 2>/dev/null || true; }
n=$(_cv_pids | wc -l)
if [ "$n" -gt 1 ]; then
  echo "killing duplicate cv_eval ($n processes)"
  _cv_pids | tail -n +2 | xargs -r kill
fi
if _cv_pids | grep -q .; then
  if pgrep -f 'cv_v4_2227.json' >/dev/null; then
    echo "cv_v4_2227 already running"
    exit 0
  fi
fi

mkdir -p "$TMPDIR"
# 清除 stale fold-0 基线（test=675 旧划分）
rm -f "$TMPDIR"/cv_*_f0.pt

cd src
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export PYTHONPATH="$ROOT/src"

nohup "$PY" -u -m models.cv_eval \
  --dataset ../data/final/dataset_v4_full.jsonl \
  --folds 5 --cm_seeds 0 1 2 \
  --baselines roberta_cls bert_cls bge_lr esim \
  --tmpdir "$TMPDIR" \
  --out "$OUT" \
  > "$LOG" 2>&1 &

echo "started cv_eval pid=$!"
sleep 5
tail -8 "$LOG"
pgrep -af 'models.cv_eval' || echo "cv not running"
