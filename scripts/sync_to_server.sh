#!/usr/bin/env bash
# 把代码 + 原始数据上传到服务器。原始数据(raw)一次性上传；代码每次同步。
# 用法：bash scripts/sync_to_server.sh [code|raw|all]
set -e
REMOTE=claimarc-gpu
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_ROOT="/root/claimarc"
WHAT="${1:-code}"

ssh "$REMOTE" "mkdir -p $REMOTE_ROOT/data/raw $REMOTE_ROOT/data/index"

if [[ "$WHAT" == "code" || "$WHAT" == "all" ]]; then
  echo "=== sync code (src, scripts, env.sh, requirements) ==="
  rsync -az --delete \
    "$LOCAL_ROOT/src/" "$REMOTE:$REMOTE_ROOT/src/"
  rsync -az "$LOCAL_ROOT/scripts/" "$REMOTE:$REMOTE_ROOT/scripts/"
  rsync -az "$LOCAL_ROOT/env.sh" "$LOCAL_ROOT/requirements.txt" "$REMOTE:$REMOTE_ROOT/"
  # 服务器端 env：CLAIMARC_ROOT 指向远程
  ssh "$REMOTE" "sed -i 's#^export CLAIMARC_ROOT=.*#export CLAIMARC_ROOT=$REMOTE_ROOT#' $REMOTE_ROOT/env.sh"
fi

if [[ "$WHAT" == "raw" || "$WHAT" == "all" ]]; then
  echo "=== sync index ==="
  rsync -az "$LOCAL_ROOT/data/index/" "$REMOTE:$REMOTE_ROOT/data/index/"
  echo "=== sync raw/comment + raw/srt_cut ==="
  rsync -az "$LOCAL_ROOT/data/raw/comment/"  "$REMOTE:$REMOTE_ROOT/data/raw/comment/"
  rsync -az "$LOCAL_ROOT/data/raw/srt_cut/"  "$REMOTE:$REMOTE_ROOT/data/raw/srt_cut/"
  echo "=== sync raw/product_images (大, 3.4G) ==="
  rsync -az --info=progress2 "$LOCAL_ROOT/data/raw/product_images/" "$REMOTE:$REMOTE_ROOT/data/raw/product_images/"
fi
echo "[sync->server] $WHAT done"
