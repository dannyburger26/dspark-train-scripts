#!/bin/bash
# 训练侧：装 speculators 主包（editable，对齐官方 dspark-trpo，含 gold_tree）。
# 只装主包 speculators；hs_connectors 是 vLLM 侧才需要的，这里不装。
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" && pwd)/env.sh"

CODE_PATH="${CODE_PATH:?CODE_PATH 未设置（见 env/train-data3.env）}"
PYTHON="${PYTHON:?PYTHON 未设置（见 env/train-data3.env）}"

# 代理（pip 联网下载依赖用）
export http_proxy="http://${PROXY_IP:?}:${PROXY_PORT:?}"
export https_proxy="http://${PROXY_IP}:${PROXY_PORT}"
export HTTP_PROXY="http://${PROXY_IP}:${PROXY_PORT}"
export HTTPS_PROXY="http://${PROXY_IP}:${PROXY_PORT}"

cd "$CODE_PATH"

echo "=== 1/3 对齐官方 dspark-trpo 分支 ==="
git fetch origin dspark-trpo
git reset --hard origin/dspark-trpo
git log --oneline -1

echo "=== 2/3 装主包（editable，指向 src）==="
"$PYTHON" -m pip install -e . --no-deps -q

echo "=== 3/3 验证 gold_tree ==="
"$PYTHON" -c "from speculators.train.trpo.gold_tree import compute_gold_tree_ppo_batch_loss; print('gold_tree OK')"

echo "完成。speculators 现在指向:"
"$PYTHON" -c "import speculators; print(speculators.__file__)"
