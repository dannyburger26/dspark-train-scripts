#!/bin/bash
# 训练侧：装 speculators 主包（editable），并切到 fork 的 feat/gto-magetree 分支（含 GTO 改造）。
# 适配 GTO：clone/fetch dannyburger26/speculators 的 feat/gto-magetree 分支 + 验证 GTO 三个核心函数。
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" && pwd)/env.sh"

CODE_PATH="${GTO_CODE_PATH:?GTO_CODE_PATH 未设置（见 env/train-data3.env）}"
PYTHON="${PYTHON:?PYTHON 未设置（见 env/train-data3.env）}"
FORK_REPO="https://github.com/dannyburger26/speculators.git"
BRANCH="feat/gto-magetree"

# 代理（pip 下载用）
export http_proxy="http://${PROXY_IP:?}:${PROXY_PORT:?}"
export https_proxy="http://${PROXY_IP}:${PROXY_PORT}"
export HTTP_PROXY="http://${PROXY_IP}:${PROXY_PORT}"
export HTTPS_PROXY="http://${PROXY_IP}:${PROXY_PORT}"

echo "=== 1/4 获取 fork 的 feat/gto-magetree 分支代码 ==="
if [ ! -d "$CODE_PATH/.git" ]; then
    echo "首次部署：clone $FORK_REPO"
    git clone "$FORK_REPO" "$CODE_PATH"
fi
cd "$CODE_PATH"
git fetch origin "$BRANCH"
git checkout -B "$BRANCH" "origin/$BRANCH"
git log --oneline -1

echo "=== 2/4 装主包（editable，含 src，--no-deps 跳过依赖）==="
"$PYTHON" -m pip install -e . --no-deps -q

echo "=== 3/4 验证 GTO 三个核心函数（建树 / 树奖励 / GTO loss）==="
"$PYTHON" -c "
from speculators.train.trpo.expand import expand_and_pack_tree_best_first, _best_first_select
from speculators.train.trpo.reward import compute_gto_tree_reward
from speculators.train.trpo.gold_tree import compute_gto_ppo_batch_loss
print('GTO 核心函数 OK: best_first + tree_reward + gto_ppo_loss')
"

echo "=== 4/4 验证 train_trpo.py 已接入 gto mode ==="
if grep -q '"gto"' "$CODE_PATH/scripts/train_trpo.py"; then
    echo "train_trpo.py 已含 gto mode ✓"
else
    echo "⚠️ train_trpo.py 未找到 gto mode，请确认分支正确"
    exit 1
fi

echo
echo "安装完成，包路径:"
"$PYTHON" -c "import speculators; print(speculators.__file__)"
echo "下一步：确认启动脚本里 CODE_PATH 与本脚本一致，然后 bash scripts/archive/train_telecom_29b_dspark_gto.sh 0"
