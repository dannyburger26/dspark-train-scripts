#!/bin/bash
# 训练侧：装 speculators 主包，对齐官方 dspark-trpo 最新（da4efc2 = DepthCal）。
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

echo "=== 1/3 fetch + 对齐官方 dspark-trpo（DepthCal 版 da4efc2）==="
git fetch origin dspark-trpo
git reset --hard origin/dspark-trpo
git log --oneline -1        # 应显示 da4efc2 feat: add DSpark DepthCal

echo "=== 2/3 装主包（editable，指向 src）==="
"$PYTHON" -m pip install -e . --no-deps -q

echo "=== 3/3 验证 DepthCal ==="
"$PYTHON" -c "from speculators.models.dspark.core import DSparkDraftModel; assert hasattr(DSparkDraftModel, 'combine_proposer_markov'); from speculators.models.dspark.config import DSparkSpeculatorConfig; assert 'enable_depth_calibration' in DSparkSpeculatorConfig.model_fields; print('DepthCal OK')"

echo "完成。speculators 现在指向:"
"$PYTHON" -c "import speculators; print(speculators.__file__)"
