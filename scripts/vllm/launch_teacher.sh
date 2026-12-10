#!/bin/bash
# vLLM 教师服务启动（训练前置）：TeleChat4-29B DP16 + EP16，输出 hidden states 给训练。
#
# 两个 vLLM 容器（VLLM_NODE0_IP / VLLM_NODE1_IP）各跑一份：都是单机 16 卡 DP16，
# 互不通信（MASTER_ADDR=127.0.0.1），训练侧从外部轮询两个 endpoint 负载均衡。
#
# HS_PATH 每次启动自动换新（时间戳），避免和旧数据/旧实验冲突。
# 注意：online 训练通过 HTTP 实时返回 hidden states，训练不依赖 HS_PATH 的磁盘内容，
#       所以每次换新是安全的（只是 vLLM 侧的落盘目录，便于留档/排查）。
#
# Usage（每个 vLLM 容器各跑一次）:
#   bash scripts/vllm/launch_teacher.sh

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" && pwd)/env.sh"

export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY="${NO_PROXY_LIST:?NO_PROXY_LIST 未设置}"
export no_proxy="$NO_PROXY"

# 单机 rendezvous（vLLM 服务，不是训练 torchrun）
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=34655
export GLOO_SOCKET_IFNAME=lo

# ============ Configuration ============
MODEL="${MODEL:?MODEL 未设置（见 env/train-data3.env）}"
VLLM_CODE_PATH="${VLLM_CODE_PATH:?VLLM_CODE_PATH 未设置（见 env/train-data3.env）}"
TS="$(date +%Y%m%d_%H%M%S)"
HS_PATH="${OUTPUT_ROOT:?OUTPUT_ROOT 未设置}/hidden_states_${TS}"   # 每次启动自动换新
VLLM_PORT=8000

# DSpark-specific：必须与训练脚本 TARGET_LAYER_IDS 一致
TARGET_LAYER_IDS="1 10 19 28 37"

VLLM_NPUS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"

MAX_MODEL_LEN=8192
MAX_NUM_BATCHED_TOKENS=8192
MAX_NUM_SEQS=32

VLLM_EXTRA_ARGS=(
    --data-parallel-size 16
    --tensor-parallel-size 1
    --enable-expert-parallel
    --trust-remote-code
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
    --max-num-seqs "$MAX_NUM_SEQS"
    --gpu-memory-utilization 0.9
)

mkdir -p "$HS_PATH"

# 日志固定绝对路径（不随「跑脚本时的当前目录」漂移）+ pid 文件留档
LOG_DIR="${OUTPUT_ROOT:?OUTPUT_ROOT 未设置}/logs_vllm"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/vllmserver_telecom_29b_dp16_ep16_${TS}.log"
PID_FILE="${LOG_DIR}/vllm_${VLLM_PORT}.pid"

unset LOCAL_RANK
unset RANK
unset WORLD_SIZE

echo "=== Launching vLLM server on Ascend NPU(s): $VLLM_NPUS ==="
echo "HS_PATH: $HS_PATH"
nohup env ASCEND_RT_VISIBLE_DEVICES="$VLLM_NPUS" python "$VLLM_CODE_PATH/scripts/launch_vllm.py" "$MODEL" \
    --target-layer-ids $TARGET_LAYER_IDS \
    --hidden-states-path "$HS_PATH" \
    -- --port "$VLLM_PORT" "${VLLM_EXTRA_ARGS[@]}" > "$LOG_FILE" 2>&1  &
VLLM_PID=$!
echo "$VLLM_PID" > "$PID_FILE"

cleanup() {
    echo "Stopping vLLM server..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
}
trap cleanup INT TERM

echo "Waiting for vLLM server to be ready..."
until curl --noproxy '*' -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" > /dev/null 2>&1; do
    echo "vLLM not ready yet..."
    sleep 5
done
echo "vLLM server ready. HS_PATH=$HS_PATH"
echo "Log:      $LOG_FILE"
echo "PID file: $PID_FILE  (停止: kill \$(cat $PID_FILE))"
