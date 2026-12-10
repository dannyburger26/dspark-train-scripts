#!/bin/bash
# [archive] DSpark TRPO (gold-tree revclip) training —— Qwen3-4B 实验（对齐官方 quickstart 第 7 节）。
#
# 注意：这是 Qwen3-4B 的 gold-tree TRPO 实验（verifier=qwen3_4b），与 TeleChat4-29B 主线无关。
# 路径为 Qwen3-4B 专用，脱敏成占位符，复现时自行填真实值。
#
# Usage:
#   bash scripts/archive/train_trpo_gold_tree.sh

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" && pwd)/env.sh"

export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000
export NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY="${NO_PROXY_LIST:?NO_PROXY_LIST 未设置}"
export no_proxy="$NO_PROXY"
export GLOO_SOCKET_IFNAME=lo

# ===== 路径（Qwen3-4B 专用，按需填）=====
CODE_PATH="${CODE_PATH:?CODE_PATH 未设置}"
MODEL="/path/to/qwen3_4b"                              # verifier (Qwen3-4B)
FROM_PRETRAINED="/path/to/dspark_qwen3_4b_block7"
DATA_PATH="/path/to/qwen-data"
OUTPUT_DIR="trpo_qwen3_4b_gold_tree_revclip"
VLLM_ENDPOINT="http://${VLLM_NODE0_IP:?VLLM_NODE0_IP 未设置}:${VLLM_PORT:-8000}/v1"

TRAIN_NPUS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
NUM_TRAIN_NPUS=16

TRPO_MODE="gold-tree"
EPOCHS=5
MAX_STEPS=0
LR=3e-5
OPTIMIZER="adamw"
SCHEDULER_TYPE="cosine"
SCHEDULER_WARMUP_STEPS=2000
LAMBDA_CE=1.0
LAMBDA_RANK=1.0
LAMBDA_PG=0.1
TREE_TOP_K=4
TREE_MAX_NODES=16
DSPARK_OMEGA=0.3
LOSS_FN='{"ce": 0.1, "tv": 0.9}'
DFLASH_DECAY_GAMMA=4.0
PPO_CLIP_EPS=0.5
MAX_ANCHORS=256
MAX_TRPO_ANCHORS=32
TARGET_LAYER_IDS="1 9 17 25 33"
ON_GENERATE="delete"

LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/trpo_gold_tree_revclip_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$LOG_DIR/trpo.pid"

echo "=== TRPO gold-tree training on NPU $TRAIN_NPUS ==="
nohup env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" torchrun \
    --standalone --nproc_per_node "$NUM_TRAIN_NPUS" \
    "${CODE_PATH}/scripts/train_trpo.py" \
    --verifier-name-or-path "$MODEL" \
    --from-pretrained "$FROM_PRETRAINED" \
    --ref-model-path "$FROM_PRETRAINED" \
    --trust-remote-code \
    --data-path "$DATA_PATH" \
    --vllm-endpoint "$VLLM_ENDPOINT" \
    --save-path "$OUTPUT_DIR/checkpoints" \
    --trpo-mode "$TRPO_MODE" \
    --epochs "$EPOCHS" \
    --max-steps "$MAX_STEPS" \
    --lr "$LR" \
    --optimizer "$OPTIMIZER" \
    --scheduler-type "$SCHEDULER_TYPE" \
    --scheduler-warmup-steps "$SCHEDULER_WARMUP_STEPS" \
    --lambda-ce "$LAMBDA_CE" \
    --lambda-rank "$LAMBDA_RANK" \
    --lambda-pg "$LAMBDA_PG" \
    --tree-top-k "$TREE_TOP_K" \
    --tree-max-nodes "$TREE_MAX_NODES" \
    --dspark-omega "$DSPARK_OMEGA" \
    --loss-fn "$LOSS_FN" \
    --dflash-decay-gamma "$DFLASH_DECAY_GAMMA" \
    --ppo-clip-eps "$PPO_CLIP_EPS" \
    --max-anchors "$MAX_ANCHORS" \
    --max-trpo-anchors "$MAX_TRPO_ANCHORS" \
    --target-layer-ids "$TARGET_LAYER_IDS" \
    --num-workers 4 \
    --prefetch-factor 4 \
    --on-generate "$ON_GENERATE" \
    > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "Log file: $LOG_FILE"
echo "View log: tail -f $LOG_FILE"
echo "Stop: kill $(cat "$PID_FILE")"