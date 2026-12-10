#!/bin/bash
# [archive] Online DSpark TRPO (gold-tree) 续训 for TeleChat4-29B.
#
# 在 b15 草稿上续训，loss 换成 gold-tree PPO（--lambda-ce/rank/pg + --ppo-clip-eps + --dspark-omega）。
# 结构参数（block_size / num_layers / mask_token_id / markov_rank）从 --from-pretrained 读。
# 已被 ce_topk_atom_fkl 系列取代，保留备查。
#
# Usage:
#   bash scripts/archive/train_telecom_29b_dspark_trpo.sh 0
#   bash scripts/archive/train_telecom_29b_dspark_trpo.sh 1

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" && pwd)/env.sh"

export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000
export NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY="${NO_PROXY_LIST:?NO_PROXY_LIST 未设置}"
export no_proxy="$NO_PROXY"

NODE_RANK="${1:?usage: $0 <node_rank>}"
MASTER_ADDR="${TRAIN_NODE0_IP:?TRAIN_NODE0_IP 未设置}"
MASTER_PORT="${TRAIN_MASTER_PORT:-29500}"
NNODES="${TRAIN_NNODES:-2}"
NPROC_PER_NODE="${TRAIN_NPROC_PER_NODE:-16}"
NIC_NAME="${NIC_NAME:-eth0}"
if [[ "${NODE_RANK}" == "0" ]]; then
  LOCAL_IP="${TRAIN_NODE0_IP:?TRAIN_NODE0_IP 未设置}"
elif [[ "${NODE_RANK}" == "1" ]]; then
  LOCAL_IP="${TRAIN_NODE1_IP:?TRAIN_NODE1_IP 未设置}"
else
  echo "node_rank must be 0 or 1, got: ${NODE_RANK}" >&2
  exit 1
fi

MODEL="${MODEL:?MODEL 未设置}"
FROM_PRETRAINED="${FROM_PRETRAINED:?FROM_PRETRAINED 未设置}"   # b15
DATA_PATH="${DATA_PATH:?DATA_PATH 未设置}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT:?OUTPUT_ROOT 未设置}/trpo_gold_tree_bs15}"
CODE_PATH="${CODE_PATH:?CODE_PATH 未设置}"
VLLM_ENDPOINT_1="http://${VLLM_NODE0_IP:?VLLM_NODE0_IP 未设置}:${VLLM_PORT:-8000}/v1"
VLLM_ENDPOINT_2="http://${VLLM_NODE1_IP:?VLLM_NODE1_IP 未设置}:${VLLM_PORT:-8000}/v1"
SEQ_LENGTH=3072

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
TARGET_LAYER_IDS="1 10 19 28 37"
ON_GENERATE="delete"

TRAIN_NPUS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"
NUM_TRAIN_NPUS=16

LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_telecom_29b_dspark_trpo_node${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$LOG_DIR/train_node${NODE_RANK}.pid"

export HCCL_IF_IP="${LOCAL_IP}"
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"
echo "[$(date '+%F %T')] starting TRPO train: node_rank=${NODE_RANK} local_ip=${LOCAL_IP} master=${MASTER_ADDR}:${MASTER_PORT}"

echo "=== TRPO gold-tree training on NPU $TRAIN_NPUS ==="
nohup env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" torchrun \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${CODE_PATH}/scripts/train_trpo.py" \
    --verifier-name-or-path "$MODEL" \
    --from-pretrained "$FROM_PRETRAINED" \
    --ref-model-path "$FROM_PRETRAINED" \
    --trust-remote-code \
    --data-path "$DATA_PATH" \
    --vllm-endpoint \
      "$VLLM_ENDPOINT_1" \
      "$VLLM_ENDPOINT_2" \
    --save-path "$OUTPUT_DIR/checkpoints" \
    --trpo-mode "$TRPO_MODE" \
    --epochs "$EPOCHS" \
    --max-steps "$MAX_STEPS" \
    --lr "$LR" \
    --total-seq-len "$SEQ_LENGTH" \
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
    --target-layer-ids $TARGET_LAYER_IDS \
    --draft-attn-impl sdpa \
    --hidden-states-dtype bfloat16 \
    --on-missing generate \
    --on-generate "$ON_GENERATE" \
    --weight-decay 0.01 \
    --num-workers 4 \
    --prefetch-factor 4 \
    --fsdp-shard \
    --log-freq 1 \
    > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "Log file: $LOG_FILE"
echo "View log: tail -f $LOG_FILE"
echo "Stop: kill $(cat "$PID_FILE")"