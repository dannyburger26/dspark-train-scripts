#!/bin/bash
# [archive] Gold-tree TRPO for TeleChat4-29B —— 官方示例对齐版。
#
# 基于官方 examples/train/trpo_telechat4_29b_gold_tree.sh，改 CODE_PATH / FROM_PRETRAINED /
# OUTPUT_DIR / 多机 IP / 日志文件名。其余保持官方默认。已被 ce_topk_atom_fkl 系列取代。
#
# Usage:
#   bash scripts/archive/train_telecom_29b_dspark_trpo_official.sh 0
#   bash scripts/archive/train_telecom_29b_dspark_trpo_official.sh 1

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" && pwd)/env.sh"

export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1 ACLNN_CACHE_LIMIT=100000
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
DATA_PATH="${DATA_PATH:?DATA_PATH 未设置}"
CODE_PATH="${CODE_PATH:?CODE_PATH 未设置}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT:?OUTPUT_ROOT 未设置}/trpo_gold_tree_bs15_official}"
FROM_PRETRAINED="${FROM_PRETRAINED:?FROM_PRETRAINED 未设置}"
REF_MODEL_PATH="${REF_MODEL_PATH:-$FROM_PRETRAINED}"
export PYTHONPATH="${CODE_PATH}/src${PYTHONPATH:+:$PYTHONPATH}"

VLLM_ENDPOINTS=(
  "http://${VLLM_NODE0_IP:?VLLM_NODE0_IP 未设置}:${VLLM_PORT:-8000}/v1"
  "http://${VLLM_NODE1_IP:?VLLM_NODE1_IP 未设置}:${VLLM_PORT:-8000}/v1"
)

SEQ_LENGTH="${SEQ_LENGTH:-3072}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-3e-5}"
OPTIMIZER="${OPTIMIZER:-adamw}"
LOGGER="${LOGGER:-trackio}"

BLOCK_SIZE=15
MAX_ANCHORS="${MAX_ANCHORS:-256}"
MAX_TRPO_ANCHORS="${MAX_TRPO_ANCHORS:-64}"
TREE_TOP_K="${TREE_TOP_K:-4}"
TREE_MAX_NODES="${TREE_MAX_NODES:-32}"
TREE_PACK_MODE="${TREE_PACK_MODE:-leaf-up}"
DSPARK_OMEGA="${DSPARK_OMEGA:-0.3}"
REWARD_GAMMA="${REWARD_GAMMA:-7.0}"
PPO_CLIP_EPS="${PPO_CLIP_EPS:-0.5}"
CHECKPOINT_EVERY_STEPS="${CHECKPOINT_EVERY_STEPS:-500}"
MAX_STEPS="${MAX_STEPS:-0}"
TARGET_LAYER_IDS="1 10 19 28 37"
DRAFT_ATTN_IMPL="sdpa"
MASK_TOKEN_ID=139
MARKOV_RANK=256
MARKOV_HEAD_TYPE="${MARKOV_HEAD_TYPE:-vanilla}"
LOSS_FN='{"ce": 0.1, "tv": 0.9}'
ON_GENERATE="${ON_GENERATE:-delete}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-300}"

TRAIN_NPUS="${TRAIN_NPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
NUM_TRAIN_NPUS="${NUM_TRAIN_NPUS:-$NPROC_PER_NODE}"

LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR" "$OUTPUT_DIR/checkpoints"
LOG_FILE="$LOG_DIR/trpo_node${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$LOG_DIR/trpo_node${NODE_RANK}.pid"

export HCCL_IF_IP="${LOCAL_IP}"
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"

echo "[$(date '+%F %T')] gold-tree TRPO node_rank=${NODE_RANK} local_ip=${LOCAL_IP} master=${MASTER_ADDR}:${MASTER_PORT}"
echo "Draft: $FROM_PRETRAINED"
echo "Ref:   $REF_MODEL_PATH"
echo "Log:   $LOG_FILE"

cd "$CODE_PATH"

nohup env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${CODE_PATH}/scripts/train_trpo.py" \
  --trpo-mode gold-tree \
  --verifier-name-or-path "$MODEL" \
  --trust-remote-code \
  --data-path "$DATA_PATH" \
  --vllm-endpoint "${VLLM_ENDPOINTS[@]}" \
  --save-path "$OUTPUT_DIR/checkpoints" \
  --log-dir "$OUTPUT_DIR/logs" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  --optimizer "$OPTIMIZER" \
  --logger "$LOGGER" \
  --total-seq-len "$SEQ_LENGTH" \
  --speculator-type dspark \
  --from-pretrained "$FROM_PRETRAINED" \
  --ref-model-path "$REF_MODEL_PATH" \
  --block-size "$BLOCK_SIZE" \
  --max-anchors "$MAX_ANCHORS" \
  --max-trpo-anchors "$MAX_TRPO_ANCHORS" \
  --tree-top-k "$TREE_TOP_K" \
  --tree-max-nodes "$TREE_MAX_NODES" \
  --tree-pack-mode "$TREE_PACK_MODE" \
  --dspark-omega "$DSPARK_OMEGA" \
  --dflash-decay-gamma "$REWARD_GAMMA" \
  --ppo-clip-eps "$PPO_CLIP_EPS" \
  --checkpoint-every-steps "$CHECKPOINT_EVERY_STEPS" \
  --max-steps "$MAX_STEPS" \
  --target-layer-ids $TARGET_LAYER_IDS \
  --draft-attn-impl "$DRAFT_ATTN_IMPL" \
  --mask-token-id "$MASK_TOKEN_ID" \
  --markov-rank "$MARKOV_RANK" \
  --markov-head-type "$MARKOV_HEAD_TYPE" \
  --loss-fn "$LOSS_FN" \
  --hidden-states-dtype bfloat16 \
  --on-missing generate \
  --on-generate "$ON_GENERATE" \
  --request-timeout "$REQUEST_TIMEOUT" \
  --weight-decay 0.01 \
  --scheduler-type cosine \
  --scheduler-warmup-ratio 0.04 \
  --fsdp-shard \
  --num-workers 4 \
  --prefetch-factor 4 \
  --log-freq 1 \
  > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "PID file: $PID_FILE"
echo "Follow: tail -f $LOG_FILE"
echo "Stop:   kill \$(cat $PID_FILE)"