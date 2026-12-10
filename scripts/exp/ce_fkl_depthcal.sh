#!/bin/bash
# CE + topk_atom_fkl(2.0) + DepthCal for TeleChat4-29B (Xing4_0) DSpark on Ascend.
#
# 上游 da4efc2「DSpark DepthCal」：per-depth rho/kappa 缩放混合 proposer + Markov logits。
#   logits_i = exp(rho_i) * u_i + exp(kappa_i) * Markov_i
#   2*block_size = 30 个恒等初始化标量（rho=kappa=0 退化为原始 proposer+Markov 相加），
#   双 LR：backbone lr=3e-5 / depth_rho,kappa lr=6e-4。不动 29B 架构，只加 30 个标量。
#   目的：提 accept_len（CE/FKL 已证提不动）。
#
# 前置：
#   1. 先跑 scripts/install/install_depthcal.sh（对齐 origin/dspark-trpo 的 da4efc2）
#   2. vLLM 已在两个端点 serve TeleChat4-29B（--target-layer-ids 1 10 19 28 37 --trust-remote-code）
#
# Usage (one shell per node):
#   bash scripts/exp/ce_fkl_depthcal.sh 0   # 训练 master（TRAIN_NODE0_IP）
#   bash scripts/exp/ce_fkl_depthcal.sh 1   # 训练 worker（TRAIN_NODE1_IP）

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../lib" && pwd)/env.sh"

export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=2 ACLNN_CACHE_LIMIT=100000
export NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY="${NO_PROXY_LIST:?NO_PROXY_LIST 未设置}"
export no_proxy="$NO_PROXY"

NODE_RANK="${1:?usage: $0 <node_rank>}"
MASTER_ADDR="${TRAIN_NODE0_IP:?TRAIN_NODE0_IP 未设置}"   # 训练 master
MASTER_PORT="${TRAIN_MASTER_PORT:-29500}"               # 别用 8000（vLLM 默认端口）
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

# ---- Verifier / data / draft ----
MODEL="${MODEL:?MODEL 未设置（见 env/train-data3.env）}"
DATA_PATH="${DATA_PATH:?DATA_PATH 未设置}"
CODE_PATH="${CODE_PATH:?CODE_PATH 未设置}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT:?OUTPUT_ROOT 未设置}/ce_topk_atom_fkl_bs15_depthcal}"
FROM_PRETRAINED="${FROM_PRETRAINED:?FROM_PRETRAINED 未设置}"
export PYTHONPATH="${CODE_PATH}/src${PYTHONPATH:+:$PYTHONPATH}"

# Remote vLLM endpoints
VLLM_ENDPOINTS=(
  "http://${VLLM_NODE0_IP:?VLLM_NODE0_IP 未设置}:${VLLM_PORT:-8000}/v1"
  "http://${VLLM_NODE1_IP:?VLLM_NODE1_IP 未设置}:${VLLM_PORT:-8000}/v1"
)

SEQ_LENGTH="${SEQ_LENGTH:-3072}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-3e-5}"
OPTIMIZER="${OPTIMIZER:-adamw}"
LOGGER="${LOGGER:-}"

BLOCK_SIZE=15
MAX_ANCHORS="${MAX_ANCHORS:-512}"
# block=15, accept_len ~8. gamma=20 → slot0≈0.50, slot14=1（浅层权重加大）。
DFLASH_DECAY_GAMMA="${DFLASH_DECAY_GAMMA:-20.0}"
TARGET_LAYER_IDS="1 10 19 28 37"
DRAFT_ATTN_IMPL="sdpa"
MASK_TOKEN_ID=139
MARKOV_RANK=256
MARKOV_HEAD_TYPE="${MARKOV_HEAD_TYPE:-vanilla}"
# log_softmax 修复版 topk_atom_fkl（clamp 死区已修）
LOSS_FN="${LOSS_FN:-{\"ce\": 1.0, \"topk_atom_fkl\": 2.0}}"
# from_pretrained 保留 official confidence head；alpha=0 清零 BCE 项。
CONFIDENCE_HEAD_ALPHA="${CONFIDENCE_HEAD_ALPHA:-0.0}"
# DepthCal：per-depth rho/kappa 缩放。backbone 用 LR=3e-5，这两个向量用独立 6e-4。
DEPTH_SCALE_LR="${DEPTH_SCALE_LR:-6e-4}"
ON_GENERATE="${ON_GENERATE:-delete}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-300}"
CHECKPOINT_FREQ="${CHECKPOINT_FREQ:-0.5}"

TRAIN_NPUS="${TRAIN_NPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
NUM_TRAIN_NPUS="${NUM_TRAIN_NPUS:-$NPROC_PER_NODE}"

LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR" "$OUTPUT_DIR/checkpoints"
LOG_FILE="$LOG_DIR/train_depthcal_node${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$LOG_DIR/train_node${NODE_RANK}.pid"

export HCCL_IF_IP="${LOCAL_IP}"
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"

echo "[$(date '+%F %T')] CE+topk_atom_fkl+DepthCal node_rank=${NODE_RANK} local_ip=${LOCAL_IP} master=${MASTER_ADDR}:${MASTER_PORT}"
echo "Draft:   $FROM_PRETRAINED"
echo "Loss:    $LOSS_FN  deep-exp-decay gamma=$DFLASH_DECAY_GAMMA  conf_alpha=$CONFIDENCE_HEAD_ALPHA"
echo "DepthCal: on  depth_scale_lr=$DEPTH_SCALE_LR"
echo "Log:     $LOG_FILE"

cd "$CODE_PATH"

nohup env ASCEND_RT_VISIBLE_DEVICES="$TRAIN_NPUS" torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${CODE_PATH}/scripts/train.py" \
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
  --block-size "$BLOCK_SIZE" \
  --max-anchors "$MAX_ANCHORS" \
  --target-layer-ids $TARGET_LAYER_IDS \
  --draft-attn-impl "$DRAFT_ATTN_IMPL" \
  --mask-token-id "$MASK_TOKEN_ID" \
  --markov-rank "$MARKOV_RANK" \
  --markov-head-type "$MARKOV_HEAD_TYPE" \
  --no-enable-confidence-head \
  --confidence-head-alpha "$CONFIDENCE_HEAD_ALPHA" \
  --enable-depth-calibration \
  --depth-scale-lr "$DEPTH_SCALE_LR" \
  --loss-fn "$LOSS_FN" \
  --per-position-loss-weight deep-exp-decay \
  --dflash-decay-gamma "$DFLASH_DECAY_GAMMA" \
  --hidden-states-dtype bfloat16 \
  --on-missing generate \
  --on-generate "$ON_GENERATE" \
  --request-timeout "$REQUEST_TIMEOUT" \
  --weight-decay 0.01 \
  --scheduler-type cosine \
  --scheduler-warmup-ratio 0.05 \
  --checkpoint-freq "$CHECKPOINT_FREQ" \
  --fsdp-shard \
  --num-workers 4 \
  --prefetch-factor 4 \
  --log-freq 1 \
  > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"
echo "PID file: $PID_FILE"
echo "Follow: tail -f $LOG_FILE"
echo "Stop:   kill \$(cat $PID_FILE)"