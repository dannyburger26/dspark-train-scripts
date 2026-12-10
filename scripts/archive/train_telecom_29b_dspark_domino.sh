#!/bin/bash
# [archive] DSpark Domino head（GRU 前缀 state + 低秩 logit 修正）续训 for TeleChat4-29B.
#
# 与 ce_topk_atom_fkl.sh 的区别：
#   1. MARKOV_HEAD_TYPE=domino  ← 把一阶 Markov 换成 Domino 式 GRU 递归 head
#   2. LOSS_FN=ce+tv            ← TV 直接优化接受率（不是 forward KL）
#   3. warm-start：FROM_PRETRAINED 指向 b15，backbone + markov_w1 复用，GRU/corr 随机初始化
#
# 结果：position_14 0.546 / accept_len 6.8（比 b15 还差），已停用。
# 代码：GTO_CODE_PATH 里 checkout feat/domino-head 分支。
#
# Usage:
#   bash scripts/archive/train_telecom_29b_dspark_domino.sh 0
#   bash scripts/archive/train_telecom_29b_dspark_domino.sh 1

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

# ---- Verifier / data / draft ----
MODEL="${MODEL:?MODEL 未设置}"
DATA_PATH="${DATA_PATH:?DATA_PATH 未设置}"
CODE_PATH="${GTO_CODE_PATH:?GTO_CODE_PATH 未设置}"   # 含 feat/domino-head 分支
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT:?OUTPUT_ROOT 未设置}/dspark_domino_bs15}"
FROM_PRETRAINED="${FROM_PRETRAINED:?FROM_PRETRAINED 未设置}"   # warm-start
export PYTHONPATH="${CODE_PATH}/src${PYTHONPATH:+:$PYTHONPATH}"

VLLM_ENDPOINTS=(
  "http://${VLLM_NODE0_IP:?VLLM_NODE0_IP 未设置}:${VLLM_PORT:-8000}/v1"
  "http://${VLLM_NODE1_IP:?VLLM_NODE1_IP 未设置}:${VLLM_PORT:-8000}/v1"
)

SEQ_LENGTH="${SEQ_LENGTH:-3072}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"                       # GRU head 是新参数，比续训 Markov 的 3e-5 略大
OPTIMIZER="${OPTIMIZER:-adamw}"
LOGGER="${LOGGER:-}"

BLOCK_SIZE=15
MAX_ANCHORS="${MAX_ANCHORS:-512}"
DFLASH_DECAY_GAMMA="${DFLASH_DECAY_GAMMA:-7.0}"
TARGET_LAYER_IDS="1 10 19 28 37"
DRAFT_ATTN_IMPL="sdpa"
MASK_TOKEN_ID=139
MARKOV_RANK=256
MARKOV_HEAD_TYPE="${MARKOV_HEAD_TYPE:-domino}"     # Domino GRU head
LOSS_FN="${LOSS_FN:-{\"ce\": 0.1, \"tv\": 0.9}}"   # TV 直接优化接受率
ON_GENERATE="${ON_GENERATE:-delete}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-300}"
CHECKPOINT_FREQ="${CHECKPOINT_FREQ:-0.1}"

TRAIN_NPUS="${TRAIN_NPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
NUM_TRAIN_NPUS="${NUM_TRAIN_NPUS:-$NPROC_PER_NODE}"

LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR" "$OUTPUT_DIR/checkpoints"
LOG_FILE="$LOG_DIR/train_domino_node${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"
PID_FILE="$LOG_DIR/train_node${NODE_RANK}.pid"

export HCCL_IF_IP="${LOCAL_IP}"
export GLOO_SOCKET_IFNAME="${NIC_NAME}"
export TP_SOCKET_IFNAME="${NIC_NAME}"
export HCCL_SOCKET_IFNAME="${NIC_NAME}"

echo "[$(date '+%F %T')] Domino head train: node_rank=${NODE_RANK} local_ip=${LOCAL_IP} master=${MASTER_ADDR}:${MASTER_PORT}"
echo "Head:    $MARKOV_HEAD_TYPE (GRU prefix state + low-rank correction)"
echo "Loss:    $LOSS_FN"
echo "Draft:   $FROM_PRETRAINED (warm-start backbone)"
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