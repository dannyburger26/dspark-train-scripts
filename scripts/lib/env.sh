#!/usr/bin/env bash
# scripts/lib/env.sh —— 训练脚本通用 env 加载（强制覆盖）
#
# 与 dspark-eval-scripts 的 lib/common.sh 不同：训练脚本必须「强制覆盖」关键变量
# （MASTER_ADDR / LOCAL_IP / VLLM_ENDPOINT 等），否则容器里残留的环境变量会静默
# 覆盖正确值（历史上踩过「master 指向残留 IP:60350 而不是训练 master:29500」的坑）。
#
# 用法：训练脚本开头 source 本文件，之后用 ${VAR:?...} 引用关键变量。
#   可指定 TRAIN_ENV=/path/to/xx.env 覆盖默认的 env/train-data3.env。

_TRAIN_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
_TRAIN_ENV="${TRAIN_ENV:-${_TRAIN_REPO_ROOT}/env/train-data3.env}"

if [[ -f "$_TRAIN_ENV" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$_TRAIN_ENV"          # 强制覆盖：source 里的 export 会覆盖已设置的变量
  set +a
  echo "[env] 已加载(强制覆盖) $_TRAIN_ENV"
else
  echo "[WARN] 未找到 env: $_TRAIN_ENV" >&2
  echo "       请先: cp env/train-data3.env.example env/train-data3.env 并填真实值" >&2
fi
unset _TRAIN_REPO_ROOT _TRAIN_ENV
