# dspark-train-scripts

DSpark 投机解码（speculative decoding）**训练**脚本集：用于在 Ascend NPU 上训练 TeleChat4-29B 的 DSpark 草稿头
（CE / topk_atom_fkl / TV / GTO / Domino / DepthCal 等配方）。

与 [dspark-eval-scripts](https://github.com/dannyburger26/dspark-eval-scripts)（评测侧）对称：那边测 **接受长度（AL）**，
这边训 **草稿头**。两者通过共同的模型/数据路径（`env/*.env`）衔接。

> **脱敏约定**：本仓库 public，所有内网 IP 与 hpfs 路径都已脱敏成占位符，
> 真实值放在被 `.gitignore` 忽略的 `env/*.env`（复制模板 `env/*.env.example` 后填写）。

---

## 目录结构

```
scripts/
├── lib/env.sh              # 训练脚本通用：强制加载 env/*.env（覆盖残留环境变量）
├── vllm/                   # 训练前置：教师服务（起 vLLM，输出 hidden states）
│   └── launch_teacher.sh   #   单机 DP16 + EP16，HS_PATH 每次启动自动换新
├── install/                # 装训练代码（对齐某个 commit）
│   ├── install_trpo.sh     #   → 官方 dspark-trpo（含 gold_tree）
│   ├── install_gto.sh      #   → fork feat/gto-magetree（GTO 改造）
│   ├── install_logq.sh     #   → 官方 dspark-trpo @226f2c3（topk_atom_fkl log_softmax 修复）
│   └── install_depthcal.sh #   → 官方 dspark-trpo @da4efc2（DepthCal）
├── exp/                    # 正式训练（active 配方）
│   ├── ce_topk_atom_fkl.sh       #   CE + topk_atom_fkl(2.0)
│   ├── ce_topk_atom_fkl_logq.sh  #   CE + topk_atom_fkl(2.0) log_softmax 修复版
│   └── ce_fkl_depthcal.sh        #   CE + topk_atom_fkl(2.0) + DepthCal（当前主线）
├── archive/                # 历史配方（已实验过，通常不再跑，保留备查）
│   ├── train_telecom_29b_dspark_domino.sh
│   ├── train_telecom_29b_dspark_gto.sh
│   ├── train_telecom_29b_dspark_trpo.sh
│   ├── train_telecom_29b_dspark_trpo_official.sh
│   ├── train_side_trpo_telecom29b.sh
│   └── train_trpo_gold_tree.sh
└── tools/                  # 训练结果分析
    └── plot.py             #   从训练日志画 accept_len / position_acc / loss 曲线（PNG）
```

设计约定：`lib/` 承载 env 加载等公共逻辑，`install/` = 对齐代码，`exp/` = 正式训练配方，
`archive/` = 历史配方；真实 IP/路径只在 `env/*.env`（不提交）。

---

## 快速开始

### 0. 准备 env（一次性）

```bash
cp env/train-data3.env.example env/train-data3.env
# 然后按实际容器填 env/train-data3.env 里的真实 IP 与路径
```

### 1. 起 vLLM 教师服务（两个 vLLM 容器各跑一次）

```bash
# 在 VLLM_NODE0_IP 容器里
bash scripts/vllm/launch_teacher.sh
# 在 VLLM_NODE1_IP 容器里
bash scripts/vllm/launch_teacher.sh
```

两个服务都是单机 16 卡 DP16、互不通信，训练侧轮询 `VLLM_NODE0_IP:8000` / `VLLM_NODE1_IP:8000` 负载均衡。
`HS_PATH` 每次启动自动换新（时间戳），无需手动改。

### 2. 装训练代码（对齐 commit）

```bash
bash scripts/install/install_depthcal.sh
```

### 3. 两节点各跑一次训练

```bash
bash scripts/exp/ce_fkl_depthcal.sh 0   # 训练 master（TRAIN_NODE0_IP）
bash scripts/exp/ce_fkl_depthcal.sh 1   # 训练 worker（TRAIN_NODE1_IP）
```

训练脚本会自动 source `env/train-data3.env`（**强制覆盖**关键变量），日志与 checkpoint 落在
`${OUTPUT_ROOT}/<子目录>/` 下。

---

## 关键环境变量（见 `env/train-data3.env.example`）

| 变量 | 说明 |
|---|---|
| `TRAIN_NODE0_IP` / `TRAIN_NODE1_IP` | 训练 master / worker 内网 IP |
| `TRAIN_MASTER_PORT` | torchrun rendezvous 端口（**别用 8000**，那是 vLLM） |
| `VLLM_NODE0_IP` / `VLLM_NODE1_IP` / `VLLM_PORT` | vLLM 教师服务端点 |
| `PROXY_IP` / `PROXY_PORT` | pip 联网代理（install 用） |
| `CODE_PATH` / `GTO_CODE_PATH` | 训练代码路径（上游 / fork） |
| `VLLM_CODE_PATH` | vLLM 侧 speculators 仓库（含 `launch_vllm.py`） |
| `MODEL` / `DATA_PATH` / `FROM_PRETRAINED` | verifier / 训练数据 / 草稿起点 |
| `OUTPUT_ROOT` | 输出根，各 exp 脚本在此下拼子目录 |

各 `exp/` 脚本的 `OUTPUT_DIR` 默认 = `${OUTPUT_ROOT}/<配方名>`，仍可用 `OUTPUT_DIR=...` 覆盖。

---

## 画训练曲线（tools/plot.py）

```bash
python scripts/tools/plot.py --log "${OUTPUT_ROOT}/<配方>/logs/train_*_node0_*.log" --ckpt-dir "${OUTPUT_ROOT}/<配方>/checkpoints" --prefix <配方名>
```

从训练日志解析 accept_len / accept_rate / full_acc / ce_loss / fkl_loss / loss + position_0..14_acc，
输出 PNG 到 `--out-dir/<prefix>_<时间戳>/`（默认 `./plots/` 下建 `<prefix>_<YYYYmmdd_HHMMSS>/`，如 `depthcal_bs15_20261211_103500`，
多次运行不互相覆盖；`--flat` 关闭时间戳子目录）。
`--ckpt-dir` 可选（画 val 点）；`--b15-ref` 设 b15 position_14 参考线（默认 0.565）。

---

## 已知坑

### 1. MASTER_ADDR 被残留环境变量覆盖

容器里可能残留 `MASTER_ADDR` 等变量，导致 torchrun 连到错的 master。所以本仓库用
`lib/env.sh` **强制覆盖**关键变量（不是「只补未设置」）。跑之前确认脚本开头的
`[env] 已加载(强制覆盖) ...` 打印了正确的 env 文件。

### 2. MASTER_PORT 别用 8000

8000 是 vLLM 服务的默认端口，torchrun rendezvous 用 8000 会撞 vLLM。统一用 `TRAIN_MASTER_PORT=29500`。

### 3. checkpoint_best 按「验证 loss」选，不是 accept_len

训练 checkout 的 `checkpoint_best` symlink 指向验证集 `loss_epoch`（ce + 2×fkl）最小的 epoch，
**不代表 accept_len/AL 最好**。要选 AL 最好的 checkpoint，看训练日志里的 accept_len / position_acc，
而不是 `checkpoint_best`。

### 4. 杀进程只杀自己的，绝不全局 pkill

同一台机器可能有别的容器/任务也在跑训练/vllm。禁止 `pkill -9 -f torchrun` / `pkill -9 -f vllm`。
只按 PID 杀：`kill -9 <PID>` 及其子进程 `pkill -9 -P <PID>`；或 `kill $(cat <pid-file>)`。

---

## 依赖

- 训练代码：`speculators`（editable 安装，见 `scripts/install/`）
- Ascend NPU + torch_npu + torchrun（多机多卡）
- 远程 vLLM serve 教师模型（TeleChat4-29B）