# 约定

## 服务器上执行的 shell 命令：一律写成单行

给用户要在服务器终端里粘贴执行的命令，**必须是一整行**，不要用 `\` 折行、不要写成多行代码块。
原因：用户是直接复制粘贴到终端，多行容易漏行、换行被吃掉、或粘贴顺序出错。

✅ 正确（单行）：

```shell
DSH_ENV=env/server1.env MLPERF100_DIR=/path/to/mlperf D_CKPT1='/path/to/ckpt1' bash scripts/exp/ce_fkl_depthcal.sh 0
```

❌ 错误（折行）：

```shell
TRAIN_ENV=env/xx.env \
bash scripts/exp/ce_fkl_depthcal.sh 0
```

补充：

- 一条命令一个代码块；需要多条就分成多个代码块，每块都是单行。
- 仓库里**存盘**的脚本（`scripts/**.sh`）不受此限，可以正常换行——这条只针对「给用户粘贴执行」的命令。
- 值里有空格就用单引号包住整段路径。

## 其它已形成的做法

- 训练前先跑 `scripts/install/` 对齐代码到指定 commit（`git log --oneline -1` 确认）。
- 跑之前确认 vLLM 教师服务已就绪：`curl -s http://<vllm>:8000/v1/models`。
- 两节点训练：先 `node_rank=0`（master）再 `node_rank=1`（worker），各跑一个 shell。
- 找日志：`tail -f ${OUTPUT_ROOT}/<子目录>/logs/*.log`；停训：`kill $(cat ${OUTPUT_ROOT}/<子目录>/logs/train_node*.pid)`。
- 选 checkpoint 看训练日志的 accept_len / position_acc，**不要信 checkpoint_best（按 loss 选）**。

## 脱敏：仓库内脚本不写真实 IP / hpfs 路径

本仓库 public，`scripts/` 下任何 `.sh` 都不许出现真实内网 IP（`10.127.x.x`、`80.5.x.x`）或 `/hpfs/...` 真实路径。

- 真实值放 `env/*.env`（.gitignore，不提交）；脚本用 `${VAR:?...}` 从 env 读，强制缺失即报错。
- 需要新增真实路径时：在 `env/train-data3.env.example` 加占位符 + 在本地 `env/train-data3.env` 加真实值。
- `git add` 前自查：`grep -rnE '10\.127\.|80\.5\.|/hpfs/' scripts/` 不应命中真实 IP/路径（占位符 `<...>` 或 `/path/to/...` 除外）。

## 杀进程：只杀自己的，绝不全局 pkill

同一台机器上可能有**别的容器/任务**也在跑训练或 vllm（历史上按名字/端口 pkill 误杀过别人的服务）。

- **禁止**：`pkill -9 -f torchrun`、`pkill -9 -f vllm`、`npu-smi … | xargs kill -9` 这类全局杀法；
  给用户的清理命令也不能是全局的。
- **允许**：按明确 PID 杀（`kill -9 <PID>`）及其子进程（`pkill -9 -P <PID>`）；
  `kill $(cat <pid-file>)`（按 PID 文件）。