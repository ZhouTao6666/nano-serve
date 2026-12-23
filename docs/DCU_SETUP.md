# 在海光 BW1000 上运行 NanoServe

以下命令从仓库根目录运行。需要 Slurm、Apptainer、可访问的模型目录和带海光 DTK 的 SIF 镜像。计算节点需要能访问同一份仓库和权重。请按实际环境设置绝对路径。

```bash
export NANOSERVE_SIF=/path/to/hygon.sif
export NANOSERVE_MODELS=/path/to/models
export NANOSERVE_MODEL="$NANOSERVE_MODELS/Qwen3-0.6B"
export NANOSERVE_DATASETS=/path/to/datasets
export SLURM_PARTITION=your_partition
```

容器脚本将仓库挂载为可写，模型与数据目录挂载为只读。环境变量也可写在本地忽略的 `.dcu/local.env` 中，脚本启动时会加载该文件。提交服务作业时请在提交环境中导出 `NANOSERVE_MODEL`。如果系统尚未提供 apptainer 命令，脚本会加载 `NANOSERVE_APPTAINER_MODULE` 指定的模块（默认 apptainer/1.2.4）。

## 环境与安装

在镜像内使用 Python 3.10 和预装的海光 GPU 库。依赖覆盖及编译缓存放在项目的 `.dcu/` 下。

初次安装（当前工作目录为项目根目录）：

```bash
scripts/dcu/container.sh setup
```

如需代理，可将 pip 参数附在 `setup` 后，如 `--proxy http://HOST:PORT`。
安装仅覆盖 `scripts/dcu/requirements.txt` 中的依赖。海光版 Torch、Triton、Flash Attention
来自镜像，请勿用普通 PyPI 包替换。源码通过 `PYTHONPATH` 导入，无需运行会自动解析 GPU 依赖的 `pip install -e .`。
虚拟环境依赖镜像的系统库，不能在宿主机直接 `source .dcu/venv/bin/activate` 后使用。

## 启动服务

```bash
sbatch -p "$SLURM_PARTITION" scripts/dcu/serve.slurm
squeue -u "$USER"
```

默认申请单张 DCU、8 CPU、24 GiB 内存，最多 2 小时，运行本地 Qwen3-0.6B。
日志位置：`nano-serve-JOBID.out` 和 `.err`。
默认 HTTP 8000，监听计算节点地址。节点名会在日志中输出。

```bash
curl --noproxy '*' http://NODE:8000/health
curl --noproxy '*' -N http://NODE:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of China is","temperature":0,"max_tokens":32,"stream":true}'
```

登录节点的 `127.0.0.1` 不指向计算节点。若节点无法直接访问，可使用：

```bash
srun --jobid=JOBID --overlap -N1 -n1 curl --noproxy '*' http://127.0.0.1:8000/health
```

更改端口、模型或额外 CLI 参数：

```bash
sbatch -p "$SLURM_PARTITION" --export=ALL,NANOSERVE_PORT=8010 scripts/dcu/serve.slurm
sbatch -p "$SLURM_PARTITION" --export=ALL,NANOSERVE_MODEL=/absolute/model/path scripts/dcu/serve.slurm
sbatch -p "$SLURM_PARTITION" scripts/dcu/serve.slurm --max-model-len 2048 --max-num-batched-tokens 2048
```

默认启用 Chunked Prefill v3，并使用 `--enforce-eager`。先验证该路径，图捕获与多卡通信不包含在这份配置的默认验证范围。
服务采用项目现有的原始 completion 接口；聊天消息需先用 tokenizer 应用模板。

结束自己提交的服务作业：

```bash
scancel JOBID
```

## 在已有单卡分配中验证

```bash
srun --jobid=JOBID --overlap -N1 -n1 \
  scripts/dcu/container.sh python -u scripts/dcu/smoke.py
```

smoke 检查单卡矩阵计算、真实模型生成、普通执行与分块 v3 的 greedy token 一致性，
结果写入 `.dcu/smoke-result.json`。

设备隔离沿用本集群已验证的 hyhal 约定：Slurm 物理卡号加一设置
`HIP_VISIBLE_DEVICES_IDX`，容器内逻辑设备为 0；不手动绑定 `/dev` 设备节点。
这些约定针对本平台，迁移到其他集群时需重新检查。

## 已安装版本

- Python 3.10（容器内）
- Torch `2.9.0+das.opt1.dtk2604.2605221631.g928d6a`
- Triton `3.5.1+das.opt1.dtk2604.torch290.2605281608.g799061`
- Flash Attention `2.8.3+das.opt1.dtk2604.torch290.2606090958.g6e6dc7`
- Transformers `4.57.6`；NumPy `1.26.4`

首次运行会调用海光编译器编译 TorchInductor/Triton 算子，共享文件系统上可能较慢。
本镜像的 Flash Attention 依据实际设备选择导出接口；登录节点没有 DCU 时，
导入项目可能报 `cannot import name flash_attn_varlen_func`，请在 DCU 分配中执行模型命令和项目测试。

## 本次验证记录

2026-12-08 在单张 BW/gfx936 DCU 上完成：

- 单卡 BF16 矩阵计算通过。
- Qwen3-0.6B eager 推理通过；普通模式和 Chunked Prefill v3 均输出“中国的首都是北京。”，生成 token ID 完全一致。
- 配置、BlockManager、Chunked Scheduler、v3 调度相关现有测试：23 passed。
- 4096 上下文、80 KV blocks、v3、eager 的 HTTP 服务启动成功；`/health`、普通 completion、SSE completion 检查通过。
- Shell 语法和 `git diff --check` 通过；`sbatch --test-only` 接受启动脚本参数。

原始证据（本地忽略文件）：`.dcu/smoke-result.json`、`.dcu/unit-tests.log`、
`.dcu/api-result.json`、`.dcu/api-server.log`。测试完成后释放临时作业，未保留常驻服务。
这些验证不包含吞吐基准、长时间稳定性、多卡或图捕获。

可以从登录节点检查一个已启动的 API：

```bash
python3 scripts/dcu/check_api.py http://NODE:8000
```

## 两卡 Qwen3-30B-A3B

在已有两卡 Slurm 分配中运行以下命令，预先导出上述变量。此命令使用 BF16 权重、TP=2、分组专家计算和纯 Decode 图重放。

```bash
export NANOSERVE_MODEL="$NANOSERVE_MODELS/Qwen3-30B-A3B"
srun -N1 -n1 scripts/dcu/container.sh python -m nanovllm.entrypoints.api_server \
  --model "$NANOSERVE_MODEL" --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 2 --moe-backend fused \
  --max-model-len 2048 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --gpu-memory-utilization 0.8 --num-kv-cache-blocks 256 \
  --enable-chunked-prefill --chunked-prefill-version v3 --prefill-chunk-size 512
```

客户端在同一计算节点连接 localhost。更多配置见[消融实验](experiments/moe.md)与[专家并行](MOE_GRAPH_EP.md)。
