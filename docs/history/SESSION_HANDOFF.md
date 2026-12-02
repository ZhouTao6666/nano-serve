# Nano-vLLM 推理 Infra 项目：会话交接文档

> 用途：在新的聊天窗口中提供完整上下文，继续当前项目。  
> 更新日期：2026-10-06  
> 工作目录：`/home/zhouziye/learn-nanoVllm/nano-vllm`  
> 当前分支：`develop`  
> 当前 HEAD：`b1c4485 bench: visualize long-prefill decode`

## 1. 新窗口接手说明

这是一个基于 nano-vLLM 的在线推理 Infra 学习项目，项目名可称为 NanoServe。Phase 0、Phase 1、Phase 2 已完成，下一步进入 Phase 3：Chunked Prefill。

新窗口开始后先阅读：

```text
/home/zhouziye/learn-nanoVllm/SESSION_HANDOFF.md
/home/zhouziye/learn-nanoVllm/CHUNKED_PREFILL_SLO_PLAN.md
/home/zhouziye/learn-nanoVllm/PHASE0_SUMMARY.md
/home/zhouziye/learn-nanoVllm/PHASE1_SUMMARY.md
/home/zhouziye/learn-nanoVllm/PHASE2_SUMMARY.md
```

然后执行：

```bash
cd /home/zhouziye/learn-nanoVllm/nano-vllm
git status --short --branch
git log --oneline --decorate -10
```

不要重新实现 Phase 0~2。下一步应先设计 Phase 3 的状态模型和 Scheduler 输出，再开始改代码。

## 2. 用户目标与沟通偏好

最终项目方向：

> NanoServe：面向在线服务的 Chunked Prefill + SLO-aware Scheduler

项目闭环：

```text
发现长 prompt 阻塞 decode
→ 建立在线 benchmark 和逐 token 时间线
→ 实现 Chunked Prefill
→ 实现 SLO-aware Scheduler
→ 用 TTFT/TPOT/ITL/goodput 验证
→ 形成可写入简历的推理 Infra 项目
```

用户偏好中文和非常具体的代码级指导：需要说明哪个文件、哪个函数、插入位置、完整代码以及运行命令，不要只给抽象步骤。

用户通常会自己修改后粘贴日志请求诊断，也可能直接要求代为修改。修改前必须先检查 `git status`，保护已有改动。

## 3. 路径与环境

```text
项目父目录：/home/zhouziye/learn-nanoVllm
Git 仓库：  /home/zhouziye/learn-nanoVllm/nano-vllm
模型：      /home/zhouziye/huggingface/Qwen3-0.6B
Conda env： nano-vllm
Python：    3.11.15
PyTorch：   2.5.1+cu124
CUDA：      12.4
GPU：       NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB
系统：      WSL2 Linux
FlashAttn： 2.7.0.post2
```

进入环境：

```bash
conda activate nano-vllm
cd /home/zhouziye/learn-nanoVllm/nano-vllm
```

自动化 shell 如未激活 Conda，可直接使用：

```text
/home/zhouziye/miniconda3/envs/nano-vllm/bin/python
```

## 4. Git 状态

当前主要提交：

```text
b1c4485 bench: visualize long-prefill decode
2b29b24 bench: report serving latency percentiles and throughput
e131b74 bench: add fixed-concurrency and poisson serving workloads
9ad2f40 chore: add scheduler KV cache and NVTX metrics
ab87063 chore: record per-request serving timeline
416f0cd feat: expose OpenAI-compatible completion endpoint
34aaca7 feat: add asynchronous engine loop
283c51b feat: support request abort and safe shutdown
2c7e0b4 feat: expose per-token engine events
```

交接时工作区 clean：

```text
## develop
```

`benchmarks/results/serving/` 已加入 `.gitignore`。实验数据留在本地，不要重新加入普通提交。

## 5. 已完成阶段

### 5.1 Phase 0：离线 baseline

已完成：

- 修复 Sequence 与 KV Cache block size 一致性；
- BlockManager 单元测试；
- greedy/random/mixed sampling；
- 确定性生成测试；
- Hugging Face token reference；
- 可复现 offline benchmark；
- 环境、Git、workload hash 记录。

详情见 `PHASE0_SUMMARY.md`。

### 5.2 Phase 1：在线服务

已完成：

- 常驻后台 engine thread；
- asyncio-safe command queue；
- 每请求独立输出队列；
- 逐 token `TokenEvent`；
- `/v1/completions` 流式与非流式；
- SSE；
- abort 和客户端断开清理；
- KV Cache 回收；
- `/health`、`/metrics`；
- worker、NCCL、共享内存、CUDA 清理；
- 保留 offline `generate()`。

详情见 `PHASE1_SUMMARY.md`。

### 5.3 Phase 2：Serving Benchmark 与可观测性

已完成：

- 完整服务端请求时间线；
- Scheduler/KV/Prefix/GPU metrics；
- NVTX；
- SSE async client；
- fixed-concurrency、Poisson、scheduled；
- chat、RAG、mixed、HOL；
- 精确 token ID prompt；
- P50/P95/P99；
- JSON/CSV/time-series；
- sweep 聚合和 sample standard deviation；
- request rate 图；
- HOL timeline；
- Prefix Cache 全命中零 query 崩溃修复。

详情见 `PHASE2_SUMMARY.md`。

## 6. 当前核心架构

```text
Offline:
LLM.generate()
    → LLMEngine
    → Scheduler
    → ModelRunner

Online:
FastAPI /v1/completions
    → AsyncLLMEngine.add_request()
    → command queue
    → background engine thread
    → LLMEngine.step_with_events()
    → per-request asyncio.Queue
    → SSE
```

GPU、Scheduler 和 ModelRunner 由 engine thread 串行访问，HTTP event loop 不直接执行 GPU step。

## 7. Phase 2 关键文件

```text
benchmarks/serving/
├── __init__.py
├── client.py
├── metrics.py
├── workloads.py
├── benchmark_serving.py
├── benchmark_sweep.py
└── plot_serving.py
```

- `client.py`：SSE 请求、客户端时间线、RequestResult；
- `metrics.py`：百分位、吞吐、metrics polling、JSON/CSV；
- `workloads.py`：RequestSpec、synthetic prompt、到达模式；
- `benchmark_serving.py`：一次实验入口；
- `benchmark_sweep.py`：扫描和聚合已有实验；
- `plot_serving.py`：rate 曲线和 HOL timeline。

服务端关键文件：

```text
nanovllm/engine/sequence.py
nanovllm/engine/scheduler.py
nanovllm/engine/block_manager.py
nanovllm/engine/llm_engine.py
nanovllm/engine/async_llm_engine.py
nanovllm/entrypoints/api_server.py
nanovllm/config.py
```

## 8. 时间线和指标定义

服务端时间点：

```text
t_arrival
t_admitted
t_first_schedule
t_first_token
t_each_token
t_finished
```

客户端指标：

```text
TTFT = first token arrival - request arrival
E2E  = request finished - request arrival
TPOT = (last token - first token) / (output_tokens - 1)
ITL  = adjacent token arrival gaps
```

汇总输出 `mean/p50/p95/p99/max`。ITL 同时保存 `all_token_itl` 和 `per_request_mean_itl`。

服务端指标包括：

```text
waiting/running requests
request/completion/abort/preemption counters
used/free/total KV blocks
KV usage and peaks
prefix-cache token hit rate
GPU allocated/peak memory
```

## 9. Workload 现状

```text
chat:  input 128~512,   output 128~256
rag:   input 1024~1792, output 32~128
mixed: 80% chat, 20% rag

HOL:
A: t=0.0s, input=128,  output=512
B: t=0.5s, input=1792, output=32
```

Benchmark CLI 默认 `ignore_eos=True`，用于精确控制输出长度；HTTP API 默认 `ignore_eos=False`。可以用 `--no-ignore-eos` 覆盖 benchmark。

到达模式：

- fixed concurrency：closed-loop；
- Poisson：open-loop；
- scheduled：确定性 offset，主要用于 HOL。

## 10. 当前本地实验

本地存在：

- fixed-concurrency chat；
- Poisson mixed 1/2/4/8 rps；
- sweep summary；
- 四张 request rate 图；
- HOL timeline 图；
- 有效 HOL run：`20261006-194604-scheduled-hol-blocking`。

有效 HOL 结果：

```text
A output tokens = 512
B output tokens = 32
success rate = 100%
A max ITL ≈ 508.37 ms
```

现有 rate sweep 每个 rate 只有一次，`num_runs=1`，因此 standard deviation 为 null。工具链支持三次重复；正式报告需要时补足，Phase 3 开发不用重跑已经存在的单次结果。

## 11. 关键问题与解决方式

### 11.1 NCCL 固定端口

ModelRunner 使用：

```text
tcp://localhost:2333
```

API server 运行时再跑 GPU pytest 会出现 `EADDRINUSE`。完整测试前先停止服务端。

### 11.2 HTTP proxy

本机有 `HTTP_PROXY/HTTPS_PROXY=127.0.0.1:7890`。Benchmark client 必须保持：

```python
httpx.AsyncClient(trust_env=False)
```

curl 建议加：

```bash
--noproxy '*'
```

### 11.3 Python 文件编码

编辑器曾把中文 Python 注释保存成 GBK，引发 UTF-8 SyntaxError。当前 Python 注释/docstring 已统一为 ASCII 英文，并配置 UTF-8。后续避免重新加入中文源码注释。

### 11.4 Prefix Cache 全命中

必须维持：

```text
num_cached_tokens < num_prompt_tokens
```

否则 prefill query 长度为 0。当前 BlockManager 强制最后一个完整 prompt block miss/recompute。Phase 3 修改 prefix cache 时必须保留该不变量，或实现更精细的 last-token recompute。

### 11.5 实验状态污染

Prefix Cache 会跨请求保留。要求独立重复实验时，应重启服务端，或未来实现 cache reset。相同 prompt 在同一服务中重复运行会改变 cache hit rate。

## 12. 验证状态

Prefix Cache 修复后，在没有服务端占用 NCCL 端口时：

```text
20 passed in 20.78s
```

交接前最后复查时，API server 正在运行并占用端口 8000 和 NCCL 2333；此时测试得到 16 passed，4 个 GPU 用例因 `EADDRINUSE` 无法启动，不是代码回归。

复验方式：

```bash
# 先在服务端终端 Ctrl+C
python -m pytest -q
```

## 13. 常用命令

启动服务：

```bash
python -m nanovllm.entrypoints.api_server \
  --model /home/zhouziye/huggingface/Qwen3-0.6B \
  --host 127.0.0.1 \
  --port 8000 \
  --gpu-memory-utilization 0.8 \
  --max-model-len 2048 \
  --max-num-batched-tokens 2048 \
  --enforce-eager
```

健康检查：

```bash
curl --noproxy '*' http://127.0.0.1:8000/health
curl --noproxy '*' http://127.0.0.1:8000/metrics
```

HOL：

```bash
python -m benchmarks.serving.benchmark_serving \
  --mode scheduled \
  --workload hol_blocking \
  --model /home/zhouziye/huggingface/Qwen3-0.6B \
  --seed 0 \
  --ignore-eos \
  --metrics-interval 0.05
```

## 14. 下一阶段：Phase 3 Chunked Prefill

目标：把长 prompt 拆成多个 chunk，限制单次 scheduler tick 的 prefill 计算量，保护已有 decode 请求的 ITL/TPOT。

计划中的 MVP 类型：

```python
@dataclass
class PrefillWork:
    seq: Sequence
    token_start: int
    token_end: int

@dataclass
class SchedulerOutput:
    decode_seqs: list[Sequence]
    prefill_work: list[PrefillWork]
    num_scheduled_tokens: int
```

Token budget：

```text
decode token 数 + prefill chunk token 数
    <= max_num_batched_tokens
```

MVP 调度顺序：

1. 先调度所有可执行 decode，每个请求一个 token；
2. 计算剩余 token budget；
3. 选择 prefill 请求；
4. 分配 `min(remaining_prompt, chunk_size, remaining_budget)`；
5. decode micro-batch 与 prefill micro-batch 分开执行；
6. 最后一个 prefill chunk 完成后才采样首 token。

建议 chunk size：

```text
64, 128, 256, 512, 1024
```

推荐实施顺序：

1. 阅读 `Sequence`、`Scheduler.schedule()`、`ModelRunner.prepare_prefill()` 和 `BlockManager`；
2. 设计 `num_computed_tokens` 与 `num_cached_tokens/num_prompt_tokens` 的不变量；
3. 先写纯 Scheduler 单元测试；
4. 引入 `PrefillWork` 和 `SchedulerOutput`；
5. 保留配置开关，使旧非 chunked 路径仍可运行；
6. 改造 input IDs、positions、slot mapping、cu_seqlens；
7. MVP 先在 admission 时预留完整 prompt blocks；
8. 覆盖 chunk/block/prefix/abort 边界；
9. 验证 greedy token 与旧路径完全一致；
10. 用相同 HOL workload 对比 A 的 P99/max ITL。

必测边界：

```text
prompt < chunk_size
prompt == chunk_size
prompt == chunk_size + 1
chunk 跨 KV block
最后一个 chunk 只有 1 token
部分 Prefix Cache 命中
全 Prefix Cache 命中
prefill 中 abort
KV Cache 接近满载
decode 与长 prompt 同时存在
```

## 15. 新窗口推荐开场

在新窗口可以直接说：

> 请先阅读 `/home/zhouziye/learn-nanoVllm/SESSION_HANDOFF.md` 和 `CHUNKED_PREFILL_SLO_PLAN.md`。Phase 0~2 已完成，现在开始 Phase 3。请先结合当前代码详细设计 `num_computed_tokens`、`PrefillWork` 和 `SchedulerOutput`，暂时不要一次性改完全部 GPU 路径。

新窗口应先做代码阅读和状态设计，不要立即进行大范围重构。
