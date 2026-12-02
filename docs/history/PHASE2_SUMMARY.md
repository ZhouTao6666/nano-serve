# Nano-vLLM Phase 2 实施总结

> 核对日期：2026-10-06  
> 项目：`/home/zhouziye/learn-nanoVllm/nano-vllm`  
> 分支：`develop`  
> 当前提交：`b1c4485 bench: visualize long-prefill decode`

## 1. 阶段结论

Phase 2 的 Serving Benchmark 与可观测性工程已经完成。项目现在具备：

- 服务端完整请求时间线；
- Scheduler、KV Cache、Prefix Cache、GPU 显存指标；
- 可选 NVTX 标记；
- 单请求异步 SSE benchmark client；
- 精确 token 长度的 synthetic prompt；
- fixed-concurrency、Poisson、scheduled 三种到达模式；
- chat、RAG、mixed、HOL blocking 四种 workload；
- TTFT、TPOT、ITL、E2E 的 P50/P95/P99；
- 请求、输入 token、输出 token 吞吐；
- JSON、CSV、metrics 时间序列输出；
- 多次实验聚合、均值和 sample standard deviation；
- request rate sweep 和误差棒绘图；
- 长 prompt 阻塞 decode 的 HOL timeline 图。

Phase 2 还发现并修复了一个真实 Prefix Cache 边界问题：完整 prompt 全部命中缓存时，原实现会向 FlashAttention 提交零长度 query，导致 CUDA `invalid configuration argument`。当前实现会强制重新计算最后一个 prompt block。

当前工具链已经可以作为 Phase 3 Chunked Prefill 的基线：使用相同 workload、seed 和硬件，比较优化前后的 ITL、TPOT、TTFT 和吞吐。

## 2. Git 提交

| Commit | 内容 |
|---|---|
| `ab87063` | 记录请求级和逐 token 服务端时间线 |
| `9ad2f40` | 增加 Scheduler、KV Cache、GPU 与 NVTX 指标 |
| `e131b74` | 增加异步 client、fixed-concurrency 和 Poisson workload |
| `2b29b24` | 输出延迟百分位、吞吐、JSON、CSV 和 metrics 时间序列 |
| `b1c4485` | 增加 sweep、绘图、HOL workload，并修复全 Prefix Cache 命中崩溃 |

总结时仓库状态为 clean：

```text
## develop
```

实验结果位于 `benchmarks/results/serving/`。该目录已经加入 `.gitignore`，结果保留在本地但不再进入普通 Git 提交。

## 3. 总体数据流

```text
benchmark_serving.py
    ├── build_workload()
    ├── run_fixed_concurrency()
    ├── run_poisson()
    └── run_scheduled()
             │
             ▼
       client.send_request()
             │ HTTP + SSE
             ▼
       /v1/completions
             │
             ▼
       AsyncLLMEngine
             │
             ▼
       Scheduler + ModelRunner

并行：poll_metrics() → GET /metrics

运行结束：
RequestResult[]
    ├── config.json
    ├── summary.json
    ├── requests.json
    ├── requests.csv
    └── metrics_timeseries.csv

多个运行目录
    → benchmark_sweep.py
    → sweep_summary.json
    → plot_serving.py
```

## 4. 服务端请求时间线

`Sequence` 记录：

```text
arrival_time
admitted_time
first_scheduled_time
first_token_time
token_timestamps
finished_time
```

含义：

- `arrival_time`：请求进入 HTTP 服务；
- `admitted_time`：tokenize 完成并进入 Scheduler；
- `first_scheduled_time`：第一次被 Scheduler 选中；
- `first_token_time`：产生第一个输出 token；
- `token_timestamps`：每个输出 token 的服务端时间；
- `finished_time`：最后一个 token 完成时间。

传播路径：

```text
api_server.completions()
→ AsyncLLMEngine.add_request(arrival_time=...)
→ _SubmitCommand
→ LLMEngine.add_request()
→ Sequence
→ TokenEvent
→ RequestOutput
→ SSE chunk.nanovllm.server_timing
```

## 5. Scheduler、KV Cache 和 GPU 指标

Scheduler 累计计数：

```text
total_requests
completed_requests
total_aborts
total_preemptions
```

当前状态和峰值：

```text
waiting_requests
running_requests
peak_waiting_requests
peak_running_requests
```

KV Cache：

```text
used_kv_blocks
free_kv_blocks
total_kv_blocks
kv_cache_usage
peak_used_kv_blocks
```

Prefix Cache token hit rate：

```text
prefix_cache_hit_rate
    = prefix_cache_hit_tokens
      / prefix_cache_prompt_tokens
```

每个请求只统计第一次 allocate，避免 preemption 后重复计数。

GPU：

```text
gpu_memory_allocated_mb
gpu_peak_memory_allocated_mb
```

NVTX 标记：

```text
scheduler.schedule
model.prefill:batch=N
model.decode:batch=N
scheduler.postprocess
```

CLI 使用 `--enable-nvtx` 开启。

## 6. 异步 Serving Client

`benchmarks/serving/client.py` 中的 `RequestResult` 保存：

```text
request_index
input_tokens
requested_output_tokens
success / status_code / error
t_arrival / t_response_headers
token_timestamps / t_finished
output_tokens / request_id / finish_reason
server_timing
```

客户端指标：

```text
TTFT = first token arrival - request arrival
E2E  = request finished - request arrival
TPOT = (last token - first token) / (output_tokens - 1)
ITL  = adjacent token arrival gaps
```

TPOT 仅在输出 token 数大于 1 时定义。客户端按有效 SSE choices chunk 计数，即使 token 解码为空字符串也不会漏计。

本机存在 HTTP proxy，因此 client 使用：

```python
httpx.AsyncClient(trust_env=False)
```

避免本地 `127.0.0.1` 请求被代理成 `502 Bad Gateway`。

## 7. Workload 和到达模式

HTTP API 支持：

```python
prompt: str | list[int]
```

字符串由 tokenizer 编码，token ID 列表直接进入引擎，从而精确控制 synthetic prompt 长度。

`RequestSpec`：

```python
@dataclass(frozen=True)
class RequestSpec:
    request_index: int
    prompt: str | list[int]
    input_tokens: int
    output_tokens: int
    scheduled_offset: float = 0.0
```

Workload：

```text
chat:  input=128~512,   output=128~256
rag:   input=1024~1792, output=32~128
mixed: 80% chat, 20% rag

hol_blocking:
    A: input=128,  output=512, t=0.0s
    B: input=1792, output=32,  t=0.5s
```

随机性使用 `random.Random(seed)`。相同 seed 可复现请求长度、prompt token IDs、output length 和 Poisson arrival schedule。

到达模式：

- `fixed-concurrency`：closed-loop，一个请求完成后 worker 才提交下一个；
- `poisson`：open-loop，间隔由 `rng.expovariate(request_rate)` 生成；
- `scheduled`：按 `scheduled_offset` 到达，用于 HOL。

## 8. 百分位和吞吐

以下指标输出 `count/mean/p50/p95/p99/max`：

```text
TTFT
TPOT
E2E
all_token_itl
per_request_mean_itl
```

`all_token_itl` 合并全部 token gap，长输出请求权重更高；`per_request_mean_itl` 先求每个请求的平均 ITL，使每个请求权重相同。

时间边界：

```text
benchmark_start = min(t_arrival)
benchmark_end   = max(t_finished)
duration        = benchmark_end - benchmark_start
```

吞吐：

```text
request_throughput = successful_requests / duration
input_throughput   = successful_input_tokens / duration
output_throughput  = successful_output_tokens / duration
success_rate       = successful_requests / total_requests
```

## 9. 输出文件

```text
benchmarks/results/serving/
└── YYYYMMDD-HHMMSS-mode/
    ├── config.json
    ├── summary.json
    ├── requests.json
    ├── requests.csv
    └── metrics_timeseries.csv
```

- `config.json`：Git、环境、模型、GPU、mode、workload、seed、rate/concurrency、长度范围、服务端参数；
- `summary.json`：延迟分布、成功率和吞吐；
- `requests.json`：完整 token timestamps、ITL、offset、server timing；
- `requests.csv`：每个请求一行，只保存适合分析的标量；
- `metrics_timeseries.csv`：后台 `/metrics` 采样。

## 10. 重复实验与参数扫描

`benchmark_sweep.py` 扫描已有运行目录，不重复发送请求。它按 model、mode、workload、num_requests、seed、request_rate 过滤，然后聚合：

```text
ttft_p99_ms
tpot_p99_ms
e2e_p99_ms
output_throughput
request_throughput
waiting_requests_p95
waiting_requests_max
```

run-level 聚合使用 `statistics.mean` 和 `statistics.stdev`。只有一个 run 时 sample standard deviation 为 `null`。

当前本地已有 1、2、4、8 req/s 的一次快速扫描：

```text
benchmarks/results/serving/sweep-20261006-191832/sweep_summary.json
```

当前 `num_runs=1`，用于验证扫描和绘图链路；需要正式误差棒报告时，应对同一配置补足三次。

## 11. 绘图与 HOL 基线

当前已生成：

```text
benchmarks/results/serving/plots/
├── request_rate_vs_ttft.png
├── request_rate_vs_tpot.png
├── request_rate_vs_throughput.png
├── request_rate_vs_queue_length.png
└── hol_blocking_timeline.png
```

有效 HOL run：

```text
benchmarks/results/serving/20261006-194604-scheduled-hol-blocking/
```

结果：

```text
Request A output tokens: 512
Request B output tokens: 32
Success rate:            100%
Request A max ITL:       508.37 ms
```

长 prompt B 到达后，A 的 decode 出现明显 ITL spike。这是 Phase 3 Chunked Prefill 的直接 baseline。

Benchmark 默认 `ignore_eos=True`，保证 synthetic output length 精确；HTTP API 默认 `ignore_eos=False`，保持正常服务语义。

## 12. 关键问题与修复

### 12.1 Python 编码

编辑器曾把中文 `.py` 保存成 GBK，引发 UTF-8 SyntaxError。当前 Python 注释/docstring 已改成 ASCII 英文，并通过 `.editorconfig` 和 VS Code setting 强制 UTF-8。

### 12.2 实验结果误提交

使用 `git rm -r --cached benchmarks/results/serving/` 保留本地结果，并把目录加入 `.gitignore`。

### 12.3 Prefix Cache 全命中崩溃

触发条件：prompt 恰好由完整 KV block 构成，相同 prompt 再次运行，所有 block 命中。

原行为：

```text
num_cached_tokens == num_prompt_tokens
seqlen_q == 0
FlashAttention invalid configuration argument
```

修复：最后一个 prompt block 强制重新计算，维持：

```text
num_cached_tokens < num_prompt_tokens
prefill query length > 0
```

新增 `test_full_prompt_cache_hit_recomputes_last_block`。同一服务中连续两次运行相同 HOL 均成功。

## 13. 验证状态

在没有 API server 占用 NCCL 端口时：

```text
20 passed in 20.78s
```

ModelRunner 当前固定使用 `tcp://localhost:2333`。若服务端仍运行，GPU pytest 会因 `EADDRINUSE` 无法创建第二个引擎；应先停止 API server，再执行完整测试。

验收：

- [x] 异步 benchmark client；
- [x] fixed-concurrency；
- [x] Poisson arrival；
- [x] request rate；
- [x] 随机长度和预定义 workload；
- [x] 完整请求时间线；
- [x] TTFT/TPOT/ITL/E2E P50/P95/P99；
- [x] JSON/CSV；
- [x] request rate 图；
- [x] NVTX；
- [x] Scheduler/KV/Prefix/GPU 指标；
- [x] HOL baseline；
- [x] 多 run 聚合与标准差代码；
- [ ] 当前保存的 rate sweep 每组只有一次，正式三次重复数据尚未补齐。

最后一项是实验样本量，不阻塞 Phase 3 开发。

## 14. 常用命令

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

## 15. Phase 3 入口

下一阶段是 Chunked Prefill。建议顺序：

1. 在 `Sequence` 增加 `num_computed_tokens`；
2. 将 Scheduler 输出从 `(seqs, is_prefill)` 重构为 token-level work；
3. 每轮优先调度 decode；
4. 用剩余 token budget 调度 prefill chunk；
5. MVP 先在 admission 时预留完整 prompt KV block；
6. 改造 `prepare_prefill()` 只构造当前 chunk；
7. 最后一个 chunk 完成后才采样首 token；
8. 覆盖 chunk size、KV block、Prefix Cache 和 abort 边界；
9. 用本阶段同一 HOL workload 对比 P99/max ITL。

详细计划见：

```text
/home/zhouziye/learn-nanoVllm/CHUNKED_PREFILL_SLO_PLAN.md
```
