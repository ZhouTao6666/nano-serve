# Decode-first Chunked Prefill v2：实现与实验记录

## 版本与实现

- 旧实现保存在 `feature/chunked-prefill` / `chunked-prefill-v1`（`b4c628c`）。
- 新实现位于 `feature/chunked-prefill-graph-decode`。旧版本已有混合调度的基础；v2 的关键增量是把在线 step 真正分成两个执行阶段：先调度并用 CUDA Graph 执行 decode、发送 token 和释放已完成请求的 KV，再按剩余 token budget 调度 eager prefill。跨 step 保存已计算的 prompt KV；抢占后只重放尚需重建的 KV，不重复输出 token。
- 修正了抢占重放时的 token 序列传输、prefix-cache 最后重放 block、已预留 decode block 的边界处理，并限制 chunked 模式的驻留请求数。增加固定 KV block 数与最大序列数的服务端参数，用于公平对照。
- CUDA Graph decode 的条件是**不传** `--enforce-eager`，且 decode batch 不超过 512。以下实验均不传该参数；prefill 一直走 eager。

## 实验条件

单卡 NVIDIA RTX 3060 Laptop 6 GiB；Qwen3-0.6B；`max_model_len=2048`、`max_num_batched_tokens=4096`、`max_num_seqs=64`、`num_kv_cache_blocks=80`、`gpu_memory_utilization=0.8`。两边均有相同的 80 个 KV blocks；开启组 `prefill_chunk_size=1024`。客户端使用 256 个连接/任务；**这不等于同时有 256 条 GPU decode**，服务端受 64 条驻留序列和 KV 容量约束。请求使用 greedy、`ignore_eos=True`，同一种子下逐请求的输入/输出长度相同。

显存数据由 `nvidia-smi` 每 100 ms 采样，包含模型、KV、Graph 和进程其他占用；短于采样间隔的瞬时峰值可能遗漏。以下时延单位均为 ms，吞吐单位见各行。

## 256 同时提交：满载压力实验，seed=2

两边均成功 256/256，输入 130,623、输出 43,945 tokens。第一轮的原始结果：[关闭](../results/serving/v2_final/20261028-092219-fixed-concurrency-256/summary.json)、[开启](../results/serving/v2_final/20261028-092347-fixed-concurrency-256/summary.json)。

| 指标 | 关闭 | 开启，chunk=1024 |
| --- | ---: | ---: |
| 总耗时 s | 40.388 | 40.194 |
| 请求吞吐 req/s | 6.338 | 6.369 |
| 输入吞吐 tok/s | 3234.19 | 3249.85 |
| 输出吞吐 tok/s | 1088.07 | 1093.34 |
| TTFT 均值 / p50 / p95 / p99 / max | 17606.8 / 16908.9 / 34797.4 / 37269.4 / 37482.4 | 17868.0 / 18298.4 / 34451.5 / 36494.1 / 37105.2 |
| TPOT 均值 / p50 / p95 / p99 / max | 27.91 / 27.88 / 32.50 / 41.59 / 50.43 | 27.54 / 28.18 / 31.80 / 34.11 / 37.12 |
| E2E 均值 / p50 / p95 / p99 / max | 22311.8 / 21996.5 / 38961.5 / 39885.3 / 40320.0 | 22548.9 / 22573.7 / 38809.0 / 39640.6 / 40075.5 |
| 全 token ITL 均值 / p50 / p95 / p99 / max | 27.55 / 20.18 / 72.81 / 131.69 / 1270.16 | 27.41 / 20.17 / 74.80 / 103.63 / 584.00 |
| 每请求最坏 ITL p95 / p99 | 788.7 / 1016.9 | 279.6 / 497.8 |
| 曾有 ITL >500 ms 的请求 | 25/256 | 3/256 |
| 曾有 ITL >1000 ms 的请求 | 6/256 | 0/256 |
| GPU 设备显存采样峰值 MiB | 3942 | 3944 |
| PyTorch allocated 峰值 MiB | 3525.348 | 3525.349 |

这轮 decode 长尾明显改善，但 TTFT/E2E 中位数变差、吞吐只差 0.5%，不能称为可靠的吞吐提升。显存相差 2 MiB，属于采样噪声量级。

定向 HOL 负载（1 条长 decode、1 条长 prefill，以及 254 条短请求）中，A 的最大 token 间隔由 1301.7 降至 321.6 ms；另一次关闭/开启测量约为 1197/269 ms。这验证了预期机制，但该人工负载不能代替一般在线性能结论。

**复测不能省略：**同 seed/config 的第二轮，[关闭](../results/serving/v2_final/20261028-092602-fixed-concurrency-256/summary.json)输出吞吐 1127.55 tok/s、每请求最坏 ITL p95 541.5 ms；[开启](../results/serving/v2_final/20261028-092908-fixed-concurrency-256/summary.json)为 1050.14 tok/s、1059.8 ms。开启组有约 33 条正在 decode 的请求同步停顿约 1.06 s，使 `>500 ms` 请求数从 14 变为 42。服务端指标也出现 1.08 s 空窗；现有记录不能确定是抢占重放、CUDA/编译开销还是引擎线程的其他停顿。因此满载下**吞吐与请求级最坏卡顿的收益不稳定**，不应只引用第一轮。

## 持续到达：Poisson 5 req/s，256 个请求

这更接近“新 prefill 到达正在 decode 的请求”场景。`--concurrency 256` 在 Poisson 模式只用于扩大客户端连接池，不代表同时到达 256 条。两组按相同种子生成相同请求与到达计划；seed 2 总输入/输出分别为 130,623/43,945，seed 3 为 132,025/44,268，均 256/256 成功。

| 指标 | seed 2 关闭 | seed 2 开启 | seed 3 关闭 | seed 3 开启 |
| --- | ---: | ---: | ---: | ---: |
| 总耗时 s | 55.831 | 55.776 | 55.272 | 55.194 |
| 输出吞吐 tok/s | 787.11 | 787.89 | 800.91 | 802.04 |
| TTFT 均值 / p50 / p95 / p99 | 134.63 / 61.89 / 514.78 / 1333.15 | 134.38 / 67.54 / 274.86 / 1345.54 | 108.86 / 62.56 / 165.95 / 1325.73 | 98.08 / 73.06 / 194.87 / 382.88 |
| TPOT 均值 / p95 / p99 | 18.49 / 27.97 / 28.94 | 16.94 / 24.83 / 26.13 | 18.46 / 23.07 / 25.30 | 17.70 / 22.81 / 25.02 |
| E2E 均值 / p50 / p95 / p99 | 3290.32 / 3183.53 / 5925.35 / 6622.36 | 3017.10 / 2977.27 / 5250.55 / 5751.33 | 3243.29 / 3198.88 / 5077.63 / 5659.44 | 3108.47 / 3055.13 / 4863.35 / 5328.64 |
| 全 token ITL p95 / p99 / max | 55.82 / 122.48 / 406.96 | 52.20 / 73.09 / 232.04 | 53.06 / 117.84 / 666.72 | 53.12 / 76.64 / 182.85 |
| 每请求最坏 ITL p95 / p99 | 247.3 / 255.6 | 124.8 / 160.8 | 249.8 / 423.8 | 117.5 / 118.5 |
| 曾有 ITL >200 ms 的请求 | 56/256 | 1/256 | 83/256 | 0/256 |

在线实验中，E2E p95 在两个种子分别降低 11.4% 和 4.2%，每请求最坏 ITL p95 分别降低 49.5% 和 53.0%。吞吐约等于输入速率所决定的工作量，不能据此推断容量增加。TTFT 的各分位数也并非全部改善。原始结果：[seed 2 关闭](../results/serving/v2_final/20261028-093147-poisson-5rps/summary.json)、[seed 2 开启](../results/serving/v2_final/20261028-093812-poisson-5rps/summary.json)、[seed 3 关闭](../results/serving/v2_final/20261028-094109-poisson-5rps/summary.json)、[seed 3 开启](../results/serving/v2_final/20261028-093928-poisson-5rps/summary.json)。seed 3 特意以开启→关闭的顺序执行。结果目录目前是本地、被 Git 忽略的实验产物。

## 正确性与限制

- `python -m pytest -q`：61 passed，1 个第三方 deprecation warning。
- CUDA Graph 开启的单请求 GPU 回归测试中，固定的 361-token prompt 生成 219 token，关闭与开启模式的 token IDs 完全一致；抢占重放 GPU 测试也通过。
- 高并发下，不同模式的输出 token IDs 不保证逐项相同：满载 seed 2 两边有 99/256 条不同；但关闭模式自己重复运行也有 98/256 条不同。BF16 下的动态批形状/调度顺序是合理解释，**并未由此证明所有差异都是数值误差**。两边请求成功率、输入/输出长度相同。Poisson seed 2/3 跨模式分别有 58/256、79/256 条 token 序列不同。
- 满载第二轮的一次同步约 1 s 停顿尚未精确归因。若要把满载尾延迟作为严格 SLO，下一步需记录每个 microbatch 的 token 数、抢占/重放状态，以及 GPU 同步后的执行时长；不能只用总体 ITL p99，因为少量同步长停顿会被大量正常 token 间隔稀释。

## 复现实验

在 `nano-vllm` 虚拟环境和仓库根目录运行。分别启动服务端并等待 `/health` 就绪，关闭进程后再切换模式；不要加 `--enforce-eager`。

```bash
python -m nanovllm.entrypoints.api_server \
  --model /home/zhouziye/huggingface/Qwen3-0.6B \
  --gpu-memory-utilization 0.8 --max-model-len 2048 \
  --max-num-batched-tokens 4096 --max-num-seqs 64 \
  --num-kv-cache-blocks 80

# 开启版在同一命令末尾附加：
# --enable-chunked-prefill --prefill-chunk-size 1024
```

在另一终端运行任一种负载：

```bash
python -m benchmarks.serving.benchmark_serving \
  --mode fixed-concurrency --workload mixed \
  --model /home/zhouziye/huggingface/Qwen3-0.6B \
  --num-requests 256 --concurrency 256 --max-model-len 2048 \
  --seed 2 --ignore-eos --metrics-interval 0.05

python -m benchmarks.serving.benchmark_serving \
  --mode poisson --workload mixed \
  --model /home/zhouziye/huggingface/Qwen3-0.6B \
  --num-requests 256 --concurrency 256 --request-rate 5 \
  --max-model-len 2048 --seed 2 --ignore-eos \
  --metrics-interval 0.05
```

测设备显存时，先在第三个终端运行 `python -m benchmarks.serving.gpu_memory_sampler --output <唯一文件名>.csv --interval-ms 100`，然后启动服务/基准，结束后按 Ctrl+C 生成相邻的 summary JSON。
