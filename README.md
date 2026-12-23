# NanoServe

基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 的轻量级在线推理服务，支持稠密 Qwen3 与 Qwen3-MoE。项目覆盖异步服务、请求调度、Triton 专家计算和可复现的在线压测。

## 在线推理与执行路径

- FastAPI 提供 OpenAI 兼容的 `/v1/completions`、SSE 流式输出、请求取消、`/health` 与 `/metrics`。
- [V3 调度器](nanovllm/engine/mixed_scheduler.py) 优先安排 Decode，再按剩余 token 预算和分块上限处理 Prefill。KV 块随计算进度分配，完整计算的块可供前缀复用。
- [模型执行器](nanovllm/engine/model_runner.py) 将混合批次提交给变长 Attention，纯 Decode 批次可重放 CUDA/HIP Graph。
- [Qwen3-MoE](nanovllm/models/qwen3_moe.py) 支持专家张量并行与可选的单机专家并行。[Triton Grouped GEMM](nanovllm/layers/grouped_moe.py) 按路由索引读取 token，在 Down 投影写回前乘路由权重，两次投影共用设备端分组调度表。

## Qwen3-30B-A3B 在线服务消融

两张 64 GB BW1000 DCU，BF16，TP=2。五组复用同一批 512 条 ShareGPT 请求，并发 64，最大上下文 2048 token，共输出 133,300 token。端到端输出吞吐从 **26.93 增至 595.24 token/s**，达到本项目逐专家基线的 **22.10 倍**。

| 版本 | 本步改动 | 输出 token/s | 平均 TTFT (ms) | 平均 TPOT (ms) | ITL p99 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| A | 逐专家执行 | 26.93 | 3203.38 | 2184.41 | 4606.29 |
| A1 | Triton 分组投影，CPU 构建调度表 | 204.10 | 577.54 | 264.70 | 646.41 |
| B | DCU 构建调度表 | 236.06 | 538.52 | 229.46 | 562.23 |
| D-TP2 | 分块预填充与混合调度 | 264.75 | 554.74 | 199.43 | 276.02 |
| E-TP2 | 纯 Decode 图重放 | **595.24** | **476.06** | **98.20** | **269.85** |

每组运行一次，部分组使用不同节点。分块调度使 ITL p99 降低 50.9%，平均 TTFT 增加 3.0%。[配置与复现步骤](docs/experiments/moe.md) · [完整汇总 CSV](docs/experiments/moe_tp2.csv)

## 稠密 Qwen3 的 Chunked Prefill 对照

RTX 3060 Laptop 6 GB、Qwen3-0.6B、ShareGPT 512 请求、并发 16、Chunk Size 512，双方均预热。相对于同一代码中关闭 Chunked Prefill：

| 上下文上限 | 输出吞吐提升 | 平均 TPOT 降低 | TTFT p50 降低 | ITL p99 降低 |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 7.5% | 7.2% | 6.3% | 35.2% |
| 4096 | 6.1% | 6.0% | 2.7% | 29.3% |
| 8192 | 14.1% | 11.9% | 17.7% | 34.8% |

以上按提升较高的成对实验精选，不是全部轮次或多轮均值，也不代表所有延迟分位数均改善。完整指标、条件和来源见[实验汇总](docs/experiments/README.md)。

## 快速开始

海光 BW1000 的容器、Slurm 及两卡 MoE 启动命令见 [DCU 部署指南](docs/DCU_SETUP.md)。以下示例在 NVIDIA CUDA 环境启动稠密模型。

需要兼容的 NVIDIA GPU、CUDA、PyTorch 与 Flash Attention 环境。已有环境验证记录为 Python 3.11、PyTorch 2.5.1+cu124、Flash Attention 2.7.0.post2；安装 Flash Attention 可能需要编译工具链。

```bash
git clone https://github.com/ZhouTao6666/nano-serve.git
cd nano-serve
pip install -e '.[serving]'

python -m nanovllm.entrypoints.api_server \
  --model /path/to/Qwen3-0.6B \
  --max-model-len 4096 --max-num-batched-tokens 4096 \
  --max-num-seqs 16 --num-kv-cache-blocks 80 \
  --enable-chunked-prefill --chunked-prefill-version v3 \
  --prefill-chunk-size 512
```

必须显式指定 `--chunked-prefill-version v3` 才启用混合执行版本（当前默认版本为 v2）。80 个 KV blocks 是本项目实验配置，不是适用于所有显卡的推荐值。

另一个终端请求：

```bash
curl --noproxy '*' -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain CUDA Graph briefly.","max_tokens":64,"temperature":0,"stream":true}'
```

## 压测与文档

[Serving Benchmark](benchmarks/serving/benchmark_serving.py) 支持固定并发、泊松到达、定时请求及冻结清单，记录逐 token 时间线、TTFT、TPOT、ITL、E2E 和吞吐。

- [MoE 五组消融与复现](docs/experiments/moe.md)
- [Graph 与专家并行](docs/MOE_GRAPH_EP.md)

- [当前实现与版本区别](docs/PROJECT_STATUS.md)
- [跨电脑使用与实验复现](docs/REPRODUCE.md)
- [精选实验：完整指标与可追溯记录](docs/experiments/README.md)
- [历史计划、阶段总结与会话交接](docs/history/README.md)

模型、ShareGPT 原始数据和大体积请求时间线不随仓库分发。数据需自行获取并遵守其使用条件。

## 许可与致谢

本项目保留上游 [MIT 许可](LICENSE)。

底层模型执行与缓存机制源自 nano-vLLM。混合 Batch 与增量 KV 分配方案参考了 [NKNaN/nano-vllm-chunked-prefill](https://github.com/NKNaN/nano-vllm-chunked-prefill)，结合本项目在线服务与测试框架实现。上游原始介绍保存在[历史 README](docs/history/README-upstream.md)。
