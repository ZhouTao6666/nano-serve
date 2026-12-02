# NanoServe：基于 nano-vLLM 的在线推理服务与 Chunked Prefill 优化

基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 的学习与实验项目：补充在线推理服务、Serving Benchmark，并探索长 Prompt 对在线 Decode 的阻塞问题。保留上游 MIT 许可；不是生产级服务承诺。

## 实现内容

- 在线服务：基于 FastAPI 的 `/v1/completions`，支持 SSE 流式输出、请求取消、健康检查与指标采集。
- Chunked Prefill：按 Token Budget 调度，维护跨 Step 的计算进度；当前混合执行版本将 Decode 和 Prefill 分片放入同一 Batch，按实际计算进度增量分配 KV blocks。
- 执行路径：混合 Batch 使用 eager；纯 Decode 保留 CUDA Graph。不是对任意动态混合 Batch 捕获 Graph。
- 性能评估：支持固定并发、泊松到达、定时请求和 ShareGPT 冻结请求清单，记录 TTFT、TPOT、ITL、E2E、吞吐及运行指标。

## 精选实验结果

RTX 3060 Laptop 6 GB、Qwen3-0.6B、ShareGPT 512 请求、并发 16、Chunk Size 512，双方均预热。相对于同一代码中关闭 Chunked Prefill：

| 上下文上限 | 输出吞吐提升 | 平均 TPOT 降低 | TTFT p50 降低 | ITL p99 降低 |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 7.5% | 7.2% | 6.3% | 35.2% |
| 4096 | 6.1% | 6.0% | 2.7% | 29.3% |
| 8192 | 14.1% | 11.9% | 17.7% | 34.8% |

以上按提升较高的成对实验精选，不是全部轮次或多轮均值，也不代表所有延迟分位数均改善。完整指标、条件和来源见[实验汇总](docs/experiments/README.md)。

## 快速开始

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

## 文档导航

- [当前实现与版本区别](docs/PROJECT_STATUS.md)
- [跨电脑使用与实验复现](docs/REPRODUCE.md)
- [精选实验：完整指标与可追溯记录](docs/experiments/README.md)
- [历史计划、阶段总结与会话交接](docs/history/README.md)

模型、ShareGPT 原始数据和大体积请求时间线不随仓库分发。数据需自行获取并遵守其使用条件。

## 致谢

底层模型执行与缓存机制源自 nano-vLLM。混合 Batch 与增量 KV 分配方案参考了 [NKNaN/nano-vllm-chunked-prefill](https://github.com/NKNaN/nano-vllm-chunked-prefill)，结合本项目在线服务与测试框架实现。上游原始介绍保存在[历史 README](docs/history/README-upstream.md)。
