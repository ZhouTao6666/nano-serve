# Qwen3-30B-A3B 双卡在线推理消融

[完整指标](moe_tp2.csv)来自两张 BW1000 DCU 上的五次独立服务运行。每组运行一次，部分组使用不同节点。每组 512 条请求全部成功，输入共 70,610 token，输出共 133,300 token。吞吐为输出 token 总数除以正式压测墙钟时间，包含排队、预填充、解码与流式传输。CSV 中 duration_s 单位为秒，延迟为毫秒。ITL p99 按所有相邻输出 token 的时间间隔统计。

## 冻结工作负载

在已配置好的 Python 环境、仓库根目录执行。DCU 环境见[容器指南](../DCU_SETUP.md)。模型和数据均由使用者提供。为复用先前的稠密模型实验，原始清单使用 Qwen3-32B 的 tokenizer 和 Transformers 4.57.6 生成。服务端加载 Qwen3-30B-A3B 的 BF16 权重。

```bash
export MODEL=/path/to/Qwen3-30B-A3B
export DATASET=/path/to/ShareGPT_V3_unfiltered_cleaned_split.json
export TOKENIZER=/path/to/Qwen3-32B
export RUN=benchmarks/results/serving/moe_tp2
python -m benchmarks.serving.prepare_sharegpt \
  --dataset "$DATASET" --model "$TOKENIZER" --sample-size 512 --seed 0 \
  --output-dir "$RUN/manifests"
sha256sum "$RUN/manifests/requests_2048_seed0.jsonl"
python - <<'PY'
import json
import os
from pathlib import Path

with (Path(os.environ["RUN"]) / "warmup.jsonl").open("w") as out:
    for i in range(64):
        row = dict(request_index=i, prompt=[1000 + i] * 32, input_tokens=32, output_tokens=8)
        print(json.dumps(row), file=out)
PY
```

原始数据 SHA-256 为 `35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`。2048 请求清单 SHA-256 为 `040ac49349eda8dd46d203c8821a9d0b68bae043d71ac67388bf7226c3944346`。2048 限制每条请求的输入与目标输出长度之和。

## 启动服务

两个终端在同一计算节点运行，共享上述环境变量。每组重新启动服务，在两个终端分别设置相同的 GROUP。A 使用逐专家实现，A1 在 CPU 上构建分组调度表，B 将调度表构建移到 DCU。D-TP2 开启混合调度，E-TP2 再开启纯解码图重放。各组均使用 TP=2，专家并行关闭。

```bash
export GROUP=E-TP2
case "$GROUP" in
  A) args=(--moe-backend eager --enforce-eager) ;;
  A1) args=(--moe-backend fused-host --enforce-eager) ;;
  B) args=(--moe-backend fused --enforce-eager) ;;
  D-TP2) args=(--moe-backend fused --enable-chunked-prefill --enforce-eager) ;;
  E-TP2) args=(--moe-backend fused --enable-chunked-prefill) ;;
  *) exit 1 ;;
esac
python -m nanovllm.entrypoints.api_server \
  --model "$MODEL" --host 127.0.0.1 --port 8000 --tensor-parallel-size 2 \
  --max-model-len 2048 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --gpu-memory-utilization 0.8 --num-kv-cache-blocks 256 \
  --chunked-prefill-version v3 --prefill-chunk-size 512 "${args[@]}"
```

## 预热与正式测试

确认服务健康后，在客户端执行以下命令。每条请求使用参考回答的 token 数作为固定生成长度，忽略 EOS。每组保存独立的 summary.json、请求记录和服务端采样。

```bash
export GROUP=E-TP2
curl -fsS http://127.0.0.1:8000/health
bench() {
  python -m benchmarks.serving.benchmark_serving \
    --model "$MODEL" --url http://127.0.0.1:8000/v1/completions \
    --metrics-url http://127.0.0.1:8000/metrics --metrics-interval 0.1 \
    --mode fixed-concurrency --concurrency 64 --max-model-len 2048 \
    --seed 0 --ignore-eos --request-manifest "$1" --output-dir "$RUN/$GROUP/$2"
}
bench "$RUN/warmup.jsonl" warmup
bench "$RUN/manifests/requests_2048_seed0.jsonl" formal
```

## 算子与单层测试

以下测试独立于服务。SwiGLU 和归一化 Top-K 融合仅用于微基准，未计入上表。专家层测试需要真实的分片权重和两个可见设备。EP 与 Graph 对照见[验证记录](../MOE_GRAPH_EP.md)。

```bash
python -m benchmarks.moe.compare_pointwise
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  --module benchmarks.moe.compare_block "$MODEL"
```
