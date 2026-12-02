# 跨电脑使用与实验复现

## 1. 获取项目

```bash
git clone https://github.com/ZhouTao6666/nano-serve.git
cd nano-serve
```

只阅读代码和文档无需 GPU。实际运行需要 CUDA 环境，以及自行准备 Qwen3-0.6B 权重和 ShareGPT 数据。安装方法见[首页](../README.md)。包名和 Python 导入名沿用 nano-vllm / nanovllm。

## 2. 准备冻结请求清单

从仓库根目录执行。输出目录使用一个尚不存在的新目录；不要把原始对话清单提交到 Git。

```bash
python -m benchmarks.serving.prepare_sharegpt \
  --dataset /path/to/ShareGPT_V3_unfiltered_cleaned_split.json \
  --model /path/to/Qwen3-0.6B \
  --output-dir /path/to/sharegpt_manifests \
  --sample-size 512 --seed 0
```

先统计完整长度，再分别生成 `requests_2048_seed0.jsonl`、`requests_4096_seed0.jsonl`、`requests_8192_seed0.jsonl`。长度上限约束输入+参考输出，不截断超长数据。输出的 summary.json 用于核对统计、Tokenizer 与清单哈希。

## 3. 启动开启组

以 4096 为例，在终端 A 执行：

```bash
python -m nanovllm.entrypoints.api_server \
  --model /path/to/Qwen3-0.6B \
  --max-model-len 4096 --max-num-batched-tokens 4096 \
  --max-num-seqs 16 --num-kv-cache-blocks 80 \
  --enable-chunked-prefill --chunked-prefill-version v3 \
  --prefill-chunk-size 512
```

不要加 enforce-eager。确认健康检查返回 ok 后再压测：

```bash
curl --noproxy '*' http://127.0.0.1:8000/health
```

## 4. 先预热，再正式测试

终端 B 从同一仓库执行：

```bash
python -m benchmarks.serving.benchmark_serving \
  --model /path/to/Qwen3-0.6B \
  --url http://127.0.0.1:8000/v1/completions \
  --metrics-url http://127.0.0.1:8000/metrics \
  --mode fixed-concurrency --concurrency 16 \
  --max-model-len 4096 --workload mixed --num-requests 32 \
  --seed 1001 --ignore-eos \
  --output-dir benchmarks/results/serving/manual_on_4096/warmup

python -m benchmarks.serving.benchmark_serving \
  --model /path/to/Qwen3-0.6B \
  --url http://127.0.0.1:8000/v1/completions \
  --metrics-url http://127.0.0.1:8000/metrics \
  --mode fixed-concurrency --concurrency 16 \
  --max-model-len 4096 \
  --request-manifest /path/to/sharegpt_manifests/requests_4096_seed0.jsonl \
  --seed 0 --ignore-eos --metrics-interval 0.1 \
  --output-dir benchmarks/results/serving/manual_on_4096/formal \
  --server-args "--max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 16 --num-kv-cache-blocks 80 --enable-chunked-prefill --chunked-prefill-version v3 --prefill-chunk-size 512"
```

注意：benchmark 的 server-args 只是记录元数据，不会启动或修改服务。实际参数取决于终端 A。

## 5. 关闭组与其他上下文

终端 A 用 Ctrl-C 正常停止开启组，重新启动同一个服务命令，但删除 enable-chunked-prefill、chunked-prefill-version 和 prefill-chunk-size 三项。重复步骤 4 的预热和正式测试，输出目录改为 manual_off_4096，并同步修改 server-args 记录。不能只改 benchmark 的 server-args。

2048/8192 组：同时替换服务端与客户端 max-model-len、服务端 max-num-batched-tokens、清单文件名、输出目录和记录参数。每个上下文内部 off/on 使用同一清单，不把不同上下文交叉比较。更换硬件后先检查 KV 容量与显存，不盲目提高并发。

需要复现采样显存时，可在单独终端于正式测试前启动，并在正式测试后停止：

```bash
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,clocks.sm,power.draw --format=csv -lms 200
```

仅选择目标 GPU 和正式测试窗口计算峰值；不要把此值与 /metrics 中 PyTorch 累积峰值混为一谈。

仓库的 compare_v3.py 是原开发机实验编排脚本，含本机路径；异机运行优先使用以上手动步骤，或先审查并适配脚本。旧版本标签可能缺少最新清单/CLI 参数，不能假设当前命令可直接用于所有旧检查点。

## 6. 验证

```bash
pip install pytest pytest-asyncio
python -m pytest tests -m "not integration" -q
```

GPU 集成测试需要模型、CUDA 与相应依赖。性能比较至少同时查看成功率、实际输出工作量、吞吐、TTFT/TPOT/ITL/E2E 分位数和显存。精选汇总只描述已选轮次；重新验证时建议交替顺序重复多次。
