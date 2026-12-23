# 两卡 Qwen3 MoE 的 Graph 与 EP

已实现 Decode Graph 和可选专家并行，Chunked Prefill 使用 V3、chunk 512。当前验证环境为两张 BW1000、BF16、Qwen3-30B-A3B。

在配置好的推理环境中，将 `NANOSERVE_MODEL` 指向 Qwen3-30B-A3B 权重目录。启动时使用以下参数启用 EP 与 Decode Graph。

```bash
python -m nanovllm.entrypoints.api_server \
  --model "$NANOSERVE_MODEL" \
  --tensor-parallel-size 2 --moe-backend fused \
  --enable-expert-parallel --enable-chunked-prefill \
  --chunked-prefill-version v3 --prefill-chunk-size 512
```

Graph 捕获按批次分桶的 Decode 计算，包括融合专家和两卡归约。纯 Decode 批次通过已有入口重放，Prefill 和混合批次直接执行。模型权重、KV 缓存和 Graph 输入缓冲区保持固定地址，输入内容在每次重放前更新。捕获时的 KV 写入槽设置为 -1，使预热与捕获跳过缓存写入。

EP 使用相同的两卡进程组。注意力保持 TP2，因此每层 MoE 输入在两卡上各有一份。卡 0 保存专家 0–63，卡 1 保存专家 64–127，每个专家保存完整中间维度。各卡在 DCU 上筛出本地专家任务，计算后通过一次 all-reduce 合并输出。本地任务为空时输出零。专家权重总量与 TP2 相同。

该实现覆盖单机、相同 TP/EP 进程组、复制 token 输入的场景。独立 DP 请求分片和跨节点专家分发需要补充进程组、token dispatch/combine 通信以及容量管理。

## 单层与服务验证

- 22 项配置和调度测试通过。
- 单层真实权重测试覆盖 1、7、16、64 个 token，TP 和 EP 的 Graph 各重放 5 次并更换输入，与各自直接执行结果一致。
- 本地专家收到全部任务，以及全部任务属于远端专家的边界情况通过。
- EP 与 TP 单层输出的相对 L2 差异为约 0.51%–0.56%，两种权重分片和 BF16 归约次序不同。
- EP 与 Graph 整模型服务捕获了 1/2/4/8 批次。3 个并发请求均正常结束且答案正确，其中一个输入为 860 token，覆盖多次 chunk 512 的 Prefill，结束后 KV 块全部释放。

单层事件计时，每项连续执行 20 次取平均，包含专家层归约。两个后端在同一两卡作业中交替测试。这里只用于评估 Graph/EP。

| 专家布局 | token 数 | 直接执行 ms | Graph ms |
| --- | ---: | ---: | ---: |
| TP2 | 1 | 1.079 | 0.233 |
| EP2 | 1 | 1.204 | 0.287 |
| TP2 | 7 | 1.083 | 0.465 |
| EP2 | 7 | 1.203 | 0.540 |
| TP2 | 16 | 1.080 | 0.745 |
| EP2 | 16 | 1.215 | 0.795 |
| TP2 | 64 | 1.187 | 1.100 |
| EP2 | 64 | 1.259 | 1.037 |

Graph 在小批次下收益明显。EP 的收益随批次变化，当前单层结果尚不足以确定整模型的最优专家布局。服务验证采用正确性请求，TP2 整模型吞吐见[在线服务消融](experiments/moe.md)。

可以在两卡 Slurm 分配内重复运行单层验证。

```bash
scripts/dcu/container.sh python -m torch.distributed.run \
  --standalone --nproc-per-node=2 benchmarks/moe/compare_graph_ep.py \
  "$NANOSERVE_MODEL" \
  --output-dir .dcu/moe-graph-ep/recheck
```

Graph 的静态形状、固定地址和主机同步限制见 [PyTorch 文档](https://docs.pytorch.org/docs/stable/notes/cuda.html)。EP 部署和 TP/EP 布局背景见 [vLLM 文档](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/)。
