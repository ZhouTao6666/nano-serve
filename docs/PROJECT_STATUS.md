# 当前实现与版本区别

本页描述当前代码；历史计划的勾选状态和下一步建议不作为当前状态。

| 版本 | 调度与执行 | Prompt KV 分配 |
| --- | --- | --- |
| off | Prefill 优先，Step 级 Prefill/Decode 互斥 | 为整个 Prompt 分配 |
| v1 | 分片 Prefill，Prefill/Decode 分开执行 | 为整个 Prompt 预留 |
| v2 | Step 内 Decode 优先，先执行 Graph Decode，再执行 eager Prefill 分片 | 为整个 Prompt 预留 |
| v3 | Token Budget 下优先纳入 Decode，再纳入 Prefill 分片，组成混合 Batch | 随计算进度增量分配 |

v3 混合 Batch 走 eager，纯 Decode Batch 仍可使用 CUDA Graph。增量分配指预分配 KV 池中 blocks 的逻辑归属，不是每个分片进行 GPU 内存申请。

## 关键代码

- [mixed_scheduler.py](../nanovllm/engine/mixed_scheduler.py)：混合调度、Token Budget 与准入。
- [scheduler.py](../nanovllm/engine/scheduler.py)：原始与早期分片调度路径。
- [block_manager.py](../nanovllm/engine/block_manager.py)：KV block 分配、回收及前缀缓存。
- [sequence.py](../nanovllm/engine/sequence.py)：序列状态与已计算 Token 进度。
- [model_runner.py](../nanovllm/engine/model_runner.py)：输入与 Attention 元数据、混合执行和 Graph 路径。
- [llm_engine.py](../nanovllm/engine/llm_engine.py)：执行调度计划，提交计算进度与采样结果。
- [async_llm_engine.py](../nanovllm/engine/async_llm_engine.py)：后台引擎线程及请求输出队列。
- [api_server.py](../nanovllm/entrypoints/api_server.py)：在线请求与 SSE 输出。
- [benchmark_serving.py](../benchmarks/serving/benchmark_serving.py)：客户端压力测试。

分片未结束时不能把中间分片当作完整 Prompt 采样；已计算 Token 数与序列总长度必须分开维护。前缀缓存只能发布实际计算完成的完整块。取消和抢占时需要回收块并同步序列状态。

## 版本定位

- v1 检查点：`b4c628c`，标签 `chunked-prefill-v1`。
- v2 检查点：`ca4033b`，标签 `chunked-prefill-v2-graph-decode`。
- v3 实现：`cfd30f5`；跨 worktree benchmark 支持：`69121c4`。

当前 API 可选 v2/v3；v1 不是当前命令行的版本选项。旧检查点不保证具备最新 benchmark 的全部参数。

## 边界

这是单机在线推理与调度优化实验，不包含生产级鉴权、集群路由或完整 SLO 调度保障。SLO-aware 调度、老化公平性等总体计划中的后续方向，不应表述为已经实现。

性能结论来自固定输出长度的 Serving 实验，不评价模型回答质量；阶段性测试记录不替代目标机器上的重新验证。
