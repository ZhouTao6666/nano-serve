# Nano-vLLM Phase 1 实施总结

> 核对日期：2026-10-05  
> 项目：`/home/zhouziye/learn-nanoVllm/nano-vllm`  
> 分支：`develop`  
> 当前提交：`416f0cd feat: expose OpenAI-compatible completion endpoint`

## 1. 阶段结论

Phase 1 的在线推理 MVP 已经完成。项目在保留原有离线 `LLM.generate()` 的基础上，增加了常驻后台引擎、动态请求提交、逐 token 输出、请求级输出队列、请求取消、SSE 流式接口、健康检查和基础运行指标。

当前实现已经验证：

- 离线 `LLM.generate()` 接口继续可用；
- 在线请求通过后台线程串行访问 Scheduler 和 ModelRunner；
- 每个请求拥有独立的 `asyncio.Queue`，token 按 `request_id` 分发；
- `/v1/completions` 同时支持流式和非流式响应；
- 客户端中断消费后，请求能够 abort 并释放 KV Cache；
- 取消最后一个请求不会导致空 Scheduler 被继续执行；
- 服务关闭时能够清理 ModelRunner、NCCL、CUDA 缓存和后台线程；
- 后台线程异常会保留 traceback 和错误原因；
- 完整测试结果为 `17 passed in 24.46s`。

因此当前状态可以概括为：

> **Phase 1 在线服务 MVP 已完成，可以进入 Phase 2 serving benchmark 与可观测性建设。**

`/v1/chat/completions` 属于可选任务，目前没有实现。双请求动态到达和输出隔离已经由架构支持并做过手动验证，但还可以在 Phase 2 补充自动化并发测试。

---

## 2. Git 提交

Phase 1 包含以下四个提交：

| Commit | 内容 |
|---|---|
| `2c7e0b4` | 暴露逐 token engine events |
| `283c51b` | 增加请求取消和安全关闭 |
| `34aaca7` | 增加异步后台 engine loop |
| `416f0cd` | 增加 OpenAI-compatible completion endpoint，并修复取消和资源回收问题 |

当前仓库状态在总结前核对为 clean：

```text
## develop
```

Phase 1 主要新增或修改：

```text
nano-vllm/
├── nanovllm/
│   ├── engine/
│   │   ├── async_llm_engine.py
│   │   ├── llm_engine.py
│   │   ├── scheduler.py
│   │   └── sequence.py
│   └── entrypoints/
│       ├── __init__.py
│       └── api_server.py
├── tests/
│   ├── test_async_engine.py
│   ├── test_greedy_generation.py
│   └── test_scheduler_abort.py
└── pyproject.toml
```

---

## 3. 总体架构

Phase 1 保留离线和在线两条入口，并共享相同的推理核心：

```text
离线入口
LLM.generate()
      │
      ├──────────────────────────┐
      │                          │
在线入口                         ▼
HTTP / FastAPI            LLMEngine
      │                          │
      ▼                          ├── Scheduler
AsyncLLMEngine                   ├── BlockManager
      │                          └── ModelRunner
      │ 命令队列                       │
      ▼                                ▼
后台 engine 线程                  GPU forward
      │
      ▼
TokenEvent
      │
      ▼
请求独立 asyncio.Queue
      │
      ├── SSE StreamingResponse
      └── 非流式 JSON response
```

核心约束是：

> 只有后台 engine 线程可以修改 `LLMEngine`、`Scheduler`、`Sequence` 和 KV Cache 状态。

FastAPI 所在的 asyncio 线程只负责：

- 接收 HTTP 请求；
- 向线程安全命令队列提交命令；
- 等待请求自己的输出队列；
- 将输出转换为 JSON 或 SSE。

这样避免了 HTTP 协程和 GPU step 同时修改 Scheduler 或 block table。

---

## 4. 逐 token Engine Event

### 4.1 原始问题

原来的 `LLMEngine.step()` 只在请求完全结束时返回完整 completion：

```text
第 1 轮生成 token A → 不返回
第 2 轮生成 token B → 不返回
第 3 轮生成 token C → 一次性返回 [A, B, C]
```

这无法支持在线流式输出。

### 4.2 TokenEvent

Phase 1 增加：

```python
@dataclass(frozen=True)
class TokenEvent:
    seq_id: int
    token_id: int
    finished: bool
    finish_reason: str | None
```

字段含义：

| 字段 | 含义 |
|---|---|
| `seq_id` | token 所属请求 |
| `token_id` | 当前 step 新生成的 token |
| `finished` | 生成该 token 后请求是否结束 |
| `finish_reason` | `stop`、`length` 或 `None` |

新增的 `step_with_events()` 每轮同时返回：

```text
events      当前轮每个请求的新 token
outputs     已完成请求的完整 completion，供离线逻辑使用
num_tokens  原有吞吐统计信息
```

原来的 `step()` 变成兼容包装：

```python
def step(self):
    _, outputs, num_tokens = self.step_with_events()
    return outputs, num_tokens
```

因此离线 `generate()` 不需要切换到另一套执行核心。

### 4.3 首 token 时机

当前 ModelRunner 在 prompt prefill 完成后立即采样第一个 completion token。因此第一个 `TokenEvent` 来自 prefill step，后续事件来自 decode step。

---

## 5. 请求状态与取消

### 5.1 状态扩展

`SequenceStatus` 增加：

```text
WAITING
RUNNING
FINISHED
ABORTED
```

同时增加 `is_terminal`，统一表示正常结束或取消结束。

### 5.2 Scheduler.abort()

取消逻辑根据请求位置处理：

```text
WAITING 请求
  → 从 waiting deque 删除
  → 尚未持有 KV block，无需 deallocate
  → 状态改为 ABORTED

RUNNING 请求
  → 从 running deque 删除
  → BlockManager.deallocate(seq)
  → 状态改为 ABORTED
```

找不到请求时返回 `False`，因此重复 abort 不会重复释放 block。

### 5.3 取消最后一个请求时的空调度问题

实际测试曾发现：后台循环处理 abort 命令后，如果该请求是最后一个活跃请求，仍会继续调用一次 `step_with_events()`。

此时 Scheduler 没有 waiting 或 running sequence，会触发：

```python
assert scheduled_seqs
```

修复方式是在处理完命令后重新检查：

```python
if engine.is_finished():
    continue
```

修复后，取消最后一个请求会回到等待命令状态，后台线程继续存活。

---

## 6. AsyncLLMEngine

### 6.1 后台线程

`AsyncLLMEngine.start()` 创建名为 `nanovllm-engine` 的线程。模型加载、Scheduler 操作和 GPU step 都在该线程执行。

引擎空闲时阻塞等待命令：

```python
command = self._commands.get()
```

存在活跃请求时，每个 GPU step 前通过 `get_nowait()` 处理新提交、取消、指标和关闭命令。这样服务运行期间可以继续接收动态请求。

### 6.2 命令类型

当前支持四类内部命令：

| 命令 | 作用 |
|---|---|
| `_SubmitCommand` | 添加新请求并返回 request ID |
| `_AbortCommand` | 取消请求并释放资源 |
| `_MetricsCommand` | 获取队列和 KV Cache 状态 |
| `_ShutdownCommand` | 停止后台循环并清理引擎 |

命令使用标准库线程安全的 `queue.Queue` 传递。

### 6.3 请求独立输出队列

每个请求对应一个 `_StreamState`：

```python
@dataclass
class _StreamState:
    loop: asyncio.AbstractEventLoop
    output_queue: asyncio.Queue
    token_ids: list[int]
    text: str
```

后台线程通过：

```python
loop.call_soon_threadsafe(output_queue.put_nowait, output)
```

将结果安全地送回 FastAPI 所在的事件循环。

`request_id → output_queue` 独立映射保证不同请求不会读取到其他请求的输出。

### 6.4 RequestOutput

在线层输出结构为：

```python
@dataclass(frozen=True)
class RequestOutput:
    request_id: int
    token_id: int | None
    text: str
    full_text: str
    finished: bool
    finish_reason: str | None = None
    error: str | None = None
```

其中：

- `text` 是当前事件新增的文本；
- `full_text` 是当前已经生成的完整文本；
- `token_id=None` 用于 abort、shutdown 或 error 等终止事件。

### 6.5 异常传播

后台线程异常时会：

1. 使用 `logger.exception()` 输出完整 traceback；
2. 将异常保存在 `_failure`；
3. 向活跃请求发送 `finish_reason="error"`；
4. 清理底层 LLMEngine；
5. 使 `/health` 和后续请求显示具体错误原因。

这修复了早期实现中“后台线程退出但真正异常被吞掉”的问题。

---

## 7. HTTP 服务

### 7.1 启动方式

```bash
cd /home/zhouziye/learn-nanoVllm/nano-vllm

python -m nanovllm.entrypoints.api_server \
  --model /home/zhouziye/huggingface/Qwen3-0.6B \
  --host 127.0.0.1 \
  --port 8000 \
  --gpu-memory-utilization 0.8 \
  --max-model-len 2048 \
  --max-num-batched-tokens 2048 \
  --enforce-eager
```

服务固定使用单个 Uvicorn worker。多个 worker 会分别加载模型，容易造成显存不足，并与当前固定 NCCL 地址及共享内存设计冲突。

### 7.2 `/v1/completions`

当前支持的最小请求参数：

```json
{
  "model": "Qwen3-0.6B",
  "prompt": "The capital of France is",
  "temperature": 0,
  "max_tokens": 16,
  "stream": true
}
```

非流式请求返回完整 JSON，包括：

- completion text；
- `finish_reason`；
- prompt、completion 和 total token 数量。

流式请求使用 SSE：

```text
data: {completion chunk}

data: {completion chunk}

data: [DONE]
```

### 7.3 输入检查

请求进入引擎前检查：

```text
prompt 至少包含一个 token
prompt_tokens + max_tokens <= max_model_len
```

非法输入返回 HTTP 400，防止过长请求进入 Scheduler 后造成无法调度或 position 越界。

引擎不可用或后台线程已经失败时返回 HTTP 503。

### 7.4 `/health`

正常时：

```json
{
  "status": "ok",
  "engine_running": true
}
```

后台引擎故障时返回 503：

```json
{
  "status": "unavailable",
  "engine_error": "AssertionError: ..."
}
```

### 7.5 `/metrics`

当前指标包括：

```json
{
  "engine_running": true,
  "engine_error": null,
  "waiting_requests": 0,
  "running_requests": 0,
  "used_kv_blocks": 0,
  "free_kv_blocks": 91
}
```

当前 `/metrics` 返回 JSON，还不是 Prometheus exposition format。Phase 2 会继续增加请求时间线和延迟指标。

---

## 8. 客户端断开与 KV Cache 回收

SSE generator 在退出时执行：

```python
finally:
    await engine.abort_request(request_id)
```

`AsyncLLMEngine.stream()` 自身也在未正常完成时触发 abort，形成资源清理保护。

实际 HTTP 断连验证结果：

取消前：

```json
{
  "engine_running": true,
  "waiting_requests": 0,
  "running_requests": 0,
  "used_kv_blocks": 0,
  "free_kv_blocks": 91
}
```

中断长流式请求后：

```json
{
  "engine_running": true,
  "waiting_requests": 0,
  "running_requests": 0,
  "used_kv_blocks": 0,
  "free_kv_blocks": 91
}
```

这说明请求从 Scheduler 删除，已占用 block 被释放，后台线程仍可继续接受新请求。

---

## 9. 服务关闭与 CUDA 资源清理

`LLMEngine.exit()` 已改为幂等操作，避免显式关闭和 `atexit` 重复执行清理。

关闭流程包括：

```text
ModelRunner.exit()
  → 关闭共享内存（Tensor Parallel 时）
  → CUDA synchronize
  → destroy_process_group
  → 删除 ModelRunner 引用
  → 等待 worker process
  → Python gc.collect()
  → torch.cuda.empty_cache()
  → 注销 atexit callback
```

测试过程中曾发现，连续创建两个 AsyncLLMEngine 时，第一次关闭后局部变量仍引用 ModelRunner，导致第二次加载无法分配 KV Cache。当前已经显式删除该局部引用，并在释放对象后清空 CUDA caching allocator。

修复后两个异步 GPU 测试可以在同一 pytest 进程内连续运行，且不再出现 NCCL process group 未销毁警告。

---

## 10. 测试结果

### 10.1 Phase 1 新增测试

| 测试 | 验证内容 |
|---|---|
| `test_engine_emits_one_event_per_generated_token` | 每个生成 token 对应一个事件，最终事件正确结束 |
| `test_abort_waiting_sequence` | waiting 请求可以取消且重复取消安全 |
| `test_abort_running_sequence_releases_blocks` | running 请求取消后 KV block 恢复 |
| `test_async_engine_streams_tokens` | AsyncLLMEngine 按 token 流式输出 |
| `test_abort_last_request_keeps_engine_running_and_releases_kv_cache` | 取消最后一个在线请求后引擎存活且 KV Cache 完全恢复 |

### 10.2 完整回归

执行：

```bash
python -m pytest -v
```

本次结果：

```text
collected 17 items
17 passed in 24.46s
```

测试构成：

```text
Async engine             2
BlockManager             6
Greedy generation/event  2
Sampler                  5
Scheduler abort          2
Total                   17
```

---

## 11. 手动验收命令

### 11.1 非流式请求

```bash
curl -X POST http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The capital of France is",
    "temperature": 0,
    "max_tokens": 16,
    "stream": false
  }'
```

### 11.2 流式请求

```bash
curl -N -X POST http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The capital of France is",
    "temperature": 0,
    "max_tokens": 32,
    "stream": true
  }'
```

### 11.3 取消请求

启动长请求并在生成过程中按 `Ctrl+C`：

```bash
curl -N -X POST http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a long story about CUDA",
    "temperature": 0,
    "max_tokens": 512,
    "stream": true
  }'
```

随后检查：

```bash
curl http://127.0.0.1:8000/metrics
```

验收条件：

```text
engine_running   == true
waiting_requests == 0
running_requests == 0
used_kv_blocks   == 0
free_kv_blocks   == 请求前的数量
```

---

## 12. Phase 1 验收状态

| 任务 | 状态 |
|---|---|
| 常驻后台 engine loop | 完成 |
| asyncio 安全的请求提交 | 完成 |
| 每请求独立输出队列 | 完成 |
| 每生成一个 token 就产生事件 | 完成 |
| FastAPI HTTP 服务 | 完成 |
| `/v1/completions` | 完成 |
| 非流式 completion | 完成 |
| SSE 流式 completion | 完成 |
| 客户端断开后 abort | 完成 |
| abort 后释放 KV Cache | 完成并有自动化测试 |
| `/health` | 完成 |
| `/metrics` | 完成基础 JSON 版本 |
| 保留离线 `LLM.generate()` | 完成并通过回归测试 |
| 后台异常可观测 | 完成 |
| 服务关闭清理线程、CUDA 和 NCCL | 单 GPU 场景完成并验证 |
| `/v1/chat/completions` | 可选，未实现 |
| 双请求动态到达自动化测试 | 待补充 |
| Tensor Parallel 在线关闭测试 | 当前单 GPU项目暂未验证 |

---

## 13. 当前限制

1. 当前服务面向单 GPU、单 Uvicorn worker；
2. OpenAI compatibility 只覆盖 `/v1/completions` 的最小参数集；
3. 尚未支持 chat template、`stop`、`logprobs`、`n` 等完整参数；
4. `/metrics` 只有瞬时状态，没有 TTFT、TPOT、ITL、吞吐或百分位；
5. 在线文本增量通过重复 decode 累积 token 并计算后缀，复杂 tokenizer 边界还需要更多测试；
6. Scheduler 仍沿用原始策略：存在 waiting 请求时优先执行完整 prefill；
7. 长 prompt 仍可能阻塞已有 decode，这正是后续 Chunked Prefill 要解决的问题；
8. 后台 GPU step 本身不可中断，abort 命令会在当前 step 完成后处理。

---

## 14. 下一阶段建议

Phase 2 应先建立 serving benchmark 和请求时间线，再修改 Chunked Prefill 调度逻辑。

推荐顺序：

1. 为请求记录 arrival、admitted、first schedule、first token、each token 和 finished 时间；
2. 编写异步 benchmark client；
3. 支持固定并发和 Poisson 到达；
4. 输出 TTFT、TPOT、ITL、E2E 的 P50/P95/P99；
5. 自动化验证两个动态到达请求不会串流；
6. 记录 Scheduler queue length、KV Cache 使用率和 abort 次数；
7. 构造“已有 decode 请求 + 新增长 prompt”的 workload；
8. 使用该 workload 量化当前完整 prefill 引起的 decode latency 抖动。

完成 Phase 2 后，再进入 Phase 3 Chunked Prefill。这样可以用同一套在线 workload 对比优化前后的延迟和吞吐，而不是只凭功能现象判断效果。
