# Nano-vLLM 在线推理项目计划：Chunked Prefill + SLO-aware Scheduler

## 1. 项目定位

### 1.1 项目名称

暂定名称：**NanoServe：面向在线服务的轻量级 LLM 推理引擎**。

### 1.2 项目目标

基于现有 nano-vLLM，实现一个能够处理动态在线请求的推理服务，并重点完成：

1. OpenAI-compatible 的流式在线推理接口；
2. Chunked Prefill，避免长 prompt 长时间阻塞 decode；
3. 面向 TTFT、TPOT 和请求公平性的 SLO-aware Scheduler；
4. 可复现的 serving benchmark 和性能分析；
5. 与原始 nano-vLLM、不同调度策略及 vLLM 进行对比。

这个项目的重点不是堆积接口，而是完整展示：

> 发现在线推理瓶颈 → 设计调度策略 → 修改核心执行路径 → 验证正确性 → 量化性能收益。

### 1.3 推荐实验环境

- GPU：NVIDIA RTX 3060 Laptop，6 GB；
- 模型：Qwen3-0.6B；
- 精度：优先使用 FP16/BF16，以实际硬件支持为准；
- 初期：单 GPU、单模型、单进程请求入口；
- 后期可选：Tensor Parallel、KV Cache 量化或 speculative decoding。

### 1.4 暂不纳入首版的内容

- 多机推理；
- Prefill/Decode 跨 GPU 分离；
- 多模态模型；
- 完整复刻 OpenAI API 的全部参数；
- 生产级鉴权、计费和多租户隔离；
- 一开始就实现真正的 prefill/decode 单 kernel 混合执行。

控制范围很重要：首版应先把在线调度、延迟指标和实验闭环做好。

---

## 2. 当前代码基础与问题

现有 nano-vLLM 已具备：

- Continuous batching；
- Paged KV Cache；
- Prefix caching；
- FlashAttention；
- CUDA Graph；
- Tensor Parallel；
- Qwen 系列模型支持。

适合重点阅读和修改的文件：

```text
nano-vllm/
├── nanovllm/engine/scheduler.py       # 请求选择、prefill/decode 调度
├── nanovllm/engine/sequence.py        # 请求状态和 token 状态
├── nanovllm/engine/block_manager.py   # KV Cache block 分配和回收
├── nanovllm/engine/model_runner.py    # 输入构造、模型执行、CUDA Graph
├── nanovllm/engine/llm_engine.py      # 引擎主循环
├── nanovllm/layers/attention.py       # Prefill/decode attention 路径
└── bench.py                           # 当前离线吞吐 benchmark
```

当前实现中与项目直接相关的限制：

1. `generate()` 会一次性加入所有请求并阻塞到全部完成，不是在线服务；
2. scheduler 的一个 step 要么执行 prefill，要么执行 decode；
3. prompt prefill 默认一次性完成，长 prompt 会造成 head-of-line blocking；
4. benchmark 主要测总 tokens/s，没有 TTFT、TPOT 和 P99 延迟；
5. 请求缺少 arrival time、first-token time、deadline、abort 等在线状态；
6. `Sequence.block_size` 当前硬编码为 256，需要与配置中的 KV block size 对齐；
7. 调度结果只有 `(seqs, is_prefill)`，无法表达多个 prefill chunk 或更丰富的执行计划。

---

## 3. 目标架构

```text
HTTP Client
    │
    ▼
OpenAI-compatible API / StreamingResponse
    │  submit / abort
    ▼
Async Request Queue
    │
    ▼
LLM Engine Loop
    │
    ├── Scheduler
    │     ├── Decode queue
    │     ├── Prefill queue
    │     ├── Token budget
    │     └── SLO/aging policy
    │
    ├── Block Manager ── KV Cache
    │
    └── Model Runner
          ├── Decode micro-batch
          └── Prefill chunk micro-batch
    │
    ▼
Per-request Output Queue
    │
    ▼
SSE streaming response
```

### 3.1 建议的请求状态机

```text
WAITING
   │ admitted
   ▼
PREFILLING ── prompt尚未完成 ──┐
   │                           │
   └── prompt完成 ─────────────┘
                │
                ▼
             DECODING
             │      │
          EOS/上限  客户端取消
             │      │
             ▼      ▼
          FINISHED ABORTED
```

建议为 `Sequence` 增加：

```python
arrival_time: float
first_scheduled_time: float | None
first_token_time: float | None
finished_time: float | None
num_computed_tokens: int
prefill_chunk_size: int
last_decode_time: float | None
priority: int
deadline: float | None
status: SequenceStatus
```

关键定义：

- `num_prompt_tokens`：prompt 的总 token 数；
- `num_computed_tokens`：已经完成 forward、写入 KV Cache 的 prompt token 数；
- `remaining_prefill_tokens = num_prompt_tokens - num_computed_tokens`；
- 只有 prompt 全部 prefill 完成后，才能采样首个输出 token并进入 decode。

---

## 4. 分阶段实施计划

## Phase 0：建立可验证的 Baseline

### 目标

在修改调度器前，确保原始实现的正确性和性能可以重复测量。

### 任务

- [√] 创建 `develop` 分支；
- [√] 建立 `tests/`、`benchmarks/`、`docs/` 目录；
- [√] 修复 `Sequence.block_size` 与 `Config.kvcache_block_size` 可能不一致的问题；
- [√] 为 block allocate、append、deallocate 和 prefix cache 增加单元测试；
- [√] 使用 temperature=0 或 greedy 模式进行确定性正确性测试；
- [√] 与 Hugging Face 模型输出进行小规模 token-level 对照；q
- [√] 固定模型、随机种子、输入长度和输出长度；
- [√] 记录 GPU 型号、软件版本和启动参数；
- [√] 将 benchmark 结果保存为 JSON，而不仅是打印日志。

### 验收标准

- 相同输入可以稳定复现输出；
- KV Cache 分配和释放后无 block 泄漏；
- baseline benchmark 至少重复 3 次；
- 可以输出 prefill throughput、decode throughput 和峰值显存；
- README 中记录一条可复现命令。

### 推荐提交

```text
test: add block manager lifecycle tests
fix: use configured KV cache block size in sequence
bench: add reproducible offline baseline
```

---

## Phase 1：在线服务与流式输出

### 目标

把一次性离线 `generate()` 改造为请求可以动态到达、逐 token 返回的在线引擎。

### 任务

- [√] 实现常驻后台的 engine loop；
- [√] 提供线程安全或 asyncio 安全的请求提交接口；
- [√] 每个请求建立独立输出队列；
- [√] token 生成后立即放入输出队列；
- [√] 使用 FastAPI/Starlette 提供 HTTP 服务；
- [√] 首版实现 `/v1/completions`；
- [ ] 可选实现 `/v1/chat/completions`；
- [√] 使用 SSE 或 StreamingResponse 返回 token；
- [√] 客户端断开时能够 abort，并释放 KV Cache；
- [√] 服务退出时正确关闭 worker、共享内存和 NCCL process group；
- [√] 提供 `/health` 和 `/metrics`。

### 建议接口

```python
request_id = engine.add_request(prompt, sampling_params)

async for output in engine.stream(request_id):
    yield output

engine.abort_request(request_id)
```

### 验收标准

- 服务运行期间可以持续加入新请求；
- 两个不同时间到达的请求能够并发生成；
- 客户端可以逐 token 接收输出；
- 请求取消后 KV block 数量恢复；
- HTTP 层不阻塞 GPU 调度循环；
- 并发请求的输出不会串流到其他请求。

### 推荐提交

```text
feat: add asynchronous engine loop
feat: support per-request streaming output
feat: expose OpenAI-compatible completion endpoint
feat: release request resources on client disconnect
```

---

## Phase 2：Serving Benchmark 与可观测性

### 目标

先建立能发现调度问题的 workload，再优化调度器。

### 任务

- [√] 编写异步 benchmark client；
- [√] 支持固定并发模式；
- [√] 支持按 Poisson process 产生请求；
- [√] 支持配置 request rate；
- [√] 支持随机长度和预定义 workload；
- [√] 记录每个请求的时间线；
- [√] 计算 P50/P95/P99；
- [√] 输出 JSON/CSV 汇总；
- [√] 绘制 request rate 与延迟/吞吐的关系；
- [√] 增加 NVTX 标记，方便使用 Nsight Systems 定位 CPU/GPU idle gap。

### 必须记录的时间点

```text
t_arrival       请求到达服务
t_admitted      请求被引擎接收
t_first_schedule 首次被调度
t_first_token   首个输出 token 返回
t_each_token    每个输出 token 返回
t_finished      请求完成
```

### 核心指标

```text
TTFT = t_first_token - t_arrival
E2E  = t_finished - t_arrival
TPOT = (t_finished - t_first_token) / (num_output_tokens - 1)
ITL  = 相邻两个输出 token 的时间差
```

同时记录：

- input/output throughput；
- 请求成功率；
- scheduler queue time；
- active/waiting request 数；
- KV Cache 使用率；
- prefix-cache hit rate；
- preemption/abort 次数；
- GPU 峰值显存。

### 验收标准

- benchmark 能产生持续到达的请求，而不是一次加入全部请求；
- 能输出 TTFT、TPOT、ITL 和 E2E 的 P50/P95/P99；
- 同一配置至少运行 3 次并给出平均值或误差；
- 能通过图表观察长 prompt 对 decode 延迟的影响。

### 推荐提交

```text
bench: add poisson-arrival serving workload
bench: report TTFT TPOT ITL and latency percentiles
chore: add scheduler and KV cache metrics
```

---

## Phase 3：实现 Chunked Prefill

### 目标

将长 prompt 拆成多个可调度 chunk，限制一次不可抢占的 prefill 计算量；优先保证已有 decode 请求的 ITL，同时让新请求持续取得 prefill 进度。

本阶段借鉴 vLLM V1 的 token-level scheduling 状态模型，但不在 MVP 中直接实现真正的 mixed attention batch。MVP 仍使用当前独立的 decode/prefill 执行路径，通过两个 micro-batch 完成调度闭环：

```text
decode micro-batch
→ 立即派发 decode token event
→ bounded prefill chunk micro-batch
```

真正把 decode 和 prefill 放进同一次 model forward 作为 Phase 3 完成后的可选优化，不作为本阶段正确性闭环的前置条件。

### 3.1 状态模型与不变量

为 `Sequence` 增加：

```python
num_computed_tokens: int
```

其含义统一为：已经执行过 model forward、对应 KV 已经有效的 token 数，而不只表示 prompt 进度。

必须始终满足：

```text
0 <= num_cached_tokens <= num_computed_tokens <= len(seq)
```

不同阶段的状态为：

```text
Partial prefill:
    num_computed_tokens < num_prompt_tokens

Prefill just completed:
    num_computed_tokens == num_prompt_tokens

After sampling one output token:
    len(seq) == num_computed_tokens + 1

Decode work:
    forward seq[num_computed_tokens:len(seq)]
    通常正好是 1 token
```

派生属性：

```python
remaining_prefill_tokens = max(
    num_prompt_tokens - num_computed_tokens,
    0,
)

is_prefilling = num_computed_tokens < num_prompt_tokens
is_decoding = not is_prefilling
```

Prefix Cache 命中后，将 `num_computed_tokens` 初始化为 `num_cached_tokens`。必须继续保证：

```text
num_cached_tokens < num_prompt_tokens
```

也就是至少重新计算最后一个 prompt token，以得到首 token logits，避免零长度 query。

进度只能在对应 forward 成功完成后提交；不能在 scheduler 选中工作时提前更新，以免异常或 abort 后出现“KV 未写入但进度已前移”。

### 3.2 Scheduler 输出与 token budget

把原来的：

```python
tuple[list[Sequence], bool]
```

改为显式执行计划：

```python
@dataclass(frozen=True)
class PrefillWork:
    seq: Sequence
    token_start: int
    token_end: int

    @property
    def num_tokens(self) -> int:
        return self.token_end - self.token_start


@dataclass
class SchedulerOutput:
    decode_seqs: list[Sequence]
    prefill_work: list[PrefillWork]
    num_decode_tokens: int
    num_prefill_tokens: int

    @property
    def num_scheduled_tokens(self) -> int:
        return self.num_decode_tokens + self.num_prefill_tokens
```

每轮必须满足：

```text
num_decode_tokens + num_prefill_tokens
    <= max_num_batched_tokens
```

Phase 3 基线调度顺序：

```text
1. 先选择所有可执行 decode，每个请求通常占 1 token；
2. 从总 token budget 中扣除 decode token；
3. 优先继续已经持有 KV 的 partial-prefill 请求；
4. 再按 FCFS 从 waiting 队列接纳新请求；
5. 每个请求最多获得：
   min(remaining_prefill, prefill_chunk_size, remaining_budget)；
6. budget 用完后结束本轮计划。
```

配置必须保证 decode 不会永久吃光全部预算。MVP 至少满足：

```text
max_num_batched_tokens > max_num_seqs
```

或显式保留一个最小 prefill budget。基于等待时间的动态 aging 和 SLO urgency 留到 Phase 4。

首轮扫描参数：

```text
prefill_chunk_size：64、128、256、512、1024
```

### 3.3 请求队列与生命周期

保留 `waiting` 和 `running` 两个资源队列：

- `waiting`：尚未持有本请求 KV block 的请求；
- `running`：已经接纳并持有 KV block 的请求，包括 partial prefill 和 decode；
- 请求是 partial prefill 还是 decode，由 `num_computed_tokens` 派生，不再由队列名称或一次性的 `is_prefill` 布尔值决定。

状态转换：

```text
WAITING
→ 首个 prefill chunk 被接纳并分配 KV
→ RUNNING/PREFILLING
→ 最后一个 prefill chunk 完成并采样首 token
→ RUNNING/DECODING
→ FINISHED 或 ABORTED
```

中间 chunk 不产生 `TokenEvent`，最后一个 prefill chunk 才产生首 token event。

### 3.4 执行路径与事件及时派发

当前 `ModelRunner.run(seqs, is_prefill)` 仍保留两条执行路径。MVP 不要求一次 forward 混合 decode 和 prefill，而是按 `SchedulerOutput` 依次执行：

```text
1. execute_decode(output.decode_seqs)
2. postprocess decode，并立即把 TokenEvent 投递到 asyncio output queue
3. execute_prefill(output.prefill_work)
4. 提交每个成功 chunk 的 num_computed_tokens
5. 只为完成最后一个 chunk 的请求采样并投递首 token event
```

不能在完成 prefill micro-batch 后才统一返回 decode events，否则客户端仍要等待 prefill chunk，GPU 侧的 decode-first 不会完整转化为客户端 ITL 改善。

建议把现有一次性 `step_with_events()` 拆成可逐 micro-batch 产出结果的接口，例如：

```python
def step_with_event_batches(self):
    ...
    yield decode_events
    ...
    yield prefill_events
```

`AsyncLLMEngine` 每次收到一批 events 就立即调用 `call_soon_threadsafe()` 投递，不等待生成器结束。Offline `generate()` 则顺序消费所有 event batch，保持原有阻塞语义。

### 3.5 ModelRunner partial-prefill 改造

- [ ] `prepare_prefill()` 接收 `PrefillWork`，只构造 `[token_start:token_end)`；
- [ ] position 使用相同的绝对区间 `[token_start:token_end)`；
- [ ] `slot_mapping` 只包含当前 chunk 对应的 KV slot；
- [ ] query length 等于 chunk length；
- [ ] key/value context length 等于 `token_end`，包含历史 KV 和当前 chunk；
- [ ] 使用 `cu_seqlens_q/cu_seqlens_k` 表达每个请求不同的 query/context 长度；
- [ ] 检查 FlashAttention 在 `q_len < kv_len` 时的 causal alignment；
- [ ] 中间 chunk 只写 KV，不采样、不 append completion token；
- [ ] 最终 chunk 才读取最后位置 logits 并采样首 token；
- [ ] decode forward 成功后先推进 `num_computed_tokens`，再 append 新采样 token；
- [ ] 支持同一个 prefill micro-batch 中同时存在“中间 chunk”和“最终 chunk”。

执行返回值不能继续假设“每个输入 Sequence 都产生一个 token”。建议显式区分：

```python
@dataclass
class PrefillResult:
    seq: Sequence
    token_start: int
    token_end: int
    sampled_token_id: int | None
```

### 3.6 KV Cache 分两步实现

#### 3.6.1 正确性 MVP：完整 prompt 容量检查/预留

第一版在请求首次被接纳时，仍检查并分配完整 prompt 所需 block，降低 partial block、抢占和 prefix hash 同时变化带来的复杂度；ModelRunner 只写当前 chunk 对应的 slot。

- [ ] prefix hit 后从 `num_cached_tokens` 继续；
- [ ] abort partial prefill 时释放该请求全部 block；
- [ ] preempt 后清空失效进度，并按当前 recompute 语义重新进入 waiting；
- [ ] 不把尚未实际写入 KV 的 token 标记为 computed；
- [ ] 保持 Prefix Cache 最后一个 token 重算的不变量。

#### 3.6.2 完整 Phase 3：增量 block 分配

正确性稳定后再改成仅为当前 chunk 和必要 lookahead 分配 block：

- [ ] chunk 跨 block 边界时追加正确数量的 block；
- [ ] partial block 不登记为可复用 prefix hash；
- [ ] 完整且已经计算的 block 才进入 prefix cache；
- [ ] abort/preempt 能释放部分填充 block；
- [ ] KV 接近满载时不重复分配、不越界、不泄漏；
- [ ] admission 时仍检查请求是否最终可容纳，避免只看首个 chunk 而过度接纳。

### 3.7 配置与兼容路径

增加并贯通 Config、CLI 和服务启动参数：

```python
enable_chunked_prefill: bool = False
prefill_chunk_size: int = 256
```

要求：

- [ ] `enable_chunked_prefill=False` 时保留现有非 chunked 路径，作为正确性与性能对照；
- [ ] chunk size 必须大于 0；
- [ ] chunked 模式允许 prompt 长于单轮剩余 token budget；
- [ ] 配置、服务端 metrics 和 benchmark JSON 中记录实际 chunk size；
- [ ] 不把 `max_num_batched_tokens` 降低误当成 Chunked Prefill；非 chunked 路径仍要求完整 prompt 能在一轮调度。

### 3.8 测试实施顺序

#### A. 纯状态和 Scheduler 单元测试

- [ ] `num_computed_tokens` 初始化、推进和上界；
- [ ] prefill chunk 的 start/end 计算；
- [ ] decode token 与 prefill token 共同遵守总 budget；
- [ ] decode 先被选择，prefill 使用剩余预算；
- [ ] partial-prefill 请求下一轮从正确 offset 继续；
- [ ] 多个 prompt 长度不同，短 prompt 可以先完成 prefill；
- [ ] 中间 chunk 不生成 token，最终 chunk 只生成一个首 token；
- [ ] prompt `<`、`==`、`== chunk_size + 1`；
- [ ] 最后一个 chunk 只有 1 token。

#### B. KV/Prefix/Abort 单元测试

- [ ] chunk 跨 KV block 边界；
- [ ] 部分 Prefix Cache 命中；
- [ ] Prefix Cache 接近全命中但仍保留一个 query token；
- [ ] partial prefill 中 abort；
- [ ] partial prefill 中 preempt/recompute；
- [ ] KV Cache 接近满载；
- [ ] 完成与释放后 block 数恢复。

#### C. GPU 正确性测试

- [ ] chunked 与非 chunked 在 greedy 下逐 token 完全一致；
- [ ] chunk size 64、128、256 和大于 prompt 的退化情况；
- [ ] position、slot mapping、context length 无越界或重复写入；
- [ ] eager 模式通过后再验证 CUDA Graph decode 路径；
- [ ] 单请求、多个不同长度请求、prefix hit 三类输入均通过。

#### D. 在线事件与取消测试

- [ ] decode event 在随后的 prefill chunk 完成前已经进入客户端队列；
- [ ] 客户端在 partial prefill 期间断开后 KV 全部释放；
- [ ] 多请求输出不会串流；
- [ ] 服务退出时 partial-prefill 请求正确终止。

### 3.9 性能验证与验收标准

使用完全相同的 HOL workload 对照：

```text
A：input=128，output=512，t=0
B：input=1792，output=32，t=0.5s
temperature=0，ignore_eos=True
```

至少比较：

```text
legacy non-chunked
chunk_size=64
chunk_size=128
chunk_size=256
chunk_size=512
```

每组独立重启服务并重复至少 3 次，避免 Prefix Cache 污染。记录 A 的 P99/max ITL、B 的 TTFT、两者 E2E、output throughput 和 KV 峰值。

Phase 3 完成标准：

- chunked 与非 chunked greedy 输出完全一致；
- 所有 chunk/block/prefix/abort 边界测试通过；
- 长 prompt 到达期间，A 仍能取得 decode 进度；
- A 的 max/P99 ITL 不再接近完整长 prefill 的执行时间，而主要受单个 chunk 时间约束；
- decode event 不会因为同轮后续 prefill chunk 而延迟派发；
- KV Cache 无重复写入、越界或泄漏；
- 配置可打开或关闭 Chunked Prefill；
- 给出 chunk size 对 TTFT、ITL 和吞吐影响的真实实验结论，不预设虚构提升百分比。

### 3.10 推荐提交顺序

```text
test: define partial-prefill scheduler invariants
refactor: represent scheduler output as token-level work
feat: track computed tokens across prefill and decode
refactor: dispatch engine events per micro-batch
feat: execute bounded prefill chunks
test: cover chunk KV prefix and abort boundaries
feat: allocate KV blocks incrementally for prefill
bench: compare chunk sizes on long-prefill HOL workload
```

---

## Phase 4：SLO-aware Scheduler

### 目标

在吞吐、TTFT、TPOT 和公平性之间建立可解释、可测量的权衡。

### 4.1 Baseline 策略

至少实现并保留三个可切换策略：

1. `fcfs`：按到达顺序，作为基线；
2. `decode_priority`：优先 decode，保护 TPOT；
3. `slo_aware`：综合 deadline、等待时间和 starvation protection。

### 4.2 SLO 配置

```python
@dataclass
class SLOConfig:
    ttft_target_ms: float
    tpot_target_ms: float
    max_prefill_wait_ms: float
    max_decode_gap_ms: float
```

可以分别计算：

```text
prefill urgency = waiting_time / ttft_target
decode urgency  = time_since_last_token / tpot_target
```

当 urgency 大于 1，表示请求已经达到或违反目标。一个简单且容易解释的优先级公式是：

```text
score = urgency + aging_weight × queue_wait + priority_weight × user_priority
```

不必一开始追求复杂公式。先完成清楚、可复现的策略，再根据实验结果调整。

### 4.3 防止饥饿

Decode priority 可能导致持续高负载时 prefill 永远无法执行，因此必须至少加入一种保护：

- prefill 等待超过阈值后强制调度一个 chunk；
- 每 N 个 decode tick 至少执行一次 prefill；
- 为 prefill 保留最小 token budget；
- 使用 aging，让等待时间逐渐提高优先级。

### 4.4 Admission Control

在高请求率下，无限接收请求只会让延迟不断增长。可加入简单准入控制：

- 最大 waiting queue 长度；
- 最大 active sequence 数；
- 根据空闲 KV block 判断是否接收；
- 超出容量时快速返回 overload，而不是无限排队；
- 记录 rejected request 数量。

### 4.5 Goodput

除了 tokens/s，还应统计满足 SLO 的请求比例。例如：

```text
TTFT <= 1000 ms
TPOT <= 100 ms
```

定义：

```text
request_goodput = 单位时间内同时满足 TTFT 和 TPOT SLO 的请求数
```

这比只报告峰值吞吐更能体现调度策略的价值。

### 验收标准

- 三种策略可以通过命令行切换；
- 每种策略使用完全相同的 workload 对比；
- 高负载下不存在无限 prefill starvation；
- 报告 TTFT/TPOT P99、throughput 和 goodput；
- 能解释为什么某策略改善 TPOT，却可能损害 TTFT 或吞吐；
- 给出至少一个明确的 Pareto trade-off 结论。

### 推荐提交

```text
feat: add pluggable scheduling policies
feat: prioritize decode requests by TPOT urgency
feat: prevent prefill starvation with request aging
feat: reject requests when KV capacity is exhausted
bench: report SLO attainment and request goodput
```

---

## Phase 5：系统化实验与项目包装

### 目标

形成可以写进简历、README 和面试陈述的量化结果。

### 5.1 实验矩阵

#### 对照实现

```text
A. 原始 nano-vLLM
B. 在线服务但无 chunked prefill
C. Chunked prefill + FCFS
D. Chunked prefill + Decode Priority
E. Chunked prefill + SLO-aware Scheduler
F. vLLM（条件允许时）
```

#### Workload

```text
Chat：        input 128～512，output 128～512
RAG：         input 2048～4096，output 32～128
Mixed：       Chat 与 RAG 按比例混合
Prefix-heavy：多个请求共享 system prompt
```

受 6 GB 显存限制时，可以降低最大长度，但各对照组必须使用相同设置。

#### 请求速率

```text
1、2、4、8、16 req/s
```

如果系统较早饱和，就围绕实际饱和点增加更细的测试点。

#### 参数扫描

```text
chunk_size：64、128、256、512、1024
max_num_batched_tokens
max_num_seqs
KV block size
调度策略
```

一次实验只改变一个主要变量。

### 5.2 测量规范

- 每组实验先 warm up；
- 至少重复 3 次；
- 固定随机种子；
- 记录完整配置；
- 不只挑选最好的一次；
- 报告均值和 P50/P95/P99；
- 性能对比同时给出绝对值和相对提升；
- 输出 token 内容需要做正确性抽查；
- 保存原始结果和汇总结果，但不要把巨大 trace 提交进 Git。

### 5.3 推荐图表

1. request rate vs P99 TTFT；
2. request rate vs P99 TPOT；
3. request rate vs output throughput；
4. request rate vs goodput；
5. chunk size vs TTFT/TPOT；
6. 时间轴图：长 prefill 到达前后 decode ITL 的变化；
7. KV Cache utilization 与 queue length；
8. throughput-latency Pareto 曲线。

### 5.4 最终交付物

```text
README.md                         项目介绍和结果摘要
docs/architecture.md             架构与关键数据结构
docs/chunked-prefill.md          算法设计和正确性处理
docs/scheduler.md                调度策略和 SLO 定义
docs/benchmark-report.md         实验方法、图表和结论
benchmarks/                      benchmark client 和 workload
tests/                           单元测试和集成测试
scripts/                         一键运行服务与实验
results/summary/                 小型汇总结果
```

---

## 5. Git 开发计划

建议保留原作者 `main`，自己的稳定开发版本放在 `develop`：

```text
main
└── develop
    ├── feature/baseline-tests
    ├── feature/online-serving
    ├── feature/serving-benchmark
    ├── feature/chunked-prefill
    └── feature/slo-scheduler
```

建议顺序：

```bash
git switch develop
git switch -c feature/baseline-tests

# 完成并测试后
git switch develop
git merge feature/baseline-tests

# 开始下一阶段
git switch -c feature/online-serving
```

每个阶段打一个本地标签：

```text
v0.1-baseline
v0.2-online-serving
v0.3-chunked-prefill
v0.4-slo-scheduler
v1.0-project-release
```

不要提交：

- 模型权重；
- 大型数据集；
- Python cache；
- Nsight/PyTorch profiler 原始大文件；
- 临时 benchmark 输出；
- API key 或其他凭据。

---

## 6. 测试清单

### 6.1 单元测试

- [ ] Sequence 状态转换；
- [ ] token budget 计算；
- [ ] chunk 边界计算；
- [ ] KV block 增量分配和回收；
- [ ] prefix hash 只处理完整 block；
- [ ] 调度优先级计算；
- [ ] aging 和 starvation protection；
- [ ] abort 后资源释放；
- [ ] admission control。

### 6.2 集成测试

- [ ] 单请求非流式生成；
- [ ] 单请求流式生成；
- [ ] 多请求动态到达；
- [ ] 长 prefill 与 decode 并存；
- [ ] 客户端中途断开；
- [ ] KV Cache 接近满载；
- [ ] prefix cache + chunked prefill；
- [ ] greedy 输出与 baseline 一致；
- [ ] CUDA Graph 开启/关闭；
- [ ] 服务优雅退出。

### 6.3 性能回归测试

- [ ] 固定短输入 workload；
- [ ] 固定长输入 workload；
- [ ] 固定混合 workload；
- [ ] 结果保存为机器可读格式；
- [ ] 与上一个 tag 比较；
- [ ] 吞吐或延迟退化超过阈值时报警。

---

## 7. 风险与应对

### 风险 1：直接实现真正的混合 batch 过于复杂

应对：先实现每个 scheduler tick 内的 decode-first 双 micro-batch，再把同一 forward 的 mixed attention 作为可选优化。

### 风险 2：只提高 throughput，无法证明在线体验改善

应对：从 Phase 2 开始固定报告 TTFT、TPOT、ITL、P99 和 goodput。

### 风险 3：6 GB 显存限制实验规模

应对：使用 Qwen3-0.6B，降低最大上下文或并发，但保证对照实验配置一致。项目价值来自调度机制和实验方法，不来自模型大小。

### 风险 4：Chunked Prefill 输出不一致

应对：优先使用 greedy decoding逐 token 对比；重点检查 position、causal mask、slot mapping 和 chunk/block 边界。

### 风险 5：Decode Priority 导致 Prefill 饥饿

应对：加入 aging、最大等待时间和最小 prefill budget，并用持续高负载测试验证。

### 风险 6：项目变成 API 包装

应对：README 和面试叙述重点放在 scheduler、KV Cache、执行路径、profiling 和性能权衡上，HTTP API 只是 workload 入口。

---

## 8. 建议时间安排

时间只是参考，应以每阶段验收标准为准。

```text
第 1 周：代码阅读、baseline、正确性测试
第 2 周：异步 engine loop、在线 API、流式输出
第 3 周：serving benchmark、指标与 profiling
第 4 周：Sequence/ModelRunner 的 partial prefill 改造
第 5 周：Chunked Prefill、block 边界与 prefix cache 测试
第 6 周：SLO-aware Scheduler、aging、admission control
第 7 周：参数扫描、vLLM 对比、性能分析
第 8 周：README、架构文档、图表和简历表述
```

如果时间只有 4 周，优先完成：

```text
在线服务 → serving benchmark → chunked prefill → decode priority → 实验报告
```

SLO 公式、admission control 和更多策略可以作为后续迭代。

---

## 9. 完成定义（Definition of Done）

项目达到以下条件后，才适合写进简历：

- [ ] 能通过 HTTP 接收动态请求并流式返回；
- [ ] 有清晰的请求状态机和资源生命周期；
- [ ] Chunked Prefill 输出与 baseline 正确性一致；
- [ ] 至少实现 FCFS、Decode Priority 和 SLO-aware 三种策略；
- [ ] 有在线 workload，而不是只测离线批处理；
- [ ] 报告 TTFT、TPOT、ITL、E2E、throughput 和 goodput；
- [ ] 有 P50/P95/P99，而不仅是平均值；
- [ ] 有可复现的启动与 benchmark 命令；
- [ ] 有单元测试和关键边界测试；
- [ ] 至少有一组可信、可解释的优化结果；
- [ ] README 能解释设计、取舍和局限；
- [ ] Git 历史能清楚展示每个阶段的开发过程。

---

## 10. 简历表述模板

在完成实验前不要填写虚构数字。最终可按真实结果写成：

> **NanoServe：轻量级大模型在线推理引擎**  
> 基于 nano-vLLM 实现支持 OpenAI-compatible 流式接口的在线推理服务，设计 Chunked Prefill 与 SLO-aware 调度器，通过 token-budget batching、decode priority 和 aging 机制缓解长 prompt 引起的队头阻塞；构建 Poisson 到达的 serving benchmark，量化 TTFT、TPOT、P99 latency、throughput 与 goodput。在 Qwen3-0.6B 混合长短请求负载下，将 P99 TPOT 降低 **XX%**，同时维持 **XX tokens/s** 输出吞吐。

面试时应能够回答：

1. Prefill 和 decode 的计算/访存特征有什么不同？
2. 为什么长 prefill 会导致 decode latency 抖动？
3. Chunked Prefill 如何维护 position 和 KV Cache？
4. chunk size 过大或过小分别有什么代价？
5. Decode Priority 为什么可能导致 prefill starvation？
6. throughput、latency 和 goodput 的区别是什么？
7. 为什么 P99 比平均延迟更能体现在线服务问题？
8. 你的策略在哪些 workload 下有效，在哪些情况下可能退化？

---

## 11. 下一步行动

首先只做 Phase 0，不要立即修改复杂调度逻辑：

1. 创建或确认 `develop` 分支；
2. 建立 baseline benchmark；
3. 增加 BlockManager 和 Sequence 测试；
4. 修复 block size 配置一致性；
5. 保存第一份可复现的 baseline 结果；
6. 完成后再进入在线 engine loop。

第一阶段的价值是给后续所有优化提供可信的正确性和性能对照。
