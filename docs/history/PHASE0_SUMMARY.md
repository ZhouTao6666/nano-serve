# Nano-vLLM Phase 0 实施总结

> 核对日期：2026-10-03  
> 项目：`/home/zhouziye/learn-nanoVllm/nano-vllm`  
> 分支：`develop`  
> 当前提交：`12f2001 bench: add reproducible offline baseline`

## 1. 阶段结论

Phase 0 的核心开发任务已经基本完成：项目建立了独立开发分支，修复了 KV Cache block size 配置不一致问题，增加了 KV Cache 生命周期测试、greedy decoding、采样路径测试、完整生成确定性测试、Hugging Face token-level 对照，以及能够记录环境、固定 workload 并输出 JSON 的离线 benchmark。

当前核对结果：

- 12 个 pytest 测试均已验证通过；
- 3 个 Hugging Face token-level 对照样例全部通过；
- 已保存 2 次相同 workload 的 baseline benchmark；
- 两次 output throughput 平均约为 `911.80 tokens/s`，极差约为均值的 `0.35%`；
- 已记录总体吞吐、请求吞吐和生成阶段峰值显存；
- 尚缺第 3 次 baseline、独立的 prefill/decode throughput，以及 README 中的复现命令。

因此，当前状态可以概括为：

> **Phase 0 的功能实现已经完成，实验验收和文档收尾尚有 3 项。**

---

## 2. Git 与项目结构

### 2.1 主要提交

| Commit | 内容 |
|---|---|
| `cd68730` | 修复 `Sequence.block_size` 与配置不一致问题 |
| `ba15f3d` | 增加 KV block 生命周期和 prefix cache 测试 |
| `9cfe765` | 增加优化后的 greedy、random 和 mixed 采样路径 |
| `1d68f95` | 增加 sampler 与 greedy generation 测试 |
| `7522c5c` | 增加 Hugging Face token-level 对照 |
| `12f2001` | 增加可复现的 offline baseline benchmark |

开发分支还包含此前的 `5db1e71`，它在 Qwen3 模型构造中强制传入 `rope_scaling=None`。当前 Qwen3-0.6B 配置本身为 `rope_scaling: null`，因此对当前模型没有实际行为差异；未来支持带 RoPE scaling 的模型时需要重新审视。

### 2.2 新增目录与文件

```text
nano-vllm/
├── tests/
│   ├── test_block_manager.py
│   ├── test_sampler.py
│   └── test_greedy_generation.py
├── benchmarks/
│   ├── __init__.py
│   ├── utils.py
│   ├── benchmark_offline.py
│   ├── generate_hf_reference.py
│   ├── compare_hf_tokens.py
│   └── results/
└── docs/
```

`docs/` 已创建，目前尚未加入仓库内的正式设计文档。

---

## 3. KV Cache block size 修复

### 3.1 原始问题

原始实现存在两个相互独立的 block size 来源：

```text
Config.kvcache_block_size → BlockManager / ModelRunner
Sequence.block_size = 256 → Sequence 分块逻辑
```

默认值同为 256，因此问题会被隐藏。配置成 512 等其他合法值时，`Sequence` 与实际 KV Cache 会对一个 block 包含多少 token 产生不同理解，进而影响：

- `num_blocks`；
- `last_block_num_tokens`；
- prefix cache hash；
- KV block 分配数量；
- slot mapping。

### 3.2 实际修改

完成了以下修改：

1. 删除 `Sequence` 固定的类变量 `block_size = 256`；
2. `Sequence.__init__()` 接收实例级 `block_size`；
3. `LLMEngine` 从配置读取 block size 并传给新请求；
4. `ModelRunner.warmup_model()` 创建 warmup sequence 时使用相同值；
5. `Sequence.__getstate__()` 将 block size 写入 pickle 状态；
6. `Sequence.__setstate__()` 在 Tensor Parallel worker 中恢复它。

修复后的单一数据来源为：

```text
Config.kvcache_block_size
          ├── BlockManager
          ├── ModelRunner
          └── Sequence 实例
```

---

## 4. BlockManager 单元测试

`tests/test_block_manager.py` 中增加了 6 个纯 CPU 单元测试：

| 测试 | 验证内容 |
|---|---|
| `test_allocate_blocks` | block table、free/used 数量和 `ref_count` 正确变化 |
| `test_deallocate_blocks` | block table 清空、引用归零、free block 全部恢复 |
| `test_append_allocates_new_block` | 满 block 后第一个新 token 会分配新 block |
| `test_append_reuses_partial_block` | partial block 未填满时不会重复分配 |
| `test_prefix_cache_hit` | 相同完整 token 前缀复用相同 block |
| `test_prefix_cache_miss` | 不同前缀不会误命中缓存 |

其中 deallocate 测试验证了请求释放后：

```text
sequence.block_table == []
used block 数量 == 0
free block 数量恢复
所有已分配 block 的 ref_count == 0
```

这为“单次请求生命周期内没有可见 block 泄漏”提供了基础证据。

---

## 5. Greedy decoding 与采样优化

### 5.1 参数行为

原始实现不允许 `temperature=0`。当前行为为：

```text
temperature == 0 → greedy decoding
temperature > 0  → random sampling
temperature < 0  → 参数非法
max_tokens <= 0  → 参数非法
```

### 5.2 Batch 模式分类

`ModelRunner.prepare_sample()` 在 temperature 上传 GPU 前，使用 Python 数值将 batch 分成：

```text
greedy：全部 temperature == 0
random：全部 temperature > 0
mixed：两种请求同时存在
```

这样避免了从 GPU Tensor 取标量进行分支所产生的 CPU/GPU 同步。

### 5.3 三条执行路径

Sampler 被拆成三个由 `torch.compile` 编译的路径：

| 模式 | 执行逻辑 |
|---|---|
| greedy | 只执行一次 `logits.argmax()` |
| random | temperature scaling、随机噪声、一次 argmax |
| mixed | 按请求构造 greedy/random score，再统一执行一次 argmax |

random 和 mixed 路径使用与原 exponential-race 采样等价的 Gumbel-Max 形式：

```text
score = logits / temperature - log(Exponential(1))
token = argmax(score)
```

这消除了显式 softmax；mixed 路径也避免了 random 和 greedy 分别进行一次词表 argmax。

### 5.4 采样测试

`tests/test_sampler.py` 包含 5 个测试：

- temperature=0 可以创建参数；
-负数 temperature 被拒绝；
-全 greedy batch 返回最大 logit；
-全 random batch 返回合法形状和 token 范围；
-mixed batch 中 greedy 请求严格选择最大 logit。

---

## 6. 确定性与 Hugging Face 对照

### 6.1 完整生成确定性测试

`tests/test_greedy_generation.py` 使用 Qwen3-0.6B、eager 模式和 `temperature=0`，对同一个 prompt 连续生成两次，并验证：

- 两次都输出 16 tokens；
- 两次 token ID 完全一致。

该测试注册为 `integration`，可与快速测试分开执行。

### 6.2 Hugging Face reference

`benchmarks/generate_hf_reference.py`：

- 使用相同本地权重和 tokenizer；
- 使用 `dtype="auto"`；
- 使用 `attn_implementation="eager"`；
- 使用 `do_sample=False`；
- 保存 prompt 和 completion token IDs。

选择 eager Attention 是因为不同 Attention backend 的浮点归约顺序可能在候选 logits 接近时改变 greedy argmax。此前默认 SDPA 在一个样例的第 6 个 token 分叉，而 Hugging Face eager 与 nano-vLLM 完全一致。

### 6.3 当前对照结果

本次重新运行 `python -m benchmarks.compare_hf_tokens`，结果为：

```text
PASS: 'The capital of France is'
PASS: '1 + 1 ='
PASS: 'CUDA is a programming platform developed by'
```

三个样例的 16 个 completion tokens 均逐 token 一致。

---

## 7. 可复现 Offline Baseline

### 7.1 固定配置

`benchmarks/benchmark_offline.py` 固定并保存：

```text
model                  Qwen3-0.6B
seed                   0
num_requests           32
input length           128～512
output length          128
temperature            0.0
max_model_len          2048
max_num_seqs           32
max_num_batched_tokens 4096
tensor_parallel_size   1
gpu_memory_utilization 0.8
enforce_eager          True
ignore_eos             True
```

### 7.2 固定 workload

使用独立的 `random.Random(seed)` 生成输入长度和 token IDs，避免受到程序其他全局随机调用影响。JSON 中保存每个请求的 input length、workload SHA-256 和总 token 数。

两次运行的 workload SHA-256 相同：

```text
18815a1767cfb0f83d07ba3c870dcbfddd2c84e637c4e4516a94dc46a5488a25
```

### 7.3 计时边界

benchmark：

1. 正式测量前执行独立 warmup；
2. 不把模型加载、tokenization 和 warmup 计入 elapsed time；
3. 计时前后调用 `torch.cuda.synchronize()`；
4. 使用 `time.perf_counter()`；
5. 根据实际输出计算 output token 数；
6. 使用 `torch.cuda.max_memory_allocated()` 记录生成阶段峰值显存。

### 7.4 环境记录

`benchmarks/utils.py` 自动记录：

- Git commit、branch 和 dirty 状态；
- Python 和操作系统版本；
- PyTorch、CUDA、Transformers、Triton 和 FlashAttention 版本；
- GPU 型号、GPU 数量和显存；
-完整 benchmark 配置和时间。

现有结果中的环境为：

```text
OS              Linux / WSL2
Python          3.11.15
PyTorch         2.5.1+cu124
CUDA Runtime    12.4
Transformers    5.5.3
Triton          3.1.0
FlashAttention  2.7.0.post2
GPU             NVIDIA GeForce RTX 3060 Laptop GPU
GPU Memory      6143.5 MB
```

### 7.5 当前结果

| 指标 | Run 1 | Run 2 | 平均值 |
|---|---:|---:|---:|
| elapsed time | 4.4843 s | 4.5002 s | 4.4922 s |
| requests/s | 7.1360 | 7.1108 | 7.1234 |
| output tokens/s | 913.41 | 910.19 | 911.80 |
| total tokens/s | 3173.28 | 3162.10 | 3167.69 |
| peak generation memory | 3541.75 MB | 3765.75 MB | 3653.75 MB |

固定计数：

```text
requests      32
input tokens  10134
output tokens 4096
```

两次 output throughput 的极差约为平均值的 `0.35%`，说明当前 workload 下吞吐较稳定；峰值显存相差 224 MB，需要更多重复实验确认。

需要注意：这两份结果是在 benchmark 代码提交前运行的，因此 JSON 中记录的是：

```text
git_commit = 7522c5c
git_dirty  = true
```

它们可以证明脚本工作正常和 workload 可复现，但正式 baseline 最好在干净的 `12f2001` 或后续提交上重新运行至少 3 次。

---

## 8. 当前验证命令

### 8.1 Pytest

当前测试构成为：

```text
BlockManager tests        6
Sampling tests            5
Greedy integration test   1
Total                    12
```

本次核对中 12 项均已验证通过。

```bash
cd /home/zhouziye/learn-nanoVllm/nano-vllm
python -m pytest -v
```

只运行快速测试：

```bash
python -m pytest -v -m "not integration"
```

只运行 GPU 集成测试：

```bash
python -m pytest -v -m integration
```

### 8.2 Hugging Face 对照

```bash
python -m benchmarks.generate_hf_reference
python -m benchmarks.compare_hf_tokens
```

### 8.3 Offline baseline

```bash
python -m benchmarks.benchmark_offline
```

其他模型路径：

```bash
NANOVLLM_MODEL_PATH=/path/to/model \
python -m benchmarks.benchmark_offline
```

---

## 9. Phase 0 任务清单核对

| 任务 | 状态 | 实际结果 |
|---|---|---|
| 创建 `develop` 分支 | 已完成 | 当前分支为 `develop` |
| 建立 `tests/`、`benchmarks/`、`docs/` | 已完成 | 三个目录存在，`docs/` 暂为空 |
| 修复 block size 不一致 | 已完成 | 配置值传给 request、warmup 和 pickle 状态 |
| block 生命周期和 prefix cache 测试 | 已完成 | 6 个测试通过 |
| greedy 确定性测试 | 已完成 | sampler 和完整生成测试通过 |
| Hugging Face token 对照 | 已完成 | 3 个样例全部通过 |
| 固定模型、seed 和输入输出长度 | 已完成 | 配置、input lengths 和 workload hash 均落盘 |
| 记录 GPU、软件版本和参数 | 已完成 | JSON 保存完整环境与配置 |
| benchmark 保存为 JSON | 已完成 | 已保存 2 份 baseline JSON |

---

## 10. Phase 0 验收标准核对

| 验收标准 | 状态 | 证据或缺口 |
|---|---|---|
| 相同输入稳定复现输出 | 通过 | greedy integration test 两次 token 完全一致 |
| KV Cache 分配释放后无 block 泄漏 | 基础验证通过 | deallocate 后 used=0、free 恢复、ref_count=0 |
| baseline 至少重复 3 次 | 未完成 | 当前只有 2 次结果 |
| prefill/decode throughput 和峰值显存 | 部分完成 | 峰值显存已记录；未拆分 prefill/decode |
| README 记录可复现命令 | 未完成 | README 仍只指向原始 `bench.py` |

---

## 11. 建议的 Phase 0 收尾任务

### 11.1 生成正式的三次干净 baseline

确保仓库 clean：

```bash
git status --short
```

然后至少运行三次：

```bash
python -m benchmarks.benchmark_offline
python -m benchmarks.benchmark_offline
python -m benchmarks.benchmark_offline
```

正式结果应该满足：

```text
environment.git_dirty = false
environment.git_commit 三次相同
workload.sha256 三次相同
```

### 11.2 分别记录 prefill 和 decode throughput

当前 `elapsed_seconds` 包含完整 prefill 和 decode，只能得到总体 throughput。下一步需要在 engine step 层分别累计：

```text
prefill_time
prefill_tokens
decode_time
decode_tokens
```

并输出：

```text
prefill_tokens_per_second = prefill_tokens / prefill_time
decode_tokens_per_second  = decode_tokens / decode_time
```

测量时仍需处理 CUDA 异步执行，不能只对未经同步的 Python `step()` 计时。

### 11.3 更新 README

至少加入：

```bash
python -m pytest -v
python -m benchmarks.compare_hf_tokens
python -m benchmarks.benchmark_offline
```

并说明默认模型路径、`NANOVLLM_MODEL_PATH`、计时边界、JSON 输出位置以及 baseline 硬件和配置。

---

## 12. 不阻塞 Phase 0 的改进项

1. 部分测试文件的中文注释存在乱码，应统一保存为 UTF-8；
2. 部分新增代码缺少标准空格和文件末尾换行，可以使用 Ruff/Black 整理；
3. `SamplingParams` 目前使用 `assert` 验证用户输入，生产代码更适合抛出 `ValueError`；
4. block size 的 pickle round-trip 尚无独立测试；
5. BlockManager 泄漏测试可以增加重复 allocate/deallocate 压力场景；
6. random sampler 测试只检查合法范围，尚未统计验证采样分布；
7. 已有 baseline 均标记为 dirty，需要补充 clean commit 的正式数据；
8. `docs/` 为空，可以逐步加入架构、baseline 方法和实验报告。

---

## 13. Phase 0 的实际价值

完成这一阶段后，项目已经具备后续推理 Infra 开发所需的基础设施：

- 有可隔离的开发分支和阶段化 Git 历史；
- 有 KV Cache 核心数据结构的回归测试；
- 有确定性 greedy decoding；
- 有 homogeneous 和 heterogeneous sampling batch 路径；
- 有外部 Hugging Face reference；
- 有固定 workload、环境快照和机器可读结果；
- 有用于 Chunked Prefill/SLO Scheduler 前后对比的 baseline 框架。

Phase 1 之后的每次调度器或 KV Cache 修改，都可以基于这些测试和 benchmark 回答：

1. **正确性是否发生回归？**
2. **性能变化来自真实优化，还是 workload/环境变化？**

这正是 Phase 0 最重要的产出。
