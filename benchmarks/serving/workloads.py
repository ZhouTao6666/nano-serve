import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter
from typing import TypeVar


ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class RequestSpec:
    # 请求在本轮 benchmark 中的编号。
    request_index: int

    # 可以是文本，也可以是精确长度的 token ID 列表。
    prompt: str | list[int]

    # 实际输入 token 数。
    input_tokens: int

    # 希望生成的最大输出 token 数。
    output_tokens: int

    # 相对于 benchmark 起点的计划提交时间。
    # 主要供 hol_blocking 使用。
    scheduled_offset: float = 0.0


def make_token_prompt(
    length: int,
    vocab_size: int,
    special_token_ids: set[int],
    rng: random.Random,
) -> list[int]:
    """生成长度精确、可重复且不包含特殊 token 的 prompt。"""

    if length <= 0:
        raise ValueError("prompt length must be greater than 0")

    if vocab_size <= 0:
        raise ValueError("vocab_size must be greater than 0")

    token_ids: list[int] = []

    while len(token_ids) < length:
        token_id = rng.randrange(vocab_size)

        if token_id in special_token_ids:
            continue

        token_ids.append(token_id)

    return token_ids


def validate_lengths(
    input_tokens: int,
    output_tokens: int,
    max_model_len: int,
) -> None:
    if input_tokens <= 0:
        raise ValueError("input_tokens must be greater than 0")

    if output_tokens <= 0:
        raise ValueError("output_tokens must be greater than 0")

    if input_tokens + output_tokens > max_model_len:
        raise ValueError(
            "request length exceeds max_model_len: "
            f"{input_tokens} + {output_tokens} "
            f"> {max_model_len}"
        )


def sample_request_lengths(
    workload: str,
    rng: random.Random,
) -> tuple[int, int]:
    """根据 workload 类型抽取输入和输出长度。"""

    if workload == "chat":
        return (
            rng.randint(128, 512),
            rng.randint(128, 256),
        )

    if workload == "rag":
        return (
            rng.randint(1024, 1792),
            rng.randint(32, 128),
        )

    if workload == "mixed":
        # 每个请求独立抽样。
        # 长期来看约 80% 为 chat，20% 为 rag。
        if rng.random() < 0.8:
            return sample_request_lengths("chat", rng)

        return sample_request_lengths("rag", rng)

    raise ValueError(f"unsupported workload: {workload}")


def build_workload(
    workload: str,
    num_requests: int,
    seed: int,
    vocab_size: int,
    special_token_ids: set[int],
    max_model_len: int,
) -> list[RequestSpec]:
    """创建一组可重复的 synthetic requests。"""

    if num_requests <= 0:
        raise ValueError("num_requests must be greater than 0")

    rng = random.Random(seed)

    if workload == "hol_blocking":
        # 请求 0：短 prompt、长 decode。
        first_input_tokens = 128
        first_output_tokens = 1024

        # 请求 1：0.5 秒后到达的长 prompt。
        second_input_tokens = 1792
        second_output_tokens = 128

        validate_lengths(
            first_input_tokens,
            first_output_tokens,
            max_model_len,
        )
        validate_lengths(
            second_input_tokens,
            second_output_tokens,
            max_model_len,
        )

        return [
            RequestSpec(
                request_index=0,
                prompt=make_token_prompt(
                    length=first_input_tokens,
                    vocab_size=vocab_size,
                    special_token_ids=special_token_ids,
                    rng=rng,
                ),
                input_tokens=first_input_tokens,
                output_tokens=first_output_tokens,
                scheduled_offset=0.0,
            ),
            RequestSpec(
                request_index=1,
                prompt=make_token_prompt(
                    length=second_input_tokens,
                    vocab_size=vocab_size,
                    special_token_ids=special_token_ids,
                    rng=rng,
                ),
                input_tokens=second_input_tokens,
                output_tokens=second_output_tokens,
                scheduled_offset=0.5,
            ),
        ]

    specs: list[RequestSpec] = []

    for request_index in range(num_requests):
        input_tokens, output_tokens = sample_request_lengths(
            workload,
            rng,
        )

        validate_lengths(
            input_tokens,
            output_tokens,
            max_model_len,
        )

        prompt = make_token_prompt(
            length=input_tokens,
            vocab_size=vocab_size,
            special_token_ids=special_token_ids,
            rng=rng,
        )

        specs.append(
            RequestSpec(
                request_index=request_index,
                prompt=prompt,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        )

    return specs


async def run_fixed_concurrency(
    specs: list[RequestSpec],
    concurrency: int,
    send: Callable[[RequestSpec], Awaitable[ResultT]],
) -> list[ResultT]:
    """Closed-loop：一个请求完成后 worker 才取下一个请求。"""

    if concurrency <= 0:
        raise ValueError("concurrency must be greater than 0")

    work_queue: asyncio.Queue[RequestSpec] = asyncio.Queue()

    for spec in specs:
        work_queue.put_nowait(spec)

    results: list[ResultT] = []

    async def worker() -> None:
        while True:
            try:
                spec = work_queue.get_nowait()
            except asyncio.QueueEmpty:
                return

            try:
                result = await send(spec)
                results.append(result)
            finally:
                work_queue.task_done()

    workers = [
        asyncio.create_task(worker())
        for _ in range(min(concurrency, len(specs)))
    ]

    await asyncio.gather(*workers)

    return results


async def run_poisson(
    specs: list[RequestSpec],
    request_rate: float,
    seed: int,
    send: Callable[[RequestSpec], Awaitable[ResultT]],
) -> list[ResultT]:
    """Open-loop：请求按照 Poisson process 持续到达。"""

    if request_rate <= 0:
        raise ValueError("request_rate must be greater than 0")

    rng = random.Random(seed)

    start_time = perf_counter()
    target_offset = 0.0
    tasks: list[asyncio.Task[ResultT]] = []

    for spec in specs:
        # expovariate 参数是每秒请求数。
        interval = rng.expovariate(request_rate)
        target_offset += interval

        # 使用绝对目标时间，避免多次 sleep 的误差累积。
        target_time = start_time + target_offset
        delay = target_time - perf_counter()

        if delay > 0:
            await asyncio.sleep(delay)

        tasks.append(
            asyncio.create_task(send(spec))
        )

    return await asyncio.gather(*tasks)


async def run_scheduled(
    specs: list[RequestSpec],
    send: Callable[[RequestSpec], Awaitable[ResultT]],
) -> list[ResultT]:
    """按照 RequestSpec.scheduled_offset 提交请求。"""

    start_time = perf_counter()
    tasks: list[asyncio.Task[ResultT]] = []

    ordered_specs = sorted(
        specs,
        key=lambda spec: spec.scheduled_offset,
    )

    for spec in ordered_specs:
        target_time = start_time + spec.scheduled_offset
        delay = target_time - perf_counter()

        if delay > 0:
            await asyncio.sleep(delay)

        tasks.append(
            asyncio.create_task(send(spec))
        )

    return await asyncio.gather(*tasks)