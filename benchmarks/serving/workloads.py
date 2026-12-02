import asyncio
import random
import hashlib
import json
import math
from pathlib import Path
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter
from typing import TypeVar


ResultT = TypeVar("ResultT")


@dataclass(frozen=True)
class RequestSpec:
    # Request index within this benchmark run.
    request_index: int

    # Either text or an exact-length list of token IDs.
    prompt: str | list[int]

    # Exact number of input tokens.
    input_tokens: int

    # Maximum requested output length.
    output_tokens: int

    # Planned submission time relative to the benchmark start.
    # Primarily used by the hol_blocking workload.
    scheduled_offset: float = 0.0


def load_request_manifest(path, max_model_len: int, vocab_size: int):
    """Load all frozen requests in file order, without sampling or truncation."""
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    specs = []
    sources = []
    # Split on LF only: prompt_text can contain Unicode line separators.
    for line_number, line in enumerate(raw.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected an object")
            index = row["request_index"]
            if type(index) is not int or index != len(specs):
                raise ValueError("request_index must be consecutive from zero")
            prompt = row["prompt"]
            if not isinstance(prompt, list) or not prompt:
                raise ValueError("prompt must be a nonempty token ID list")
            if any(type(t) is not int or not 0 <= t < vocab_size for t in prompt):
                raise ValueError("prompt contains an invalid token ID")
            inputs, outputs = row["input_tokens"], row["output_tokens"]
            if type(inputs) is not int or type(outputs) is not int:
                raise ValueError("token lengths must be integers")
            if inputs != len(prompt):
                raise ValueError("input_tokens does not match prompt length")
            validate_lengths(inputs, outputs, max_model_len)
            if "total_tokens" in row and row["total_tokens"] != inputs + outputs:
                raise ValueError("total_tokens does not match input + output")
            offset = row.get("scheduled_offset", 0.0)
            if type(offset) not in (int, float) or not math.isfinite(offset) or offset < 0:
                raise ValueError("scheduled_offset must be finite and nonnegative")
            specs.append(RequestSpec(index, prompt, inputs, outputs, float(offset)))
            sources.append({"request_index": index,
                            "source_index": row.get("source_index"),
                            "source_id": row.get("source_id")})
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}: line {line_number}: {exc}") from exc
    if not specs:
        raise ValueError(f"{path}: manifest contains no requests")
    return specs, {
        "path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
        "num_requests": len(specs), "sources": sources,
        "policy": "all rows in file order; exact token IDs; no resampling or truncation",
    }


def make_token_prompt(
    length: int,
    vocab_size: int,
    special_token_ids: set[int],
    rng: random.Random,
) -> list[int]:
    """Create a deterministic exact-length prompt without special tokens."""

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
    """Sample input and output lengths for a workload type."""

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
        # Sample every request independently: about 80% chat and 20% RAG.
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
    """Build a reproducible list of synthetic requests."""

    if num_requests <= 0:
        raise ValueError("num_requests must be greater than 0")

    rng = random.Random(seed)

    if workload == "hol_blocking":
        # Request 0: short prompt and long decode.
        first_input_tokens = 128
        first_output_tokens = 512

        # Request 1: long prompt arriving 0.5 seconds later.
        second_input_tokens = 1792
        second_output_tokens = 32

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
    """Run closed-loop workers that replace requests after completion."""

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
    """Run open-loop arrivals following a Poisson process."""

    if request_rate <= 0:
        raise ValueError("request_rate must be greater than 0")

    rng = random.Random(seed)

    start_time = perf_counter()
    target_offset = 0.0
    tasks: list[asyncio.Task[ResultT]] = []

    for spec in specs:
        # expovariate takes the mean request rate per second.
        interval = rng.expovariate(request_rate)
        target_offset += interval

        # Use absolute target times to prevent cumulative sleep drift.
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
    """Submit requests according to RequestSpec.scheduled_offset."""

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
