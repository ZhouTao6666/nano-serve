"""Bounded 256-client HOL burst for a small-GPU serving comparison."""

import argparse
import asyncio
import random
from datetime import datetime
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from benchmarks.serving.client import RequestResult, send_request
from benchmarks.serving.metrics import (
    build_summary,
    make_run_directory,
    poll_metrics,
    save_benchmark_results,
)


MODEL = "/home/zhouziye/huggingface/Qwen3-0.6B"
NUM_REQUESTS = 256
NUM_LONG_PROMPTS = 8


def make_prompts(seed: int) -> list[tuple[list[int], int]]:
    rng = random.Random(seed)

    def prompt(length: int) -> list[int]:
        return [rng.randrange(1000, 100000) for _ in range(length)]

    return (
        [(prompt(128), 256)]
        + [(prompt(1792), 1) for _ in range(NUM_LONG_PROMPTS)]
        + [(prompt(16), 1) for _ in range(NUM_REQUESTS - 1 - NUM_LONG_PROMPTS)]
    )


async def run(args: argparse.Namespace) -> None:
    limits = httpx.Limits(
        max_connections=NUM_REQUESTS + 8,
        max_keepalive_connections=NUM_REQUESTS + 8,
    )
    base_url = f"http://127.0.0.1:{args.port}"
    requests = make_prompts(args.seed)
    first_token = asyncio.Event()
    metrics_stop = asyncio.Event()
    metrics_samples: list[dict] = []
    in_flight = 0
    peak_client_tasks = 0

    async with (
        httpx.AsyncClient(trust_env=False, limits=limits) as client,
        httpx.AsyncClient(trust_env=False) as metrics_client,
    ):
        response = await metrics_client.get(f"{base_url}/metrics", timeout=10)
        response.raise_for_status()
        server_before = response.json()

        if server_before["enable_chunked_prefill"] != args.expect_chunked:
            raise RuntimeError("server chunked-prefill setting does not match")
        if (
            args.expect_chunked
            and server_before["prefill_chunk_size"] != args.prefill_chunk_size
        ):
            raise RuntimeError("server prefill chunk size does not match")
        if server_before["waiting_requests"] or server_before["running_requests"]:
            raise RuntimeError("server is not idle before the benchmark")

        warm_rng = random.Random(999)
        for index, length in enumerate((128, 1792)):
            warm_prompt = [warm_rng.randrange(1000, 100000) for _ in range(length)]
            result = await send_request(
                client, f"{base_url}/v1/completions", -index - 1,
                warm_prompt, length, 1, ignore_eos=True,
            )
            if not result.success:
                raise RuntimeError(f"warmup failed: {result.error}")

        async def send(index: int, on_first_token=None) -> RequestResult:
            nonlocal in_flight, peak_client_tasks
            in_flight += 1
            peak_client_tasks = max(peak_client_tasks, in_flight)
            prompt, output_tokens = requests[index]

            try:
                return await send_request(
                    client=client,
                    url=f"{base_url}/v1/completions",
                    request_index=index,
                    prompt=prompt,
                    input_tokens=len(prompt),
                    output_tokens=output_tokens,
                    ignore_eos=True,
                    on_first_token=on_first_token,
                )
            finally:
                in_flight -= 1

        metrics_task = asyncio.create_task(
            poll_metrics(
                client=metrics_client,
                metrics_url=f"{base_url}/metrics",
                stop_event=metrics_stop,
                samples=metrics_samples,
                origin_time=perf_counter(),
                interval=0.1,
            )
        )

        try:
            a_task = asyncio.create_task(send(0, first_token.set))
            first_token_task = asyncio.create_task(first_token.wait())
            done, pending = await asyncio.wait(
                (a_task, first_token_task),
                timeout=120,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not first_token.is_set() or a_task.done():
                raise RuntimeError("A did not enter decode before the burst")
            for task in pending:
                if task is first_token_task:
                    task.cancel()

            tasks = [a_task] + [
                asyncio.create_task(send(index))
                for index in range(1, NUM_REQUESTS)
            ]
            results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=300)
        finally:
            metrics_stop.set()
            await metrics_task

    summary = build_summary(results)
    a = results[0]
    long_requests = results[1:1 + NUM_LONG_PROMPTS]
    a_itl = a.itl_ms
    long_ttft = [result.ttft_ms for result in long_requests]
    samples = [sample for sample in metrics_samples if "peak_running_requests" in sample]

    summary["burst256"] = {
        "peak_client_tasks": peak_client_tasks,
        "peak_running_requests": max(sample["peak_running_requests"] for sample in samples),
        "peak_waiting_requests": max(sample["peak_waiting_requests"] for sample in samples),
        "peak_used_kv_blocks": max(sample["peak_used_kv_blocks"] for sample in samples),
        "a_max_itl_ms": max(a_itl),
        "a_p99_itl_ms": float(np.percentile(a_itl, 99)),
        "long_prompt_mean_ttft_ms": float(np.mean(long_ttft)),
        "long_prompt_p95_ttft_ms": float(np.percentile(long_ttft, 95)),
    }

    output_directory = make_run_directory(
        Path(args.output_dir),
        f"burst256-{args.label}",
    )
    save_benchmark_results(
        output_directory=output_directory,
        config={
            "created_at": datetime.now().astimezone().isoformat(),
            "benchmark": {
                "mode": "triggered_burst",
                "seed": args.seed,
                "model": MODEL,
                "client_requests": NUM_REQUESTS,
                "long_requests": NUM_LONG_PROMPTS,
                "a_input_output": [128, 256],
                "long_input_output": [1792, 1],
                "short_input_output": [16, 1],
                "trigger": "send remaining 255 after A first client token",
            },
            "server": server_before,
        },
        summary=summary,
        results=results,
        metrics_samples=metrics_samples,
    )

    print(f"results: {output_directory}")
    print(f"success: {summary['requests']['successful']}/{NUM_REQUESTS}")
    print(f"peak client tasks: {peak_client_tasks}")
    print(f"peak running: {summary['burst256']['peak_running_requests']}")
    print(f"peak waiting: {summary['burst256']['peak_waiting_requests']}")
    print(f"A max ITL: {summary['burst256']['a_max_itl_ms']:.1f} ms")
    print(f"A p99 ITL: {summary['burst256']['a_p99_itl_ms']:.1f} ms")
    print(f"long mean TTFT: {summary['burst256']['long_prompt_mean_ttft_ms']:.1f} ms")
    print(f"output throughput: {summary['throughput']['output_tokens_per_second']:.1f} tok/s")

    if summary["requests"]["failed"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label", required=True)
    parser.add_argument("--expect-chunked", action="store_true")
    parser.add_argument("--prefill-chunk-size", type=int, default=1024)
    parser.add_argument("--output-dir", default="benchmarks/results/serving")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
