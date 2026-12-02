import argparse
import asyncio

import httpx
from transformers import AutoTokenizer

from benchmarks.serving.client import RequestResult
from benchmarks.serving.client import send_request
from benchmarks.serving.workloads import RequestSpec
from benchmarks.serving.workloads import build_workload
from benchmarks.serving.workloads import load_request_manifest
from benchmarks.serving.workloads import run_fixed_concurrency
from benchmarks.serving.workloads import run_poisson
from benchmarks.serving.workloads import run_scheduled

from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from benchmarks.serving.metrics import build_summary
from benchmarks.serving.metrics import get_environment_info
from benchmarks.serving.metrics import get_git_info
from benchmarks.serving.metrics import make_run_directory
from benchmarks.serving.metrics import poll_metrics
from benchmarks.serving.metrics import save_benchmark_results


def request_client_limits(concurrency: int) -> httpx.Limits:
    """Keep HTTP connection pooling out of the server concurrency limit."""

    return httpx.Limits(
        max_connections=max(100, concurrency + 8),
        max_keepalive_connections=max(20, concurrency),
    )


def format_metric(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value:.3f} ms"


def print_result(result: RequestResult) -> None:
    print()
    print("Single-request serving benchmark")
    print("--------------------------------")
    print(f"success:                 {result.success}")
    print(f"status code:             {result.status_code}")
    print(f"request id:              {result.request_id}")
    print(f"input tokens:            {result.input_tokens}")
    print(
        "requested output tokens: "
        f"{result.requested_output_tokens}"
    )
    print(f"actual output tokens:    {result.output_tokens}")
    print(f"finish reason:           {result.finish_reason}")
    print(f"TTFT:                    {format_metric(result.ttft_ms)}")
    print(f"TPOT:                    {format_metric(result.tpot_ms)}")
    print(f"E2E:                     {format_metric(result.e2e_ms)}")

    print("ITL:")

    if result.itl_ms:
        for index, value in enumerate(
            result.itl_ms,
            start=1,
        ):
            print(f"  token gap {index}: {value:.3f} ms")
    else:
        print("  N/A")

    if result.server_timing is not None:
        print("server timing:")

        for name, value in result.server_timing.items():
            print(f"  {name}: {value}")

    if result.error is not None:
        print(f"error:                    {result.error}")

def print_compact_results(
    results: list[RequestResult],
) -> None:
    results = sorted(
        results,
        key=lambda result: result.request_index,
    )

    print()
    print("request  success  input  output  TTFT(ms)  E2E(ms)")

    for result in results:
        ttft = (
            f"{result.ttft_ms:.2f}"
            if result.ttft_ms is not None
            else "N/A"
        )
        e2e = (
            f"{result.e2e_ms:.2f}"
            if result.e2e_ms is not None
            else "N/A"
        )

        print(
            f"{result.request_index:<8} "
            f"{str(result.success):<8} "
            f"{result.input_tokens:<6} "
            f"{result.output_tokens:<7} "
            f"{ttft:<9} "
            f"{e2e}"
        )

        if result.error is not None:
            print(f"  error: {result.error}")

    successful = sum(
        1 for result in results if result.success
    )

    print()
    print(f"total requests:      {len(results)}")
    print(f"successful requests: {successful}")
    print(f"failed requests:     {len(results) - successful}")

def format_number(
    value: float | None,
    digits: int = 3,
) -> str:
    if value is None:
        return "N/A"

    return f"{value:.{digits}f}"


def print_summary(
    summary: dict[str, Any],
) -> None:
    print()
    print("Serving benchmark summary")
    print("-------------------------")

    requests = summary["requests"]
    throughput = summary["throughput"]
    latency = summary["latency_ms"]

    print(f"total requests:      {requests['total']}")
    print(f"successful requests: {requests['successful']}")
    print(f"failed requests:     {requests['failed']}")
    print(
        "success rate:       "
        f"{requests['success_rate'] * 100:.2f}%"
    )
    print(
        "duration:           "
        f"{format_number(summary['duration_s'])} s"
    )
    print(
        "request throughput: "
        f"{format_number(throughput['requests_per_second'])} req/s"
    )
    print(
        "input throughput:   "
        f"{format_number(throughput['input_tokens_per_second'])} tok/s"
    )
    print(
        "output throughput:  "
        f"{format_number(throughput['output_tokens_per_second'])} tok/s"
    )

    print()
    print(
        "metric                 mean       p50       p95"
        "       p99       max"
    )

    metric_names = [
        ("TTFT", "ttft"),
        ("TPOT", "tpot"),
        ("E2E", "e2e"),
        ("ITL all tokens", "all_token_itl"),
        (
            "ITL per-request",
            "per_request_mean_itl",
        ),
    ]

    for display_name, key in metric_names:
        stats = latency[key]

        print(
            f"{display_name:<21} "
            f"{format_number(stats['mean']):>9} "
            f"{format_number(stats['p50']):>9} "
            f"{format_number(stats['p95']):>9} "
            f"{format_number(stats['p99']):>9} "
            f"{format_number(stats['max']):>9}"
        )


async def main_async(
    args: argparse.Namespace,
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
    )

    manifest_metadata = None
    if args.request_manifest:
        if args.mode == "single":
            raise ValueError("--request-manifest cannot be used in single mode")
        specs, manifest_metadata = load_request_manifest(
            args.request_manifest, args.max_model_len, len(tokenizer),
        )
        print(f"Loaded {len(specs)} fixed requests; manifest SHA256: "
              f"{manifest_metadata['sha256']}")

    repo_root = Path(__file__).resolve().parents[2]

    metrics_samples: list[dict[str, Any]] = []
    metrics_stop_event = asyncio.Event()
    metrics_origin_time = perf_counter()

    # Use separate clients so metrics polling does not occupy request
    # connections.
    async with (
        httpx.AsyncClient(
            trust_env=False,
            limits=request_client_limits(args.concurrency),
        ) as request_client,
        httpx.AsyncClient(
            trust_env=False,
        ) as metrics_client,
    ):
        metrics_task = asyncio.create_task(
            poll_metrics(
                client=metrics_client,
                metrics_url=args.metrics_url,
                stop_event=metrics_stop_event,
                samples=metrics_samples,
                origin_time=metrics_origin_time,
                interval=args.metrics_interval,
            )
        )

        try:
            if args.mode == "single":
                input_token_ids = tokenizer.encode(
                    args.prompt
                )

                result = await send_request(
                    client=request_client,
                    url=args.url,
                    request_index=0,
                    prompt=args.prompt,
                    input_tokens=len(input_token_ids),
                    output_tokens=args.max_tokens,
                    ignore_eos=args.ignore_eos,
                )

                results = [result]
                workload_input_lengths = [
                    len(input_token_ids)
                ]
                workload_output_lengths = [
                    args.max_tokens
                ]

            else:
                if manifest_metadata is None:
                    specs = build_workload(
                    workload=args.workload,
                    num_requests=args.num_requests,
                    seed=args.seed,
                    vocab_size=tokenizer.vocab_size,
                    special_token_ids=set(
                        tokenizer.all_special_ids
                    ),
                    max_model_len=args.max_model_len,
                    )

                workload_input_lengths = [
                    spec.input_tokens
                    for spec in specs
                ]
                workload_output_lengths = [
                    spec.output_tokens
                    for spec in specs
                ]

                async def send(
                    spec: RequestSpec,
                ) -> RequestResult:
                    return await send_request(
                        client=request_client,
                        url=args.url,
                        request_index=spec.request_index,
                        prompt=spec.prompt,
                        input_tokens=spec.input_tokens,
                        output_tokens=spec.output_tokens,
                        ignore_eos=args.ignore_eos,
                    )

                if args.mode == "fixed-concurrency":
                    results = await run_fixed_concurrency(
                        specs=specs,
                        concurrency=args.concurrency,
                        send=send,
                    )

                elif args.mode == "poisson":
                    results = await run_poisson(
                        specs=specs,
                        request_rate=args.request_rate,
                        seed=args.seed + 1,
                        send=send,
                    )

                elif args.mode == "scheduled":
                    results = await run_scheduled(
                        specs=specs,
                        send=send,
                    )

                else:
                    raise ValueError(
                        f"unsupported mode: {args.mode}"
                    )

        finally:
            # Stop metrics polling on both success and failure.
            metrics_stop_event.set()
            await metrics_task

    results = sorted(
        results,
        key=lambda result: result.request_index,
    )

    summary = build_summary(results)

    if args.mode == "single":
        print_result(results[0])
    else:
        print_compact_results(results)

    print_summary(summary)

    if args.mode == "poisson":
        run_label = (
            f"poisson-{args.request_rate:g}rps"
        )
    elif args.mode == "fixed-concurrency":
        run_label = (
            f"fixed-concurrency-{args.concurrency}"
        )
    elif args.mode == "scheduled":
        run_label = "scheduled-manifest" if manifest_metadata else "scheduled-hol-blocking"
    else:
        run_label = "single"

    output_directory = make_run_directory(
        output_root=Path(args.output_dir),
        run_label=run_label,
    )

    server_metrics = next(
        (
            sample
            for sample in reversed(metrics_samples)
            if "enable_chunked_prefill" in sample
        ),
        {},
    )

    config = {
        "created_at": datetime.now().astimezone().isoformat(),
        "git": get_git_info(repo_root),
        "environment": get_environment_info(),
        "benchmark": {
            "url": args.url,
            "metrics_url": args.metrics_url,
            "model": args.model,
            "mode": args.mode,
            "workload": "manifest" if manifest_metadata else args.workload,
            "request_manifest": manifest_metadata,
            "num_requests": (
                1
                if args.mode == "single"
                else len(results)
            ),
            "concurrency": (
                args.concurrency
                if args.mode == "fixed-concurrency"
                else None
            ),
            "request_rate": (
                args.request_rate
                if args.mode == "poisson"
                else None
            ),
            "seed": args.seed,
            "max_model_len": args.max_model_len,
            "ignore_eos": args.ignore_eos,
            "metrics_interval": args.metrics_interval,
        },
        "workload": {
            "input_tokens_min": min(
                workload_input_lengths
            ),
            "input_tokens_max": max(
                workload_input_lengths
            ),
            "output_tokens_min": min(
                workload_output_lengths
            ),
            "output_tokens_max": max(
                workload_output_lengths
            ),
        },
        "server": {
            "startup_args": args.server_args,
            "chunked_prefill_version": server_metrics.get("chunked_prefill_version"),
            "enable_chunked_prefill": (
                server_metrics.get(
                    "enable_chunked_prefill"
                )
            ),
            "prefill_chunk_size": (
                server_metrics.get(
                    "prefill_chunk_size"
                )
            ),
        },
    }

    save_benchmark_results(
        output_directory=output_directory,
        config=config,
        summary=summary,
        results=results,
        metrics_samples=metrics_samples,
    )

    print()
    print(f"Results saved to: {output_directory}")

    if any(not result.success for result in results):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NanoServe serving benchmark.",
    )

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/v1/completions",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Local model path used for tokenization.",
    )
    parser.add_argument(
        "--mode",
        choices=[
            "single",
            "fixed-concurrency",
            "poisson",
            "scheduled",
        ],
        default="single",
    )
    parser.add_argument(
        "--workload",
        choices=[
            "chat",
            "rag",
            "mixed",
            "hol_blocking",
        ],
        default="chat",
    )
    parser.add_argument(
        "--request-manifest",
        help=("JSONL frozen token-ID requests. Uses every row in file order; "
              "overrides --workload and --num-requests. No resampling or truncation."),
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--request-rate",
        type=float,
        default=1.0,
        help="Average requests per second in poisson mode.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=2048,
    )

    # Used by single-request mode.
    parser.add_argument(
        "--prompt",
        default="Write a short story about CUDA.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--ignore-eos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Generate exactly max_tokens for controlled workloads. "
            "Use --no-ignore-eos for natural EOS termination."
        ),
    )

    parser.add_argument(
        "--metrics-url",
        default="http://127.0.0.1:8000/metrics",
    )
    parser.add_argument(
        "--metrics-interval",
        type=float,
        default=0.1,
        help="Metrics polling interval in seconds.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results/serving",
    )
    parser.add_argument(
        "--server-args",
        default="",
        help=(
            "Server startup arguments recorded in config.json. "
            "This value is metadata only."
        ),
    )

    args = parser.parse_args()

    if args.num_requests <= 0:
        parser.error("--num-requests must be greater than 0")

    if args.concurrency <= 0:
        parser.error("--concurrency must be greater than 0")

    if args.request_rate <= 0:
        parser.error("--request-rate must be greater than 0")

    if args.max_tokens <= 0:
        parser.error("--max-tokens must be greater than 0")

    if args.request_manifest and args.mode == "single":
        parser.error("--request-manifest requires a non-single mode")

    if not args.request_manifest and args.workload == "hol_blocking":
        if args.mode != "scheduled":
            parser.error(
                "hol_blocking must use --mode scheduled"
            )

    if not args.request_manifest and args.mode == "scheduled":
        if args.workload != "hol_blocking":
            parser.error(
                "scheduled mode currently requires "
                "--workload hol_blocking"
            )

    if args.metrics_interval <= 0:
        parser.error(
            "--metrics-interval must be greater than 0"
        )

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
