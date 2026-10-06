import argparse
import asyncio

import httpx
from transformers import AutoTokenizer

from benchmarks.serving.client import RequestResult
from benchmarks.serving.client import send_request
from benchmarks.serving.workloads import RequestSpec
from benchmarks.serving.workloads import build_workload
from benchmarks.serving.workloads import run_fixed_concurrency
from benchmarks.serving.workloads import run_poisson
from benchmarks.serving.workloads import run_scheduled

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


async def main_async(args: argparse.Namespace) -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
    )

    # The benchmark normally targets a local NanoServe instance. Ignore
    # HTTP_PROXY/HTTPS_PROXY so that 127.0.0.1 is never routed through a
    # desktop proxy, which can otherwise turn a healthy local response into
    # a misleading 502 Bad Gateway.
    async with httpx.AsyncClient(trust_env=False) as client:
        if args.mode == "single":
            input_token_ids = tokenizer.encode(args.prompt)

            result = await send_request(
                client=client,
                url=args.url,
                request_index=0,
                prompt=args.prompt,
                input_tokens=len(input_token_ids),
                output_tokens=args.max_tokens,
            )

            print_result(result)

            if not result.success:
                raise SystemExit(1)

            return

        specs = build_workload(
            workload=args.workload,
            num_requests=args.num_requests,
            seed=args.seed,
            vocab_size=tokenizer.vocab_size,
            special_token_ids=set(tokenizer.all_special_ids),
            max_model_len=args.max_model_len,
        )

        async def send(spec: RequestSpec) -> RequestResult:
            return await send_request(
                client=client,
                url=args.url,
                request_index=spec.request_index,
                prompt=spec.prompt,
                input_tokens=spec.input_tokens,
                output_tokens=spec.output_tokens,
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
            if args.workload != "hol_blocking":
                raise ValueError(
                    "scheduled mode currently requires "
                    "--workload hol_blocking"
                )

            results = await run_scheduled(
                specs=specs,
                send=send,
            )

        else:
            raise ValueError(f"unsupported mode: {args.mode}")

    print_compact_results(results)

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

    # single 模式使用。
    parser.add_argument(
        "--prompt",
        default="Write a short story about CUDA.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16,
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

    if args.workload == "hol_blocking":
        if args.mode != "scheduled":
            parser.error(
                "hol_blocking must use --mode scheduled"
            )

    if args.mode == "scheduled":
        if args.workload != "hol_blocking":
            parser.error(
                "scheduled mode currently requires "
                "--workload hol_blocking"
            )

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
