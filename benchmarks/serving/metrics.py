import asyncio
import csv
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
import numpy as np
import torch

from benchmarks.serving.client import RequestResult


def percentiles(
    values: list[float],
) -> dict[str, int | float | None]:
    """Compute common statistics for a list of values."""

    if not values:
        return {
            "count": 0,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }

    array = np.asarray(values, dtype=np.float64)

    return {
        "count": len(values),
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def build_summary(
    results: list[RequestResult],
) -> dict[str, Any]:
    """Compute latency, throughput, and success metrics."""

    successful = [
        result
        for result in results
        if result.success
    ]

    ttft_values = [
        result.ttft_ms
        for result in successful
        if result.ttft_ms is not None
    ]

    tpot_values = [
        result.tpot_ms
        for result in successful
        if result.tpot_ms is not None
    ]

    e2e_values = [
        result.e2e_ms
        for result in successful
        if result.e2e_ms is not None
    ]

    # Pool all token gaps. Longer outputs contribute more samples.
    all_token_itl_values = [
        itl
        for result in successful
        for itl in result.itl_ms
    ]

    # Average each request first so that every request has equal weight.
    per_request_mean_itl_values = [
        float(np.mean(result.itl_ms))
        for result in successful
        if result.itl_ms
    ]

    arrival_times = [
        result.t_arrival
        for result in results
        if result.t_arrival is not None
    ]

    finished_times = [
        result.t_finished
        for result in results
        if result.t_finished is not None
    ]

    benchmark_start = (
        min(arrival_times)
        if arrival_times
        else None
    )

    benchmark_end = (
        max(finished_times)
        if finished_times
        else None
    )

    duration_s: float | None = None

    if (
        benchmark_start is not None
        and benchmark_end is not None
        and benchmark_end > benchmark_start
    ):
        duration_s = benchmark_end - benchmark_start

    successful_requests = len(successful)
    total_requests = len(results)
    failed_requests = total_requests - successful_requests

    total_input_tokens = sum(
        result.input_tokens
        for result in successful
    )

    total_output_tokens = sum(
        result.output_tokens
        for result in successful
    )

    if duration_s is not None:
        request_throughput = successful_requests / duration_s
        input_throughput = total_input_tokens / duration_s
        output_throughput = total_output_tokens / duration_s
    else:
        request_throughput = None
        input_throughput = None
        output_throughput = None

    success_rate = (
        successful_requests / total_requests
        if total_requests > 0
        else 0.0
    )

    return {
        "requests": {
            "total": total_requests,
            "successful": successful_requests,
            "failed": failed_requests,
            "success_rate": success_rate,
        },
        "tokens": {
            "input": total_input_tokens,
            "output": total_output_tokens,
        },
        "duration_s": duration_s,
        "throughput": {
            "requests_per_second": request_throughput,
            "input_tokens_per_second": input_throughput,
            "output_tokens_per_second": output_throughput,
        },
        "latency_ms": {
            "ttft": percentiles(ttft_values),
            "tpot": percentiles(tpot_values),
            "e2e": percentiles(e2e_values),
            "all_token_itl": percentiles(
                all_token_itl_values
            ),
            "per_request_mean_itl": percentiles(
                per_request_mean_itl_values
            ),
        },
    }


async def poll_metrics(
    client: httpx.AsyncClient,
    metrics_url: str,
    stop_event: asyncio.Event,
    samples: list[dict[str, Any]],
    origin_time: float,
    interval: float = 0.1,
) -> None:
    """Poll the server metrics endpoint until stop_event is set."""

    if interval <= 0:
        raise ValueError("metrics interval must be greater than 0")

    while True:
        try:
            response = await client.get(
                metrics_url,
                timeout=5.0,
            )
            response.raise_for_status()

            sample = {
                "offset_s": perf_counter() - origin_time,
                **response.json(),
            }

        except Exception as exc:
            # A metrics sampling failure must not stop the benchmark.
            sample = {
                "offset_s": perf_counter() - origin_time,
                "metrics_error": (
                    f"{type(exc).__name__}: {exc}"
                ),
            }

        samples.append(sample)

        # Keep this final sample after stop_event is set.
        if stop_event.is_set():
            break

        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=interval,
            )
        except asyncio.TimeoutError:
            pass


def _request_record(
    result: RequestResult,
    benchmark_start: float | None,
) -> dict[str, Any]:
    """Build one complete requests.json record."""

    token_offsets_s = None

    if benchmark_start is not None:
        token_offsets_s = [
            timestamp - benchmark_start
            for timestamp in result.token_timestamps
        ]

    arrival_offset_s = None
    finish_offset_s = None

    if (
        benchmark_start is not None
        and result.t_arrival is not None
    ):
        arrival_offset_s = (
            result.t_arrival - benchmark_start
        )

    if (
        benchmark_start is not None
        and result.t_finished is not None
    ):
        finish_offset_s = (
            result.t_finished - benchmark_start
        )

    return {
        "request_index": result.request_index,
        "request_id": result.request_id,
        "success": result.success,
        "status_code": result.status_code,
        "error": result.error,
        "finish_reason": result.finish_reason,

        "input_tokens": result.input_tokens,
        "requested_output_tokens": (
            result.requested_output_tokens
        ),
        "output_tokens": result.output_tokens,
        "token_ids": result.token_ids,

        "ttft_ms": result.ttft_ms,
        "tpot_ms": result.tpot_ms,
        "e2e_ms": result.e2e_ms,
        "itl_ms": result.itl_ms,

        "t_arrival": result.t_arrival,
        "t_response_headers": result.t_response_headers,
        "token_timestamps": result.token_timestamps,
        "t_finished": result.t_finished,

        "arrival_offset_s": arrival_offset_s,
        "token_offsets_s": token_offsets_s,
        "finish_offset_s": finish_offset_s,

        "server_timing": result.server_timing,
    }


def _request_csv_record(
    result: RequestResult,
    benchmark_start: float | None,
) -> dict[str, Any]:
    """Build one requests.csv row."""

    arrival_offset_s = None
    finish_offset_s = None

    if (
        benchmark_start is not None
        and result.t_arrival is not None
    ):
        arrival_offset_s = (
            result.t_arrival - benchmark_start
        )

    if (
        benchmark_start is not None
        and result.t_finished is not None
    ):
        finish_offset_s = (
            result.t_finished - benchmark_start
        )

    itl_summary = percentiles(result.itl_ms)

    return {
        "request_index": result.request_index,
        "request_id": result.request_id,
        "input_tokens": result.input_tokens,
        "requested_output_tokens": (
            result.requested_output_tokens
        ),
        "output_tokens": result.output_tokens,
        "success": result.success,
        "status_code": result.status_code,
        "error": result.error,
        "finish_reason": result.finish_reason,

        "ttft_ms": result.ttft_ms,
        "tpot_ms": result.tpot_ms,
        "e2e_ms": result.e2e_ms,
        "mean_itl_ms": itl_summary["mean"],
        "p99_itl_ms": itl_summary["p99"],

        "arrival_offset_s": arrival_offset_s,
        "finish_offset_s": finish_offset_s,
    }


def get_git_info(
    repo_root: Path,
) -> dict[str, Any]:
    """Read the current Git commit and worktree status."""

    try:
        commit_result = subprocess.run(
            [
                "git",
                "rev-parse",
                "HEAD",
            ],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )

        status_result = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
            ],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )

        status_text = status_result.stdout.strip()

        return {
            "commit": commit_result.stdout.strip(),
            "dirty": bool(status_text),
            "status": (
                status_text.splitlines()
                if status_text
                else []
            ),
        }

    except Exception as exc:
        return {
            "commit": None,
            "dirty": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def get_environment_info() -> dict[str, Any]:
    """Collect Python, PyTorch, CUDA, and GPU information."""

    nvidia_smi_output = None

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        nvidia_smi_output = result.stdout.strip().splitlines()

    except Exception:
        # Keep the value as None when nvidia-smi is unavailable.
        pass

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "gpu": nvidia_smi_output,
    }


def make_run_directory(
    output_root: Path,
    run_label: str,
) -> Path:
    """Create a unique output directory for this benchmark run."""

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_name = f"{timestamp}-{run_label}"

    run_directory = output_root / base_name
    suffix = 1

    while run_directory.exists():
        run_directory = output_root / (
            f"{base_name}-{suffix}"
        )
        suffix += 1

    run_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_directory


def save_benchmark_results(
    output_directory: Path,
    config: dict[str, Any],
    summary: dict[str, Any],
    results: list[RequestResult],
    metrics_samples: list[dict[str, Any]],
) -> None:
    """Save config, summary, per-request data, and metrics samples."""

    arrival_times = [
        result.t_arrival
        for result in results
        if result.t_arrival is not None
    ]

    benchmark_start = (
        min(arrival_times)
        if arrival_times
        else None
    )

    request_records = [
        _request_record(result, benchmark_start)
        for result in sorted(
            results,
            key=lambda item: item.request_index,
        )
    ]

    request_csv_records = [
        _request_csv_record(result, benchmark_start)
        for result in sorted(
            results,
            key=lambda item: item.request_index,
        )
    ]

    with (output_directory / "config.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=2,
        )

    with (output_directory / "summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    with (output_directory / "requests.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            request_records,
            file,
            ensure_ascii=False,
            indent=2,
        )

    request_fieldnames = [
        "request_index",
        "request_id",
        "input_tokens",
        "requested_output_tokens",
        "output_tokens",
        "success",
        "status_code",
        "error",
        "finish_reason",
        "ttft_ms",
        "tpot_ms",
        "e2e_ms",
        "mean_itl_ms",
        "p99_itl_ms",
        "arrival_offset_s",
        "finish_offset_s",
    ]

    with (output_directory / "requests.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=request_fieldnames,
        )
        writer.writeheader()
        writer.writerows(request_csv_records)

    # Server versions may expose different fields, so collect columns
    # dynamically from every sample.
    metrics_fieldnames = ["offset_s"]

    extra_metric_names = sorted({
        key
        for sample in metrics_samples
        for key in sample
        if key != "offset_s"
    })

    metrics_fieldnames.extend(extra_metric_names)

    with (
        output_directory / "metrics_timeseries.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=metrics_fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(metrics_samples)
