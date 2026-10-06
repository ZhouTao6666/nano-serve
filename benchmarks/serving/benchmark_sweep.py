import argparse
import csv
import json
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def aggregate_values(
    values: list[float],
) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "values": [],
            "mean": None,
            "std": None,
        }

    return {
        "count": len(values),
        "values": values,
        "mean": statistics.mean(values),
        "std": (
            statistics.stdev(values)
            if len(values) > 1
            else None
        ),
    }


def read_queue_metrics(
    run_directory: Path,
) -> dict[str, float | None]:
    metrics_path = (
        run_directory / "metrics_timeseries.csv"
    )

    if not metrics_path.exists():
        return {
            "waiting_requests_p95": None,
            "waiting_requests_max": None,
        }

    waiting_values: list[float] = []

    with metrics_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            raw_value = row.get("waiting_requests")

            if raw_value in (None, ""):
                continue

            try:
                waiting_values.append(float(raw_value))
            except ValueError:
                continue

    if not waiting_values:
        return {
            "waiting_requests_p95": None,
            "waiting_requests_max": None,
        }

    array = np.asarray(
        waiting_values,
        dtype=np.float64,
    )

    return {
        "waiting_requests_p95": float(
            np.percentile(array, 95)
        ),
        "waiting_requests_max": float(array.max()),
    }


def load_run(
    run_directory: Path,
) -> dict[str, Any]:
    config_path = run_directory / "config.json"
    summary_path = run_directory / "summary.json"

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = json.load(file)

    with summary_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        summary = json.load(file)

    queue_metrics = read_queue_metrics(
        run_directory
    )

    return {
        "directory": str(run_directory),
        "config": config,
        "summary": summary,
        "queue": queue_metrics,
    }


def matches_sweep(
    run: dict[str, Any],
    model: str,
    workload: str,
    num_requests: int,
    seed: int,
    request_rates: list[float],
) -> bool:
    benchmark = run["config"].get(
        "benchmark",
        {},
    )

    if benchmark.get("mode") != "poisson":
        return False

    if benchmark.get("model") != model:
        return False

    if benchmark.get("workload") != workload:
        return False

    if benchmark.get("num_requests") != num_requests:
        return False

    if benchmark.get("seed") != seed:
        return False

    request_rate = benchmark.get("request_rate")

    if request_rate is None:
        return False

    return any(
        abs(float(request_rate) - expected) < 1e-9
        for expected in request_rates
    )


def extract_metric(
    run: dict[str, Any],
    metric_name: str,
) -> float | None:
    summary = run["summary"]

    if metric_name == "ttft_p99_ms":
        return summary["latency_ms"]["ttft"]["p99"]

    if metric_name == "tpot_p99_ms":
        return summary["latency_ms"]["tpot"]["p99"]

    if metric_name == "e2e_p99_ms":
        return summary["latency_ms"]["e2e"]["p99"]

    if metric_name == "output_throughput":
        return summary["throughput"][
            "output_tokens_per_second"
        ]

    if metric_name == "request_throughput":
        return summary["throughput"][
            "requests_per_second"
        ]

    if metric_name == "waiting_requests_p95":
        return run["queue"]["waiting_requests_p95"]

    if metric_name == "waiting_requests_max":
        return run["queue"]["waiting_requests_max"]

    raise ValueError(
        f"unsupported metric: {metric_name}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate repeated Poisson benchmark runs."
        ),
    )

    parser.add_argument(
        "--results-root",
        default="benchmarks/results/serving",
    )
    parser.add_argument(
        "--model",
        required=True,
    )
    parser.add_argument(
        "--workload",
        default="mixed",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--request-rates",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 4.0, 8.0],
    )
    parser.add_argument(
        "--output",
        default=None,
    )

    args = parser.parse_args()

    results_root = Path(args.results_root)

    candidate_directories = sorted({
        path.parent
        for path in results_root.rglob("summary.json")
        if (path.parent / "config.json").exists()
    })

    runs = [
        load_run(directory)
        for directory in candidate_directories
    ]

    matching_runs = [
        run
        for run in runs
        if matches_sweep(
            run=run,
            model=args.model,
            workload=args.workload,
            num_requests=args.num_requests,
            seed=args.seed,
            request_rates=args.request_rates,
        )
    ]

    metric_names = [
        "ttft_p99_ms",
        "tpot_p99_ms",
        "e2e_p99_ms",
        "output_throughput",
        "request_throughput",
        "waiting_requests_p95",
        "waiting_requests_max",
    ]

    groups = []

    for request_rate in args.request_rates:
        rate_runs = [
            run
            for run in matching_runs
            if abs(
                float(
                    run["config"]["benchmark"][
                        "request_rate"
                    ]
                )
                - request_rate
            ) < 1e-9
        ]

        # If more runs exist, use the most recent num_runs.
        rate_runs = sorted(
            rate_runs,
            key=lambda run: run["directory"],
        )[-args.num_runs:]

        if len(rate_runs) < args.num_runs:
            print(
                f"request_rate={request_rate:g}: "
                f"found {len(rate_runs)}/{args.num_runs} runs"
            )
            continue

        aggregated_metrics = {}

        for metric_name in metric_names:
            values = [
                value
                for run in rate_runs
                if (
                    value := extract_metric(
                        run,
                        metric_name,
                    )
                ) is not None
            ]

            aggregated_metrics[metric_name] = (
                aggregate_values(values)
            )

        groups.append({
            "request_rate": request_rate,
            "num_runs": len(rate_runs),
            "run_directories": [
                run["directory"]
                for run in rate_runs
            ],
            "metrics": aggregated_metrics,
        })

        print(
            f"request_rate={request_rate:g}: "
            f"aggregated {len(rate_runs)} runs"
        )

    if not groups:
        raise SystemExit(
            "No request rate has enough matching runs."
        )

    environment = None

    if matching_runs:
        environment = matching_runs[0][
            "config"
        ].get("environment")

    sweep_summary = {
        "created_at": (
            datetime.now().astimezone().isoformat()
        ),
        "config": {
            "model": args.model,
            "workload": args.workload,
            "num_requests": args.num_requests,
            "num_runs": args.num_runs,
            "seed": args.seed,
            "request_rates": args.request_rates,
        },
        "environment": environment,
        "groups": groups,
    }

    if args.output is None:
        timestamp = datetime.now().strftime(
            "%Y%m%d-%H%M%S"
        )
        output_path = (
            results_root
            / f"sweep-{timestamp}"
            / "sweep_summary.json"
        )
    else:
        output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            sweep_summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Sweep summary saved to: {output_path}")


if __name__ == "__main__":
    main()