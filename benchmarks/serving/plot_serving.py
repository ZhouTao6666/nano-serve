import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def load_json(path: Path) -> Any:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def environment_gpu_name(
    environment: dict | None,
) -> str:
    if not environment:
        return "unknown GPU"

    gpu = environment.get("gpu")

    if isinstance(gpu, list) and gpu:
        return str(gpu[0])

    if gpu:
        return str(gpu)

    return "unknown GPU"


def make_subtitle(
    sweep: dict[str, Any],
) -> str:
    config = sweep["config"]
    gpu_name = environment_gpu_name(
        sweep.get("environment")
    )

    return (
        f"model={config['model']} | "
        f"GPU={gpu_name} | "
        f"workload={config['workload']} | "
        f"requests={config['num_requests']} | "
        f"runs={config['num_runs']} | "
        f"seed={config['seed']}"
    )


def plot_errorbar_metric(
    sweep: dict[str, Any],
    metric_name: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    groups = sorted(
        sweep["groups"],
        key=lambda group: group["request_rate"],
    )

    request_rates = [
        group["request_rate"]
        for group in groups
    ]

    means = [
        group["metrics"][metric_name]["mean"]
        for group in groups
    ]

    stds = [
        (
            group["metrics"][metric_name]["std"]
            if group["metrics"][metric_name]["std"]
            is not None
            else 0.0
        )
        for group in groups
    ]

    figure, axis = plt.subplots(
        figsize=(8, 5),
    )

    axis.errorbar(
        request_rates,
        means,
        yerr=stds,
        marker="o",
        capsize=4,
    )

    axis.set_xlabel("Request rate (requests/s)")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(True, alpha=0.3)

    figure.text(
        0.5,
        0.01,
        make_subtitle(sweep),
        ha="center",
        fontsize=8,
    )

    figure.tight_layout(
        rect=(0, 0.05, 1, 1),
    )
    figure.savefig(
        output_path,
        dpi=160,
    )
    plt.close(figure)


def plot_hol_timeline(
    hol_run_directory: Path,
    output_path: Path,
) -> None:
    requests = load_json(
        hol_run_directory / "requests.json"
    )
    config = load_json(
        hol_run_directory / "config.json"
    )

    request_a = next(
        request
        for request in requests
        if request["request_index"] == 0
    )
    request_b = next(
        request
        for request in requests
        if request["request_index"] == 1
    )

    token_offsets = request_a["token_offsets_s"]
    itl_values = request_a["itl_ms"]

    # One ITL corresponds to the second token in each token pair.
    x_values = token_offsets[1:]

    b_arrival = request_b["arrival_offset_s"]

    figure, axis = plt.subplots(
        figsize=(10, 5),
    )

    axis.plot(
        x_values,
        itl_values,
        linewidth=1.2,
        marker=".",
        markersize=3,
        label="Request A decode ITL",
    )

    axis.axvline(
        b_arrival,
        color="red",
        linestyle="--",
        label="Request B arrival",
    )

    axis.set_xlabel(
        "Time since benchmark start (s)"
    )
    axis.set_ylabel("Request A ITL (ms)")
    axis.set_title(
        "Long-prefill head-of-line blocking"
    )
    axis.grid(True, alpha=0.3)
    axis.legend()

    benchmark = config["benchmark"]
    environment = config.get("environment")

    subtitle = (
        f"model={benchmark['model']} | "
        f"GPU={environment_gpu_name(environment)} | "
        "A=(input=128, output=512) | "
        "B=(input=1792, output=32, arrival=0.5s)"
    )

    figure.text(
        0.5,
        0.01,
        subtitle,
        ha="center",
        fontsize=8,
    )

    figure.tight_layout(
        rect=(0, 0.05, 1, 1),
    )
    figure.savefig(
        output_path,
        dpi=160,
    )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sweep-summary",
        default=None,
    )
    parser.add_argument(
        "--hol-run",
        default=None,
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results/serving/plots",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if args.sweep_summary is not None:
        sweep = load_json(
            Path(args.sweep_summary)
        )

        plot_errorbar_metric(
            sweep=sweep,
            metric_name="ttft_p99_ms",
            ylabel="P99 TTFT (ms)",
            title="Request rate vs P99 TTFT",
            output_path=(
                output_dir
                / "request_rate_vs_ttft.png"
            ),
        )

        plot_errorbar_metric(
            sweep=sweep,
            metric_name="tpot_p99_ms",
            ylabel="P99 TPOT (ms)",
            title="Request rate vs P99 TPOT",
            output_path=(
                output_dir
                / "request_rate_vs_tpot.png"
            ),
        )

        plot_errorbar_metric(
            sweep=sweep,
            metric_name="output_throughput",
            ylabel="Output throughput (tokens/s)",
            title="Request rate vs output throughput",
            output_path=(
                output_dir
                / "request_rate_vs_throughput.png"
            ),
        )

        plot_errorbar_metric(
            sweep=sweep,
            metric_name="waiting_requests_p95",
            ylabel="P95 waiting requests",
            title="Request rate vs scheduler queue length",
            output_path=(
                output_dir
                / "request_rate_vs_queue_length.png"
            ),
        )

    if args.hol_run is not None:
        plot_hol_timeline(
            hol_run_directory=Path(args.hol_run),
            output_path=(
                output_dir
                / "hol_blocking_timeline.png"
            ),
        )

    if (
        args.sweep_summary is None
        and args.hol_run is None
    ):
        parser.error(
            "provide --sweep-summary or --hol-run"
        )

    print(f"Plots saved to: {output_dir}")


if __name__ == "__main__":
    main()