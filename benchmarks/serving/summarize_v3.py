"""Merge historical ShareGPT runs with fresh v3 results."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def read_run(directory, label, context, period):
    summary = json.loads((directory / "summary.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    requests = json.loads((directory / "requests.json").read_text())
    with (directory / "metrics_timeseries.csv").open() as f:
        metrics = list(csv.DictReader(f))
    expected = label != "off"
    assert config["server"]["enable_chunked_prefill"] == expected, directory
    assert all(r["enable_chunked_prefill"].lower() == str(expected).lower() for r in metrics), directory
    row = {
        "context": context, "version": label, "period": period,
        "directory": str(directory.resolve()),
        "manifest_sha256": config["benchmark"]["request_manifest"]["sha256"],
        "success": summary["requests"]["successful"], "total": summary["requests"]["total"],
        "input_tokens": summary["tokens"]["input"], "output_tokens": summary["tokens"]["output"],
        "duration_s": summary["duration_s"], **summary["throughput"],
        "requests_gap_gt100ms": sum(max(r["itl_ms"], default=0) > 100 for r in requests),
        "requests_gap_gt200ms": sum(max(r["itl_ms"], default=0) > 200 for r in requests),
    }
    for name, stats in summary["latency_ms"].items():
        for stat, value in stats.items():
            row[f"{name}_{stat}"] = value
    for name in ["used_kv_blocks", "total_kv_blocks", "total_preemptions", "prefix_cache_hit_tokens",
                 "gpu_memory_allocated_mb", "gpu_peak_memory_allocated_mb"]:
        row[f"sampled_max_{name}"] = max(float(r[name]) for r in metrics if r.get(name))
    gpu_file = directory.parent.parent / "gpu.csv"
    row["formal_gpu_peak_mib"] = None
    row["active_gpu_temperature_mean_c"] = None
    row["active_gpu_sm_clock_mean_mhz"] = None
    row["active_gpu_power_mean_w"] = None
    if gpu_file.exists():
        values = []
        with gpu_file.open() as f:
            for raw in csv.reader(f):
                try:
                    values.append([float(v.strip()) for v in raw[1:]])
                except ValueError:
                    continue
        if values:
            row["formal_gpu_peak_mib"] = max(v[0] for v in values)
            active = [v for v in values if len(v) == 5 and v[3] > 40]
            if active:
                row["active_gpu_temperature_mean_c"] = statistics.mean(v[1] for v in active)
                row["active_gpu_sm_clock_mean_mhz"] = statistics.mean(v[2] for v in active)
                row["active_gpu_power_mean_w"] = statistics.mean(v[3] for v in active)
    lengths = [(r["request_index"], r["input_tokens"], r["requested_output_tokens"], r["output_tokens"])
               for r in sorted(requests, key=lambda r: r["request_index"])]
    return row, lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--historical", type=Path,
                        default=Path("../nano-vllm/benchmarks/results/serving"))
    args = parser.parse_args()
    rows = []
    for context in [2048, 4096, 8192]:
        reference = None
        fresh_versions = ["v3"]
        if any((root / f"off_{context}" / "formal").exists() for root in args.runs):
            fresh_versions.insert(0, "off")
        for period, versions in [("historical", ["off", "v1", "v2"]),
                                 ("fresh", fresh_versions)]:
            for version in versions:
                if period == "historical":
                    name = {"off": "sharegpt_off_c16", "v1": "sharegpt_v1_c16_chunk512",
                            "v2": "sharegpt_on_c16_chunk512"}[version] if context == 2048 else f"sharegpt_{version}_{context}_c16"
                    base = args.historical / name
                else:
                    candidates = [root / f"{version}_{context}" / "formal" for root in args.runs]
                    base = next((item for item in candidates if item.exists()), None)
                    if base is None:
                        raise FileNotFoundError(f"No fresh {version} run for context {context}")
                directory = sorted(base.glob("*/summary.json"))[-1].parent
                row, lengths = read_run(directory, version, context, period)
                if reference is None:
                    reference = (row["manifest_sha256"], lengths)
                assert (row["manifest_sha256"], lengths) == reference, directory
                rows.append(row)
    (args.runs[0] / "comparison.json").write_text(json.dumps(rows, indent=2))
    with (args.runs[0] / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r["context"], r["version"], r["period"],
              f"tok/s={r['output_tokens_per_second']:.2f}",
              f"TTFT={r['ttft_mean']:.2f}", f"ITLp99={r['all_token_itl_p99']:.2f}",
              f"E2E={r['e2e_mean']:.2f}", f"VRAM={r['formal_gpu_peak_mib']}")


if __name__ == "__main__":
    main()
