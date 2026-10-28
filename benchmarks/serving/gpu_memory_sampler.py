"""Sample device VRAM across server startup and a serving benchmark.

Start this in a separate terminal before starting the server, then stop it
with Ctrl+C after the benchmark. The CSV and adjacent JSON summary remain
available for comparing CUDA Graph and eager runs.
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path


def parse_memory_sample(line: str) -> tuple[str, int] | None:
    """Parse a nounits nvidia-smi timestamp,memory.used output row."""

    if "," not in line:
        return None

    timestamp, raw_memory = line.rsplit(",", 1)

    try:
        memory_mib = int(raw_memory.strip())
    except ValueError:
        return None

    timestamp = timestamp.strip()
    if not timestamp or memory_mib < 0:
        return None

    return timestamp, memory_mib


def sample_gpu_memory(
    output_path: Path,
    gpu_index: int = 0,
    interval_ms: int = 100,
) -> dict:
    """Collect samples until Ctrl+C; return and save their peak."""

    if gpu_index < 0:
        raise ValueError("gpu_index must be non-negative")
    if interval_ms <= 0:
        raise ValueError("interval_ms must be positive")

    summary_path = output_path.with_name(
        f"{output_path.stem}-summary.json"
    )
    if summary_path.exists():
        raise FileExistsError(summary_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "nvidia-smi",
        "--query-gpu=timestamp,memory.used",
        "--format=csv,noheader,nounits",
        f"--id={gpu_index}",
        f"--loop-ms={interval_ms}",
    ]

    sample_count = 0
    first_memory_mib = None
    last_memory_mib = None
    peak_memory_mib = None
    peak_timestamp = None

    with output_path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["timestamp", "gpu_memory_used_mib"])
        output.flush()

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

        try:
            assert process.stdout is not None
            for line in process.stdout:
                sample = parse_memory_sample(line)
                if sample is None:
                    continue

                timestamp, memory_mib = sample
                writer.writerow([timestamp, memory_mib])
                output.flush()

                sample_count += 1
                if first_memory_mib is None:
                    first_memory_mib = memory_mib
                last_memory_mib = memory_mib
                if peak_memory_mib is None or memory_mib > peak_memory_mib:
                    peak_memory_mib = memory_mib
                    peak_timestamp = timestamp
        except KeyboardInterrupt:
            pass
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    if sample_count == 0:
        stderr = process.stderr.read() if process.stderr is not None else ""
        raise RuntimeError(f"nvidia-smi produced no samples: {stderr.strip()}")

    summary = {
        "gpu_index": gpu_index,
        "interval_ms": interval_ms,
        "sample_count": sample_count,
        "first_gpu_memory_used_mib": first_memory_mib,
        "last_gpu_memory_used_mib": last_memory_mib,
        "peak_gpu_memory_used_mib": peak_memory_mib,
        "peak_timestamp": peak_timestamp,
    }

    with summary_path.open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)
        output.write("\n")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--interval-ms", type=int, default=100)
    args = parser.parse_args()

    try:
        summary = sample_gpu_memory(
            args.output,
            gpu_index=args.gpu_index,
            interval_ms=args.interval_ms,
        )
    except (FileExistsError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print(
        "peak GPU memory used: "
        f"{summary['peak_gpu_memory_used_mib']} MiB "
        f"({summary['sample_count']} samples)"
    )
    print(f"samples: {args.output}")
    print(
        "summary: "
        f"{args.output.with_name(f'{args.output.stem}-summary.json')}"
    )


if __name__ == "__main__":
    main()
