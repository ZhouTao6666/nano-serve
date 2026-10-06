import importlib.metadata
import json
import platform
import random
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def package_version(name: str) -> str | None:
    """Read the installed version of a Python package."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_git_command(*args: str) -> str | None:
    """Run a read-only Git command in the project root."""
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def get_environment() -> dict:
    """Collect environment details that can affect benchmark results."""
    git_status = run_git_command("status", "--porcelain")

    environment = {
        "git_commit": run_git_command("rev-parse", "HEAD"),
        "git_branch": run_git_command(
            "branch",
            "--show-current",
        ),
        "git_dirty": bool(git_status),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pytorch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "transformers": package_version("transformers"),
        "triton": package_version("triton"),
        "flash_attn": package_version("flash-attn"),
        "gpu_count": torch.cuda.device_count(),
    }

    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)

        environment.update({
            "gpu": properties.name,
            "gpu_total_memory_mb": round(
                properties.total_memory / 1024**2,
                2,
            ),
        })
    else:
        environment.update({
            "gpu": None,
            "gpu_total_memory_mb": None,
        })

    return environment


def save_json_result(
    result: dict,
    output_dir: str | Path,
    prefix: str,
) -> Path:
    """Save benchmark results using a timestamped filename."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )
    output_path = (
        output_dir / f"{prefix}-{timestamp}.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False,
        )

    return output_path
