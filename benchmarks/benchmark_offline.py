import hashlib
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import torch

from nanovllm import LLM, SamplingParams
from benchmarks.utils import (
    get_environment,
    save_json_result,
    set_seed,
)


MODEL_PATH = str(
    Path(
        os.getenv(
            "NANOVLLM_MODEL_PATH",
            "~/huggingface/Qwen3-0.6B/",
        )
    ).expanduser().resolve()
)


BENCHMARK_CONFIG = {
    "seed": 0,
    "model": MODEL_PATH,
    "num_requests": 32,
    "min_input_len": 128,
    "max_input_len": 512,
    "output_len": 128,
    "temperature": 0.0,
    "max_model_len": 2048,
    "max_num_seqs": 32,
    "max_num_batched_tokens": 4096,
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.8,
    "enforce_eager": True,
    "ignore_eos": True,
}


def create_workload(
    config: dict,
) -> tuple[list[list[int]], list[int], str]:
    """
    Generate reproducible inputs with an independent Random instance.

    Returns:
        prompt_token_ids
        input_lengths
        workload_sha256
    """
    rng = random.Random(config["seed"])

    input_lengths = [
        rng.randint(
            config["min_input_len"],
            config["max_input_len"],
        )
        for _ in range(config["num_requests"])
    ]

    prompt_token_ids = [
        [
            rng.randint(10, 10_000)
            for _ in range(length)
        ]
        for length in input_lengths
    ]

    serialized = json.dumps(
        prompt_token_ids,
        separators=(",", ":"),
    ).encode("utf-8")

    workload_sha256 = hashlib.sha256(
        serialized
    ).hexdigest()

    return (
        prompt_token_ids,
        input_lengths,
        workload_sha256,
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This benchmark requires a CUDA GPU"
        )

    if not os.path.isdir(BENCHMARK_CONFIG["model"]):
        raise FileNotFoundError(
            f"Model does not exist: "
            f"{BENCHMARK_CONFIG['model']}"
        )

    set_seed(BENCHMARK_CONFIG["seed"])

    (
        prompt_token_ids,
        input_lengths,
        workload_sha256,
    ) = create_workload(BENCHMARK_CONFIG)

    llm = LLM(
        BENCHMARK_CONFIG["model"],
        enforce_eager=BENCHMARK_CONFIG[
            "enforce_eager"
        ],
        tensor_parallel_size=BENCHMARK_CONFIG[
            "tensor_parallel_size"
        ],
        max_model_len=BENCHMARK_CONFIG[
            "max_model_len"
        ],
        max_num_seqs=BENCHMARK_CONFIG[
            "max_num_seqs"
        ],
        max_num_batched_tokens=BENCHMARK_CONFIG[
            "max_num_batched_tokens"
        ],
        gpu_memory_utilization=BENCHMARK_CONFIG[
            "gpu_memory_utilization"
        ],
    )

    sampling_params = SamplingParams(
        temperature=BENCHMARK_CONFIG[
            "temperature"
        ],
        max_tokens=BENCHMARK_CONFIG[
            "output_len"
        ],
        ignore_eos=BENCHMARK_CONFIG[
            "ignore_eos"
        ],
    )

    # Exclude this warmup request from measured results.
    llm.generate(
        ["Benchmark warmup"],
        SamplingParams(
            temperature=0,
            max_tokens=8,
            ignore_eos=True,
        ),
        use_tqdm=False,
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    outputs = llm.generate(
        prompt_token_ids,
        sampling_params,
        use_tqdm=False,
    )

    torch.cuda.synchronize()
    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    total_input_tokens = sum(input_lengths)
    total_output_tokens = sum(
        len(output["token_ids"])
        for output in outputs
    )

    result = {
        "created_at": datetime.now()
        .astimezone()
        .isoformat(),
        "benchmark": "offline_baseline",
        "measurement_scope": (
            "Model loading, tokenization and warmup "
            "are excluded"
        ),
        "environment": get_environment(),
        "config": BENCHMARK_CONFIG,
        "workload": {
            "input_lengths": input_lengths,
            "sha256": workload_sha256,
        },
        "metrics": {
            "elapsed_seconds": elapsed_seconds,
            "num_requests": len(outputs),
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "requests_per_second": (
                len(outputs) / elapsed_seconds
            ),
            "output_tokens_per_second": (
                total_output_tokens
                / elapsed_seconds
            ),
            "total_tokens_per_second": (
                (
                    total_input_tokens
                    + total_output_tokens
                )
                / elapsed_seconds
            ),
            "peak_generation_memory_mb": (
                torch.cuda.max_memory_allocated()
                / 1024**2
            ),
        },
    }

    output_path = save_json_result(
        result=result,
        output_dir="benchmarks/results",
        prefix="baseline",
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
