import os

import pytest
import torch

from nanovllm import LLM, SamplingParams


MODEL_PATH = os.path.expanduser(
    os.getenv(
        "NANOVLLM_MODEL_PATH",
        "~/huggingface/Qwen3-0.6B/",
    )
)


def require_gpu_and_model():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    if not os.path.isdir(MODEL_PATH):
        pytest.skip(
            f"Model does not exist: {MODEL_PATH}"
        )


def make_llm(
    enable_chunked_prefill: bool,
    enforce_eager: bool = True,
) -> LLM:
    return LLM(
        MODEL_PATH,
        enforce_eager=enforce_eager,
        tensor_parallel_size=1,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=8,
        gpu_memory_utilization=0.8,
        enable_chunked_prefill=(
            enable_chunked_prefill
        ),
        prefill_chunk_size=64,
    )


@pytest.fixture(scope="module")
def generation_results():
    require_gpu_and_model()

    params = SamplingParams(
        temperature=0,
        max_tokens=6,
        ignore_eos=True,
    )

    # 300 tokens 会跨过 256-token KV block，
    # 并被拆成多个 64-token chunk。
    comparison_prompt = [
        100 + (index % 1000)
        for index in range(300)
    ]

    legacy = make_llm(
        enable_chunked_prefill=False,
    )

    try:
        legacy_comparison = legacy.generate(
            [comparison_prompt],
            params,
            use_tqdm=False,
        )[0]["token_ids"]
    finally:
        legacy.exit()

    short_prompt = [
        6000 + index
        for index in range(40)
    ]
    medium_prompt = [
        7000 + index
        for index in range(130)
    ]
    long_prompt = [
        8000 + index
        for index in range(300)
    ]

    chunked = make_llm(
        enable_chunked_prefill=True,
    )

    try:
        chunked_comparison = chunked.generate(
            [comparison_prompt],
            params,
            use_tqdm=False,
        )[0]["token_ids"]

        # 三个长度不同的请求一起执行。
        batched_outputs = [
            output["token_ids"]
            for output in chunked.generate(
                [
                    short_prompt,
                    medium_prompt,
                    long_prompt,
                ],
                params,
                use_tqdm=False,
            )
        ]

        hit_tokens_before = (
            chunked.scheduler
            .prefix_cache_hit_tokens
        )

        # 分别重新执行相同请求。
        # short/medium 不足一个 256-token block，
        # long 会命中一个完整 block。
        replayed_outputs = []

        for prompt in (
            short_prompt,
            medium_prompt,
            long_prompt,
        ):
            output = chunked.generate(
                [prompt],
                params,
                use_tqdm=False,
            )[0]

            replayed_outputs.append(
                output["token_ids"]
            )

        prefix_hit_delta = (
            chunked.scheduler
            .prefix_cache_hit_tokens
            - hit_tokens_before
        )
    finally:
        chunked.exit()

    chunked_graph = make_llm(
        enable_chunked_prefill=True,
        enforce_eager=False,
    )

    try:
        graph_comparison = (
            chunked_graph.generate(
                [comparison_prompt],
                params,
                use_tqdm=False,
            )[0]["token_ids"]
        )

        graph_batched_outputs = [
            output["token_ids"]
            for output in chunked_graph.generate(
                [
                    short_prompt,
                    medium_prompt,
                    long_prompt,
                ],
                params,
                use_tqdm=False,
            )
        ]
    finally:
        chunked_graph.exit()

    return {
        "legacy_comparison": (
            legacy_comparison
        ),
        "chunked_comparison": (
            chunked_comparison
        ),
        "batched_outputs": batched_outputs,
        "replayed_outputs": (
            replayed_outputs
        ),
        "prefix_hit_delta": (
            prefix_hit_delta
        ),
        "graph_comparison": (
            graph_comparison
        ),
        "graph_batched_outputs": (
            graph_batched_outputs
        ),
    }


@pytest.mark.integration
def test_chunked_matches_legacy_across_kv_block(
    generation_results,
):
    assert (
        generation_results[
            "chunked_comparison"
        ]
        == generation_results[
            "legacy_comparison"
        ]
    )

    assert len(
        generation_results[
            "chunked_comparison"
        ]
    ) == 6


@pytest.mark.integration
def test_chunked_batch_matches_replayed_requests(
    generation_results,
):
    assert (
        generation_results[
            "batched_outputs"
        ]
        == generation_results[
            "replayed_outputs"
        ]
    )

    assert all(
        len(token_ids) == 6
        for token_ids in generation_results[
            "batched_outputs"
        ]
    )


@pytest.mark.integration
def test_chunked_prefix_cache_reuse_is_stable(
    generation_results,
):
    # 只有 300-token long prompt 拥有一个
    # 可复用的 256-token 完整前缀 block。
    assert (
        generation_results[
            "prefix_hit_delta"
        ]
        == 256
    )

    # batched cold run 与后续 prefix-hit replay
    # 已由上一测试逐 token 比较。
    assert (
        generation_results[
            "batched_outputs"
        ][2]
        == generation_results[
            "replayed_outputs"
        ][2]
    )

@pytest.mark.integration
def test_chunked_cuda_graph_matches_eager(
    generation_results,
):
    assert (
        generation_results[
            "graph_comparison"
        ]
        == generation_results[
            "chunked_comparison"
        ]
    )

    assert (
        generation_results[
            "graph_batched_outputs"
        ]
        == generation_results[
            "batched_outputs"
        ]
    )

    assert all(
        len(token_ids) == 6
        for token_ids in generation_results[
            "graph_batched_outputs"
        ]
    )