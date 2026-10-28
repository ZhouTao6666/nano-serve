import os

import pytest
import torch
from transformers import AutoTokenizer

from benchmarks.serving.workloads import build_workload
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sampling_params import SamplingParams


MODEL_PATH = os.getenv(
    "NANOVLLM_MODEL_PATH",
    "/home/zhouziye/huggingface/Qwen3-0.6B",
)


@pytest.mark.integration
def test_seed2_request8_single_prompt_matches_with_graph_decode():
    if not torch.cuda.is_available() or not os.path.isdir(MODEL_PATH):
        pytest.skip("Qwen3-0.6B and CUDA are required")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
    request = build_workload(
        workload="mixed",
        num_requests=256,
        seed=2,
        vocab_size=tokenizer.vocab_size,
        special_token_ids=set(tokenizer.all_special_ids),
        max_model_len=2048,
    )[8]

    assert request.input_tokens == 361
    assert request.output_tokens == 219
    assert len(request.prompt) == request.input_tokens

    params = SamplingParams(
        temperature=0,
        max_tokens=request.output_tokens,
        ignore_eos=True,
    )
    token_ids_by_mode = {}

    for enable_chunked_prefill in (False, True):
        engine = LLMEngine(
            MODEL_PATH,
            enforce_eager=False,
            tensor_parallel_size=1,
            max_model_len=2048,
            max_num_batched_tokens=4096,
            max_num_seqs=64,
            num_kvcache_blocks=80,
            gpu_memory_utilization=0.8,
            enable_chunked_prefill=enable_chunked_prefill,
            prefill_chunk_size=1024,
        )
        try:
            assert engine.model_runner.enforce_eager is False
            assert 1 in engine.model_runner.graphs
            token_ids = engine.generate(
                [request.prompt],
                params,
                use_tqdm=False,
            )[0]["token_ids"]
            assert len(token_ids) == request.output_tokens
            token_ids_by_mode[enable_chunked_prefill] = token_ids
        finally:
            engine.exit()

    legacy = token_ids_by_mode[False]
    chunked = token_ids_by_mode[True]
    first_difference = next(
        (
            index
            for index, (legacy_id, chunked_id) in enumerate(
                zip(legacy, chunked)
            )
            if legacy_id != chunked_id
        ),
        None,
    )
    assert first_difference is None, (
        f"first differing output token at index {first_difference}: "
        f"legacy={legacy[first_difference]}, "
        f"chunked={chunked[first_difference]}"
    )
