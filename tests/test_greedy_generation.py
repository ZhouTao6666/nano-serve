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


@pytest.fixture(scope="module")
def llm():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    if not os.path.isdir(MODEL_PATH):
        pytest.skip(
            f"Model directory does not exist: {MODEL_PATH}"
        )

    return LLM(
        MODEL_PATH,
        enforce_eager=True,
        tensor_parallel_size=1,
        max_model_len=512,
        gpu_memory_utilization=0.8,
    )


@pytest.mark.integration
def test_greedy_generation_is_deterministic(llm):
    params = SamplingParams(
        temperature=0,
        max_tokens=16,
        ignore_eos=True,
    )

    prompt = "The capital of France is"

    first_outputs = llm.generate(
        [prompt],
        params,
        use_tqdm=False,
    )

    second_outputs = llm.generate(
        [prompt],
        params,
        use_tqdm=False,
    )

    first_token_ids = first_outputs[0]["token_ids"]
    second_token_ids = second_outputs[0]["token_ids"]

    assert len(first_token_ids) == 16
    assert len(second_token_ids) == 16
    assert first_token_ids == second_token_ids
