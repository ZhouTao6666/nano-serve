import os

import pytest
import torch

from nanovllm.engine.async_llm_engine import AsyncLLMEngine
from nanovllm.sampling_params import SamplingParams


MODEL_PATH = os.path.expanduser(
    os.getenv(
        "NANOVLLM_MODEL_PATH",
        "~/huggingface/Qwen3-0.6B/",
    )
)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_async_engine_streams_tokens():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    if not os.path.isdir(MODEL_PATH):
        pytest.skip(f"Model does not exist: {MODEL_PATH}")

    engine = AsyncLLMEngine(
        MODEL_PATH,
        enforce_eager=True,
        max_model_len=512,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.8,
    )

    await engine.start()

    try:
        request_id = await engine.add_request(
            "The capital of France is",
            SamplingParams(
                temperature=0,
                max_tokens=4,
                ignore_eos=True,
            ),
        )

        outputs = []

        async for output in engine.stream(request_id):
            outputs.append(output)

        assert len(outputs) == 4
        assert all(
            output.request_id == request_id
            for output in outputs
        )
        assert outputs[-1].finished is True
        assert outputs[-1].finish_reason == "length"
    finally:
        await engine.close()
