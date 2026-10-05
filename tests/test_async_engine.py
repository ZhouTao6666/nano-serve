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
        first_output = outputs[0]
        last_output = outputs[-1]

        assert (
            first_output.arrival_time
            <= first_output.admitted_time
            <= first_output.first_scheduled_time
            <= first_output.first_token_time
        )

        token_timestamps = [
            output.token_time
            for output in outputs
        ]

        assert len(token_timestamps) == 4
        assert token_timestamps == sorted(token_timestamps)

        assert (
            first_output.first_token_time
            == token_timestamps[0]
        )

        assert all(
            output.finished_time is None
            for output in outputs[:-1]
        )

        assert (
            last_output.finished_time
            == token_timestamps[-1]
        )

        assert last_output.server_timing == {
            "arrival": last_output.arrival_time,
            "admitted": last_output.admitted_time,
            "first_scheduled": (
                last_output.first_scheduled_time
            ),
            "first_token": last_output.first_token_time,
            "token": last_output.token_time,
            "finished": last_output.finished_time,
        }
    finally:
        await engine.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_abort_last_request_keeps_engine_running_and_releases_kv_cache():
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
        before = await engine.get_metrics()
        request_id = await engine.add_request(
            "Write a long story about CUDA",
            SamplingParams(
                temperature=0,
                max_tokens=128,
                ignore_eos=True,
            ),
        )

        output_stream = engine.stream(request_id)
        first_output = await anext(output_stream)

        assert first_output.request_id == request_id
        assert first_output.finished is False

        await output_stream.aclose()

        after = await engine.get_metrics()

        assert engine.is_running
        assert after["engine_running"] is True
        assert after["waiting_requests"] == 0
        assert after["running_requests"] == 0
        assert after["used_kv_blocks"] == 0
        assert after["free_kv_blocks"] == before["free_kv_blocks"]
    finally:
        await engine.close()
