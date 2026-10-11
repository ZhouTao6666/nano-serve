import os

import pytest
import torch

from nanovllm.engine.async_llm_engine import AsyncLLMEngine
from nanovllm.sampling_params import SamplingParams

import asyncio

MODEL_PATH = os.path.expanduser(
    os.getenv(
        "NANOVLLM_MODEL_PATH",
        "~/huggingface/Qwen3-0.6B/",
    )
)

async def collect_stream(
    stream,
    first_output=None,
):
    outputs = []

    if first_output is not None:
        outputs.append(first_output)

    async for output in stream:
        outputs.append(output)

    return outputs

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

@pytest.mark.integration
@pytest.mark.asyncio
async def test_chunked_prefill_allows_decode_progress_during_long_prefill():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    if not os.path.isdir(MODEL_PATH):
        pytest.skip(
            f"Model does not exist: {MODEL_PATH}"
        )

    engine = AsyncLLMEngine(
        MODEL_PATH,
        enforce_eager=True,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=8,
        gpu_memory_utilization=0.8,
        enable_chunked_prefill=True,
        prefill_chunk_size=64,
    )

    await engine.start()

    try:
        # A 是短 prompt、长 decode 请求。
        request_a = await engine.add_request(
            [
                2000 + index
                for index in range(40)
            ],
            SamplingParams(
                temperature=0,
                max_tokens=128,
                ignore_eos=True,
            ),
        )

        stream_a = engine.stream(request_a)

        # 收到首 token 后，A 已经进入 decode。
        first_a = await anext(stream_a)

        assert first_a.request_id == request_a
        assert first_a.finished is False
        assert first_a.first_token_time is not None

        # B 是长 prompt，会被拆成约 7 个 chunk。
        request_b = await engine.add_request(
            [
                4000 + (index % 1000)
                for index in range(448)
            ],
            SamplingParams(
                temperature=0,
                max_tokens=4,
                ignore_eos=True,
            ),
        )

        task_a = asyncio.create_task(
            collect_stream(
                stream_a,
                first_output=first_a,
            )
        )

        task_b = asyncio.create_task(
            collect_stream(
                engine.stream(request_b)
            )
        )

        outputs_a, outputs_b = (
            await asyncio.wait_for(
                asyncio.gather(
                    task_a,
                    task_b,
                ),
                timeout=120,
            )
        )

        assert len(outputs_a) == 128
        assert len(outputs_b) == 4

        assert outputs_a[-1].finished is True
        assert outputs_b[-1].finished is True

        first_b = outputs_b[0]

        assert (
            first_b.first_scheduled_time
            is not None
        )
        assert first_b.first_token_time is not None

        assert (
            first_b.first_scheduled_time
            < first_b.first_token_time
        )

        # 找出 B 开始 prefill 后、完成 prefill 前，
        # A 已经产生的 decode token。
        overlapping_a_outputs = [
            output
            for output in outputs_a
            if (
                output.token_time is not None
                and (
                    first_b.first_scheduled_time
                    <= output.token_time
                    < first_b.first_token_time
                )
            )
        ]

        # B 有多个 prefill chunk，因此 A 应当在
        # B 首 token 产生前至少取得多次 decode 进度。
        assert len(overlapping_a_outputs) >= 2

        overlap_timestamps = [
            output.token_time
            for output in overlapping_a_outputs
        ]

        assert overlap_timestamps == sorted(
            overlap_timestamps
        )

        metrics = await engine.get_metrics()

        assert metrics["completed_requests"] == 2
        assert metrics["waiting_requests"] == 0
        assert metrics["running_requests"] == 0
        assert metrics["used_kv_blocks"] == 0

    finally:
        await engine.close()
