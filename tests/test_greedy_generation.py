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

    engine = LLM(
        MODEL_PATH,
        enforce_eager=True,
        tensor_parallel_size=1,
        max_model_len=512,
        gpu_memory_utilization=0.8,
    )
    try:
        yield engine
    finally:
        engine.exit()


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


@pytest.mark.integration
def test_engine_emits_one_event_per_generated_token(llm):
    params = SamplingParams(
        temperature=0,
        max_tokens=3,
        ignore_eos=True,
    )

    seq_id = llm.add_request(
        "The capital of France is",
        params,
    )

    received_events = []
    completed_outputs = []

    while not llm.is_finished():
        events, outputs, _ = llm.step_with_events()
        received_events.extend(events)
        completed_outputs.extend(outputs)

    assert len(received_events) == 3

    assert all(
        event.seq_id == seq_id
        for event in received_events
    )

    assert received_events[0].finished is False
    assert received_events[0].finish_reason is None

    assert received_events[1].finished is False
    assert received_events[1].finish_reason is None

    assert received_events[2].finished is True
    assert received_events[2].finish_reason == "length"

    assert len(completed_outputs) == 1

    completed_seq_id, completed_token_ids = completed_outputs[0]

    assert completed_seq_id == seq_id
    assert completed_token_ids == [
        event.token_id
        for event in received_events
    ]

    first_event = received_events[0]
    last_event = received_events[-1]

    assert (
        first_event.arrival_time
        <= first_event.admitted_time
        <= first_event.first_scheduled_time
        <= first_event.first_token_time
    )

    token_timestamps = [
        event.token_time
        for event in received_events
    ]

    assert len(token_timestamps) == 3
    assert token_timestamps == sorted(token_timestamps)

    assert (
        first_event.first_token_time
        == token_timestamps[0]
    )

    assert received_events[0].finished_time is None
    assert received_events[1].finished_time is None

    assert (
        last_event.finished_time
        == token_timestamps[-1]
    )
