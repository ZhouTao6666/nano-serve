import os

import pytest
import torch

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sampling_params import SamplingParams


MODEL_PATH = os.getenv(
    "NANOVLLM_MODEL_PATH",
    "/home/zhouziye/huggingface/Qwen3-0.6B",
)


@pytest.mark.integration
def test_graph_decode_preemption_preserves_generated_tokens():
    if not torch.cuda.is_available() or not os.path.isdir(MODEL_PATH):
        pytest.skip("Qwen3-0.6B and CUDA are required")

    engine = LLMEngine(
        MODEL_PATH,
        enforce_eager=False,
        max_model_len=512,
        max_num_batched_tokens=512,
        max_num_seqs=8,
        gpu_memory_utilization=0.8,
        enable_chunked_prefill=True,
        prefill_chunk_size=64,
    )
    prompt = [100 + index for index in range(300)]
    params = SamplingParams(
        temperature=0,
        max_tokens=8,
        ignore_eos=True,
    )

    try:
        baseline_id = engine.add_request(prompt, params)
        baseline = []
        while not engine.is_finished():
            events, _, _ = engine.step_with_events()
            baseline.extend(
                event.token_id
                for event in events
                if event.seq_id == baseline_id
            )

        replay_id = engine.add_request(prompt, params)
        replayed = []
        preempted = False
        while not engine.is_finished():
            events, _, _ = engine.step_with_events()
            replayed.extend(
                event.token_id
                for event in events
                if event.seq_id == replay_id
            )
            if len(replayed) == 3 and not preempted:
                seq = next(
                    seq for seq in engine.scheduler.running
                    if seq.seq_id == replay_id
                )
                engine.scheduler.preempt(seq)
                preempted = True

        assert preempted
        assert replayed == baseline
        assert len(replayed) == 8
        assert engine.scheduler.total_preemptions == 1

        # One actual step must pair graph decode with eager partial prefill.
        mixed_decode_id = engine.add_request(
            [3000 + index for index in range(40)],
            SamplingParams(
                temperature=0,
                max_tokens=3,
                ignore_eos=True,
            ),
        )
        engine.step_with_events()  # Produce the first decode token.
        mixed_prefill_id = engine.add_request(
            [4000 + index for index in range(300)],
            SamplingParams(
                temperature=0,
                max_tokens=3,
                ignore_eos=True,
            ),
        )
        mixed_batches = list(engine.step_with_event_batches())
        assert len(mixed_batches) == 2
        assert mixed_batches[0][2] == -1
        assert [event.seq_id for event in mixed_batches[0][0]] == [
            mixed_decode_id
        ]
        assert mixed_batches[1][2] == 64
        assert mixed_batches[1][0] == []
        assert any(
            seq.seq_id == mixed_prefill_id
            and seq.num_computed_tokens == 64
            for seq in engine.scheduler.running
        )
        while not engine.is_finished():
            engine.step_with_events()
    finally:
        engine.exit()
