from types import SimpleNamespace

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
import pytest

class FakeModelRunner:

    def call(self, method_name, payload):
        if method_name == "run_prefill":
            return [
                (
                    100
                    if (
                        work.token_end
                        == work.seq.num_prompt_tokens
                    )
                    else None
                )
                for work in payload
            ]

        if method_name == "run_decode":
            return [
                101
                for _ in payload
            ]

        raise AssertionError(
            f"unexpected method: {method_name}"
        )


def make_engine() -> LLMEngine:
    config = SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=4,
        enable_chunked_prefill=True,
        prefill_chunk_size=4,
        eos=999,
        num_kvcache_blocks=16,
        kvcache_block_size=4,
    )

    engine = object.__new__(LLMEngine)
    engine.enable_nvtx = False
    engine.scheduler = Scheduler(config)
    engine.model_runner = FakeModelRunner()

    return engine


def test_engine_commits_prefill_and_decode_progress():
    engine = make_engine()

    seq = Sequence(
        [1, 2, 3, 4, 5, 6],
        sampling_params=SamplingParams(
            temperature=0,
            max_tokens=3,
            ignore_eos=True,
        ),
        block_size=4,
    )

    engine.scheduler.add(seq)

    # 第一个 chunk 是中间 chunk。
    first_output = engine.scheduler.schedule()

    first_events, first_finished = (
        engine._execute_prefill(
            first_output.prefill_work
        )
    )

    assert first_events == []
    assert first_finished == []

    assert seq.num_computed_tokens == 4
    assert len(seq) == 6
    assert seq.completion_token_ids == []

    first_block_id = seq.block_table[0]

    assert (
        engine.scheduler.block_manager.blocks[
            first_block_id
        ].hash
        != -1
    )

    # 第二个 chunk 完成 prompt，并采样首 token。
    second_output = engine.scheduler.schedule()

    second_events, second_finished = (
        engine._execute_prefill(
            second_output.prefill_work
        )
    )

    assert len(second_events) == 1
    assert second_finished == []

    assert second_events[0].token_id == 100
    assert seq.num_computed_tokens == 6
    assert len(seq) == 7
    assert seq.completion_token_ids == [100]

    # decode forward 计算 token 100，
    # 然后采样并 append token 101。
    decode_output = engine.scheduler.schedule()

    decode_events, decode_finished = (
        engine._execute_decode(
            decode_output.decode_seqs
        )
    )

    assert len(decode_events) == 1
    assert decode_finished == []

    assert decode_events[0].token_id == 101
    assert seq.num_computed_tokens == 7
    assert len(seq) == 8
    assert seq.completion_token_ids == [
        100,
        101,
    ]

def test_decode_events_yield_before_prefill_executes():
    engine = make_engine()

    decoding = Sequence(
        [1, 2],
        sampling_params=SamplingParams(
            temperature=0,
            max_tokens=4,
            ignore_eos=True,
        ),
        block_size=4,
    )

    engine.scheduler.add(decoding)

    # 先让该请求完成 prefill，并产生首 token。
    initial_plan = (
        engine.scheduler.schedule()
    )

    initial_events, _ = (
        engine._execute_prefill(
            initial_plan.prefill_work
        )
    )

    assert len(initial_events) == 1
    assert decoding.num_computed_tokens == 2
    assert len(decoding) == 3

    prefilling = Sequence(
        [10, 11, 12, 13, 14, 15],
        sampling_params=SamplingParams(
            temperature=0,
            max_tokens=2,
            ignore_eos=True,
        ),
        block_size=4,
    )

    engine.scheduler.add(prefilling)

    event_batches = (
        engine.step_with_event_batches()
    )

    # 第一批只执行 decode。
    decode_events, decode_outputs, decode_count = (
        next(event_batches)
    )

    assert len(decode_events) == 1
    assert decode_events[0].seq_id == (
        decoding.seq_id
    )
    assert decode_events[0].token_id == 101
    assert decode_outputs == []
    assert decode_count == -1

    # 生成器此时暂停在 yield，prefill forward
    # 尚未执行。
    assert (
        prefilling.num_computed_tokens
        == 0
    )

    # 恢复生成器后才执行 prefill chunk。
    prefill_events, prefill_outputs, prefill_count = (
        next(event_batches)
    )

    assert prefill_events == []
    assert prefill_outputs == []

    # 总预算为 4，decode 使用 1，
    # 当前 prefill chunk 使用剩余 3。
    assert prefill_count == 3
    assert (
        prefilling.num_computed_tokens
        == 3
    )

    with pytest.raises(StopIteration):
        next(event_batches)