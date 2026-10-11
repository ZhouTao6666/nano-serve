from types import SimpleNamespace

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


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