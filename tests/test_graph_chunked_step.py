from types import SimpleNamespace

import pytest

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.model_runner import graph_batch_sizes
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class FakeRunner:
    def call(self, method_name, payload):
        if method_name == "run_decode":
            return [101 for _ in payload]
        if method_name == "run_prefill":
            return [
                100
                if (
                    work.seq.num_completion_tokens == 0
                    and work.token_end == work.seq.num_prompt_tokens
                )
                else None
                for work in payload
            ]
        raise AssertionError(method_name)


def make_engine():
    config = SimpleNamespace(
        max_num_seqs=2,
        max_num_batched_tokens=4,
        enable_chunked_prefill=True,
        prefill_chunk_size=4,
        eos=999,
        num_kvcache_blocks=2,
        kvcache_block_size=4,
    )
    engine = object.__new__(LLMEngine)
    engine.enable_nvtx = False
    engine.scheduler = Scheduler(config)
    engine.model_runner = FakeRunner()
    return engine


def test_prefill_reuses_blocks_freed_by_decode_in_same_step():
    engine = make_engine()
    decoding = Sequence(
        [1, 2, 3, 4],
        SamplingParams(temperature=0, max_tokens=2, ignore_eos=True),
        block_size=4,
    )
    engine.scheduler.add(decoding)
    list(engine.step_with_event_batches())
    assert decoding.completion_token_ids == [100]

    waiting = Sequence(
        [10, 11, 12],
        SamplingParams(temperature=0, max_tokens=1, ignore_eos=True),
        block_size=4,
    )
    engine.scheduler.add(waiting)

    batches = engine.step_with_event_batches()
    decode_events, _, decode_tokens = next(batches)
    assert decode_tokens == -1
    assert decode_events[0].finished
    assert decoding.is_finished
    assert waiting.first_scheduled_time is None

    prefill_events, _, prefill_tokens = next(batches)
    assert prefill_tokens == 3
    assert prefill_events[0].seq_id == waiting.seq_id
    assert waiting.is_finished
    assert engine.scheduler.block_manager.used_block_ids == set()

    with pytest.raises(StopIteration):
        next(batches)


def test_graph_capture_sizes_include_non_multiple_max_batch():
    assert graph_batch_sizes(9) == [1, 2, 4, 8, 9]
    assert graph_batch_sizes(17) == [1, 2, 4, 8, 16, 17]


def test_chunked_admission_respects_resident_sequence_limit():
    engine = make_engine()
    engine.scheduler.block_manager = BlockManager(3, 4)
    params = SamplingParams(
        temperature=0,
        max_tokens=3,
        ignore_eos=True,
    )
    sequences = [
        Sequence([index + 1], params, block_size=4)
        for index in range(3)
    ]
    for seq in sequences:
        engine.scheduler.add(seq)

    list(engine.step_with_event_batches())
    assert len(engine.scheduler.running) == 2
    assert list(engine.scheduler.waiting) == [sequences[2]]

    list(engine.step_with_event_batches())
    assert len(engine.scheduler.running) == 2
    assert list(engine.scheduler.waiting) == [sequences[2]]
    assert sequences[2].first_scheduled_time is None


def test_preempted_decode_replays_kv_without_reemitting_tokens():
    engine = make_engine()
    seq = Sequence(
        [1, 2, 3],
        SamplingParams(temperature=0, max_tokens=5, ignore_eos=True),
        block_size=4,
    )
    engine.scheduler.add(seq)
    for _ in range(3):
        list(engine.step_with_event_batches())

    emitted = list(seq.completion_token_ids)
    assert len(emitted) == 3
    engine.scheduler.preempt(seq)
    assert seq not in engine.scheduler.running
    assert list(engine.scheduler.waiting) == [seq]

    restored = Sequence.__new__(Sequence)
    restored.__setstate__(seq.__getstate__())
    assert restored.token_ids == seq.token_ids

    replay_batches = list(engine.step_with_event_batches())
    assert all(not events for events, _, _ in replay_batches)
    assert seq.completion_token_ids == emitted
    assert seq.num_computed_tokens == len(seq) - 1
    assert seq.is_decoding

    decode_batches = list(engine.step_with_event_batches())
    assert sum(len(events) for events, _, _ in decode_batches) == 1
    assert seq.completion_token_ids[:3] == emitted
    assert len(seq.completion_token_ids) == 4


def test_replay_recomputes_last_cached_prompt_block():
    engine = make_engine()
    seq = Sequence(
        [1, 2, 3, 4],
        SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
        block_size=4,
    )
    engine.scheduler.add(seq)
    list(engine.step_with_event_batches())
    assert seq.completion_token_ids == [100]

    engine.scheduler.preempt(seq)
    replay_batches = list(engine.step_with_event_batches())

    assert len(replay_batches) == 1
    assert replay_batches[0][0] == []
    assert replay_batches[0][2] == 4
    assert seq.num_cached_tokens == 0
    assert seq.num_computed_tokens == 4
    assert seq.completion_token_ids == [100]


def test_replay_at_block_boundary_reuses_reserved_decode_block():
    engine = make_engine()
    seq = Sequence(
        [1, 2, 3, 4],
        SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
        block_size=4,
    )
    engine.scheduler.add(seq)
    list(engine.step_with_event_batches())
    assert len(seq) == 5

    engine.scheduler.preempt(seq)
    list(engine.step_with_event_batches())
    assert seq.num_computed_tokens == 4
    assert len(seq.block_table) == 2
    assert not engine.scheduler.block_manager.free_block_ids

    # No third block is needed: replay already reserved the block for
    # the sampled but not-yet-computed fifth token.
    list(engine.step_with_event_batches())
    assert len(seq.block_table) == 2
    assert seq.completion_token_ids == [100, 101]


def test_legacy_replay_at_block_boundary_reuses_reserved_block():
    engine = make_engine()
    engine.scheduler.enable_chunked_prefill = False
    engine.scheduler.max_num_batched_tokens = 8
    seq = Sequence(
        [1, 2, 3, 4],
        SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
        block_size=4,
    )
    engine.scheduler.add(seq)
    engine.step_with_events()
    engine.scheduler.preempt(seq)
    engine.step_with_events()  # Rebuild four computed KV positions.

    assert len(seq.block_table) == 2
    assert seq.num_computed_tokens == 4
    engine.step_with_events()
    assert seq.completion_token_ids == [100, 101]
    assert len(seq.block_table) == 2


def test_legacy_replay_does_not_publish_uncomputed_full_block():
    engine = make_engine()
    engine.scheduler.enable_chunked_prefill = False
    seq = Sequence(
        [1, 2, 3],
        SamplingParams(temperature=0, max_tokens=3, ignore_eos=True),
        block_size=4,
    )
    engine.scheduler.add(seq)
    engine.step_with_events()
    assert len(seq) == 4

    engine.scheduler.preempt(seq)
    engine.step_with_events()  # Replay only three computed tokens.
    block = engine.scheduler.block_manager.blocks[seq.block_table[-1]]
    assert block.hash == -1

    engine.step_with_events()
    assert seq.completion_token_ids == [100, 101]
