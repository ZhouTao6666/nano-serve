from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence


def make_scheduler() -> Scheduler:
    config = SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=128,
        enable_chunked_prefill=False,
        prefill_chunk_size=256,
        eos=0,
        num_kvcache_blocks=16,
        kvcache_block_size=4,
    )
    return Scheduler(config)


def test_scheduler_represents_legacy_prefill_as_work():
    scheduler = make_scheduler()
    seq = Sequence(
        [1, 2, 3, 4, 5],
        block_size=4,
    )

    scheduler.add(seq)
    output = scheduler.schedule()

    assert output.decode_seqs == []
    assert len(output.prefill_work) == 1

    work = output.prefill_work[0]

    assert work.seq is seq
    assert work.token_start == 0
    assert work.token_end == 5
    assert work.num_tokens == 5

    assert output.num_decode_tokens == 0
    assert output.num_prefill_tokens == 5
    assert output.num_scheduled_tokens == 5


def test_scheduler_represents_legacy_decode_as_work():
    scheduler = make_scheduler()
    seq = Sequence(
        [1, 2, 3],
        block_size=4,
    )

    scheduler.add(seq)

    prefill_output = scheduler.schedule()
    assert len(prefill_output.prefill_work) == 1

    # Simulate the token sampled by the legacy prefill step.
    scheduler.postprocess(
        [seq],
        [10],
    )

    decode_output = scheduler.schedule()

    assert decode_output.decode_seqs == [seq]
    assert decode_output.prefill_work == []
    assert decode_output.num_decode_tokens == 1
    assert decode_output.num_prefill_tokens == 0
    assert decode_output.num_scheduled_tokens == 1


def test_scheduler_counts_multiple_prefill_queries():
    scheduler = make_scheduler()

    first = Sequence(
        [1, 2, 3],
        block_size=4,
    )
    second = Sequence(
        [4, 5, 6, 7, 8],
        block_size=4,
    )

    scheduler.add(first)
    scheduler.add(second)

    output = scheduler.schedule()

    assert [
        work.seq
        for work in output.prefill_work
    ] == [first, second]

    assert [
        work.num_tokens
        for work in output.prefill_work
    ] == [3, 5]

    assert output.num_decode_tokens == 0
    assert output.num_prefill_tokens == 8
    assert output.num_scheduled_tokens == 8

def test_legacy_prefix_hit_updates_computed_progress():
    scheduler = make_scheduler()

    cached = Sequence(
        [1, 2, 3, 4, 5, 6],
        block_size=4,
    )

    scheduler.block_manager.allocate(cached)
    scheduler.block_manager.deallocate(cached)

    seq = Sequence(
        [1, 2, 3, 4, 9, 10],
        block_size=4,
    )

    scheduler.add(seq)
    output = scheduler.schedule()

    assert seq.num_cached_tokens == 4
    assert seq.num_computed_tokens == 4

    assert len(output.prefill_work) == 1

    work = output.prefill_work[0]

    assert work.seq is seq
    assert work.token_start == 4
    assert work.token_end == 6
    assert work.num_tokens == 2