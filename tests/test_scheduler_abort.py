from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus


def make_scheduler(
    enable_chunked_prefill: bool = False,
    max_num_batched_tokens: int = 128,
    prefill_chunk_size: int = 256,
) -> Scheduler:
    config = SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=(
            max_num_batched_tokens
        ),
        enable_chunked_prefill=(
            enable_chunked_prefill
        ),
        prefill_chunk_size=prefill_chunk_size,
        eos=0,
        num_kvcache_blocks=8,
        kvcache_block_size=4,
    )
    return Scheduler(config)


def test_abort_waiting_sequence():
    scheduler = make_scheduler()
    seq = Sequence(
        [1, 2, 3],
        block_size=4,
    )

    scheduler.add(seq)

    assert len(scheduler.waiting) == 1
    assert scheduler.abort(seq.seq_id) is True

    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 0
    assert seq.status == SequenceStatus.ABORTED

    assert scheduler.abort(seq.seq_id) is False


def test_abort_running_sequence_releases_blocks():
    scheduler = make_scheduler()
    seq = Sequence(
        [1, 2, 3, 4, 5],
        block_size=4,
    )

    scheduler.add(seq)

    output = scheduler.schedule()

    assert output.decode_seqs == []
    assert len(output.prefill_work) == 1
    assert output.prefill_work[0].seq is seq
    assert output.prefill_work[0].token_start == 0
    assert output.prefill_work[0].token_end == 5
    assert output.num_decode_tokens == 0
    assert output.num_prefill_tokens == 5
    assert output.num_scheduled_tokens == 5


    assert seq.status == SequenceStatus.RUNNING
    assert len(scheduler.block_manager.used_block_ids) == 2

    assert scheduler.abort(seq.seq_id) is True

    assert len(scheduler.running) == 0
    assert len(scheduler.block_manager.used_block_ids) == 0
    assert len(scheduler.block_manager.free_block_ids) == 8
    assert seq.block_table == []
    assert seq.status == SequenceStatus.ABORTED

    assert scheduler.abort(seq.seq_id) is False

def test_abort_partial_prefill_releases_all_blocks():
    scheduler = make_scheduler(
        enable_chunked_prefill=True,
        max_num_batched_tokens=4,
        prefill_chunk_size=4,
    )
    seq = Sequence(
        list(range(10)),
        block_size=4,
    )

    scheduler.add(seq)

    output = scheduler.schedule()

    assert output.decode_seqs == []
    assert len(output.prefill_work) == 1

    work = output.prefill_work[0]

    assert work.seq is seq
    assert work.token_start == 0
    assert work.token_end == 4

    # Simulate successful execution of the first chunk.
    seq.advance_computed_tokens(
        work.num_tokens
    )

    assert seq.num_computed_tokens == 4
    assert seq.remaining_prefill_tokens == 6
    assert seq.is_prefilling is True

    # The correctness MVP reserves all prompt blocks.
    assert len(seq.block_table) == 3
    assert (
        len(
            scheduler.block_manager.used_block_ids
        )
        == 3
    )

    assert scheduler.abort(seq.seq_id) is True

    assert seq.status == SequenceStatus.ABORTED
    assert seq.num_computed_tokens == 0
    assert seq.num_cached_tokens == 0
    assert seq.block_table == []

    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 0
    assert scheduler.is_finished() is True

    assert (
        len(
            scheduler.block_manager.used_block_ids
        )
        == 0
    )
    assert (
        len(
            scheduler.block_manager.free_block_ids
        )
        == 8
    )

    assert scheduler.total_aborts == 1

    # A terminal request cannot be aborted twice.
    assert scheduler.abort(seq.seq_id) is False
    assert scheduler.total_aborts == 1
