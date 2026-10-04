from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus


def make_scheduler() -> Scheduler:
    config = SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=128,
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

    scheduled, is_prefill = scheduler.schedule()

    assert is_prefill is True
    assert scheduled == [seq]
    assert seq.status == SequenceStatus.RUNNING
    assert len(scheduler.block_manager.used_block_ids) == 2

    assert scheduler.abort(seq.seq_id) is True

    assert len(scheduler.running) == 0
    assert len(scheduler.block_manager.used_block_ids) == 0
    assert len(scheduler.block_manager.free_block_ids) == 8
    assert seq.block_table == []
    assert seq.status == SequenceStatus.ABORTED

    assert scheduler.abort(seq.seq_id) is False
