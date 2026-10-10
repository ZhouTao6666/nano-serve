from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence


def make_scheduler(
    max_num_batched_tokens: int = 8,
    prefill_chunk_size: int = 4,
    max_num_seqs: int = 8,
) -> Scheduler:
    config = SimpleNamespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=(
            max_num_batched_tokens
        ),
        enable_chunked_prefill=True,
        prefill_chunk_size=prefill_chunk_size,
        eos=0,
        num_kvcache_blocks=64,
        kvcache_block_size=4,
    )
    return Scheduler(config)


def complete_prefill_and_sample(
    scheduler: Scheduler,
    seq: Sequence,
    sampled_token_id: int = 10,
) -> None:
    scheduler.add(seq)

    while seq.is_prefilling:
        output = scheduler.schedule()

        work = next(
            work
            for work in output.prefill_work
            if work.seq is seq
        )

        seq.advance_computed_tokens(
            work.num_tokens
        )

    # Simulate sampling the first completion token after
    # the final prefill chunk.
    scheduler.postprocess(
        [seq],
        [sampled_token_id],
    )


def test_chunked_prefill_respects_chunk_boundaries():
    scheduler = make_scheduler(
        max_num_batched_tokens=8,
        prefill_chunk_size=4,
    )
    seq = Sequence(
        list(range(10)),
        block_size=4,
    )

    scheduler.add(seq)

    first = scheduler.schedule()
    first_work = first.prefill_work[0]

    assert first.decode_seqs == []
    assert first_work.seq is seq
    assert first_work.token_start == 0
    assert first_work.token_end == 4
    assert first_work.num_tokens == 4
    assert first.num_prefill_tokens == 4
    assert first.num_scheduled_tokens == 4

    # Scheduling creates a plan but must not commit progress.
    assert seq.num_computed_tokens == 0

    seq.advance_computed_tokens(
        first_work.num_tokens
    )

    second = scheduler.schedule()
    second_work = second.prefill_work[0]

    assert second_work.token_start == 4
    assert second_work.token_end == 8
    assert second_work.num_tokens == 4

    seq.advance_computed_tokens(
        second_work.num_tokens
    )

    third = scheduler.schedule()
    third_work = third.prefill_work[0]

    assert third_work.token_start == 8
    assert third_work.token_end == 10
    assert third_work.num_tokens == 2


def test_chunked_scheduler_continues_partial_prefill_first():
    scheduler = make_scheduler(
        max_num_batched_tokens=4,
        prefill_chunk_size=4,
    )
    partial = Sequence(
        list(range(10)),
        block_size=4,
    )
    new_request = Sequence(
        [20, 21, 22],
        block_size=4,
    )

    scheduler.add(partial)

    first = scheduler.schedule()
    first_work = first.prefill_work[0]
    partial.advance_computed_tokens(
        first_work.num_tokens
    )

    scheduler.add(new_request)

    second = scheduler.schedule()

    assert len(second.prefill_work) == 1
    assert second.prefill_work[0].seq is partial
    assert second.prefill_work[0].token_start == 4
    assert second.prefill_work[0].token_end == 8

    assert list(scheduler.waiting) == [
        new_request
    ]


def test_chunked_scheduler_prioritizes_decode():
    scheduler = make_scheduler(
        max_num_batched_tokens=6,
        prefill_chunk_size=4,
    )

    decoding = Sequence(
        [1, 2, 3],
        block_size=4,
    )
    complete_prefill_and_sample(
        scheduler,
        decoding,
    )

    first_prefill = Sequence(
        list(range(20, 28)),
        block_size=4,
    )
    second_prefill = Sequence(
        list(range(30, 38)),
        block_size=4,
    )

    scheduler.add(first_prefill)
    scheduler.add(second_prefill)

    output = scheduler.schedule()

    assert output.decode_seqs == [decoding]
    assert output.num_decode_tokens == 1

    assert [
        work.seq
        for work in output.prefill_work
    ] == [
        first_prefill,
        second_prefill,
    ]

    assert [
        work.num_tokens
        for work in output.prefill_work
    ] == [4, 1]

    assert output.num_prefill_tokens == 5
    assert output.num_scheduled_tokens == 6


def test_short_prompt_can_finish_before_long_prompt():
    scheduler = make_scheduler(
        max_num_batched_tokens=8,
        prefill_chunk_size=4,
    )

    long_prompt = Sequence(
        list(range(10)),
        block_size=4,
    )
    short_prompt = Sequence(
        [20, 21, 22],
        block_size=4,
    )

    scheduler.add(long_prompt)
    scheduler.add(short_prompt)

    output = scheduler.schedule()

    assert [
        work.seq
        for work in output.prefill_work
    ] == [
        long_prompt,
        short_prompt,
    ]

    for work in output.prefill_work:
        work.seq.advance_computed_tokens(
            work.num_tokens
        )

    assert long_prompt.is_prefilling is True
    assert long_prompt.remaining_prefill_tokens == 6

    assert short_prompt.is_prefilling is False
    assert short_prompt.remaining_prefill_tokens == 0

def test_chunked_admission_does_not_publish_uncomputed_blocks():
    scheduler = make_scheduler(
        max_num_batched_tokens=4,
        prefill_chunk_size=4,
    )

    seq = Sequence(
        list(range(8)),
        block_size=4,
    )

    scheduler.add(seq)
    output = scheduler.schedule()

    assert len(output.prefill_work) == 1
    assert len(seq.block_table) == 2

    assert all(
        scheduler.block_manager.blocks[
            block_id
        ].hash
        == -1
        for block_id in seq.block_table
    )