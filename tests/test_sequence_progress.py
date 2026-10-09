import pytest

from nanovllm.engine.sequence import Sequence


def test_sequence_starts_with_uncomputed_prompt():
    seq = Sequence(
        [1, 2, 3, 4],
        block_size=4,
    )

    assert seq.num_prompt_tokens == 4
    assert seq.num_computed_tokens == 0
    assert seq.remaining_prefill_tokens == 4
    assert seq.is_prefilling is True
    assert seq.is_decoding is False


def test_sequence_tracks_prefill_and_decode_progress():
    seq = Sequence(
        [1, 2, 3, 4],
        block_size=4,
    )

    seq.advance_computed_tokens(2)

    assert seq.num_computed_tokens == 2
    assert seq.remaining_prefill_tokens == 2
    assert seq.is_prefilling is True
    assert seq.is_decoding is False

    seq.advance_computed_tokens(2)

    assert seq.num_computed_tokens == 4
    assert seq.remaining_prefill_tokens == 0
    assert seq.is_prefilling is False
    assert seq.is_decoding is True

    # Sampling appends a token, but that token has not passed through
    # the model yet and therefore does not have a valid KV entry.
    seq.append_token(10)

    assert len(seq) == 5
    assert seq.num_computed_tokens == 4
    assert len(seq) == seq.num_computed_tokens + 1
    assert seq.num_completion_tokens == 1
    assert seq.is_decoding is True

    # The next decode forward computes the previously sampled token.
    seq.advance_computed_tokens(1)

    assert seq.num_computed_tokens == 5
    assert seq.num_computed_tokens == len(seq)


def test_sequence_rejects_invalid_computed_progress():
    seq = Sequence(
        [1, 2, 3],
        block_size=4,
    )

    with pytest.raises(
        ValueError,
        match="greater than 0",
    ):
        seq.advance_computed_tokens(0)

    with pytest.raises(
        ValueError,
        match="greater than 0",
    ):
        seq.advance_computed_tokens(-1)

    with pytest.raises(
        ValueError,
        match="cannot exceed",
    ):
        seq.advance_computed_tokens(4)

    assert seq.num_computed_tokens == 0


def test_sequence_worker_state_preserves_computed_tokens():
    seq = Sequence(
        [1, 2, 3, 4],
        block_size=4,
    )
    seq.advance_computed_tokens(2)

    state = seq.__getstate__()

    restored = Sequence.__new__(Sequence)
    restored.__setstate__(state)

    assert restored.num_tokens == 4
    assert restored.num_prompt_tokens == 4
    assert restored.num_cached_tokens == 0
    assert restored.num_computed_tokens == 2
    assert restored.remaining_prefill_tokens == 2
    assert restored.is_prefilling is True