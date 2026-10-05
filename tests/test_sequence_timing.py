from nanovllm.engine.sequence import Sequence


def test_sequence_preserves_request_timing():
    arrival_time = 100.0
    admitted_time = 100.25

    seq = Sequence(
        [1, 2, 3],
        block_size=4,
        arrival_time=arrival_time,
        admitted_time=admitted_time,
    )

    assert seq.arrival_time == arrival_time
    assert seq.admitted_time == admitted_time
    assert seq.first_scheduled_time is None
    assert seq.first_token_time is None
    assert seq.finished_time is None
    assert seq.token_timestamps == []


def test_sequence_creates_default_timing():
    seq = Sequence(
        [1, 2, 3],
        block_size=4,
    )

    assert seq.arrival_time > 0
    assert seq.admitted_time > 0
    assert seq.admitted_time >= seq.arrival_time
