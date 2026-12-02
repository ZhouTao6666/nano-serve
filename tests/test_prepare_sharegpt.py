from benchmarks.serving.prepare_sharegpt import distribution, first_pair


def test_first_pair_preserves_text_and_ignores_later_turns():
    record = {"conversations": [
        {"from": "human", "value": " question "},
        {"from": "gpt", "value": "answer"},
        {"from": "human", "value": "later"},
    ]}
    assert first_pair(record) == (" question ", "answer")


def test_invalid_pairs():
    for record in (None, {}, {"conversations": []},
                   {"conversations": [None, None]},
                   {"conversations": [{"from": "human", "value": " "},
                                      {"from": "gpt", "value": "answer"}]}):
        assert first_pair(record) is None


def test_distribution_boundaries_and_empty():
    rows = [{"input_tokens": n, "output_tokens": 1, "total_tokens": n + 1}
            for n in (256, 257, 2048, 2049, 8192, 8193)]
    bins = distribution(rows)["input_bins"]
    assert bins["1-256"]["count"] == 1
    assert bins["257-512"]["count"] == 1
    assert bins["1537-2048"]["count"] == 1
    assert bins["2049-4096"]["count"] == 1
    assert bins["4097-8192"]["count"] == 1
    assert bins["8193+"]["count"] == 1
    assert distribution([])["input_tokens"] == {"count": 0}
