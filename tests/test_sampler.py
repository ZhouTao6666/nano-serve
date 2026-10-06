import pytest

from nanovllm import SamplingParams


def test_zero_temperature_is_allowed():
    params = SamplingParams(
        temperature=0,
        max_tokens=16,
    )

    assert params.temperature == 0


def test_negative_temperature_is_rejected():
    with pytest.raises(AssertionError):
        SamplingParams(
            temperature=-0.1,
            max_tokens=16,
        )


import torch

from nanovllm.layers.sampler import Sampler


def test_all_greedy():
    sampler = Sampler()

    logits = torch.tensor(
        [
            [0.1, 3.0, 0.5],
            [2.0, 0.1, 1.0],
        ],
        device="cuda",
    )

    temperatures = torch.tensor(
        [0.0, 0.0],
        device="cuda",
    )

    result = sampler(
        logits,
        temperatures,
        "greedy",
    )

    assert result.tolist() == [1, 0]

def test_all_random():
    sampler = Sampler()

    logits = torch.tensor(
        [
            [0.1, 3.0, 0.5],
            [2.0, 0.1, 1.0],
        ],
        device="cuda",
    )

    temperatures = torch.tensor(
        [0.6, 0.8],
        device="cuda",
    )

    result = sampler(
        logits,
        temperatures,
        "random",
    )

    assert result.shape == (2,)
    assert torch.all(result >= 0)
    assert torch.all(result < 3)

def test_mixed_sampling():
    sampler = Sampler()

    logits = torch.tensor(
        [
            [0.1, 3.0, 0.5],
            [2.0, 0.1, 1.0],
        ],
        device="cuda",
    )

    temperatures = torch.tensor(
        [0.0, 0.8],
        device="cuda",
    )

    result = sampler(
        logits,
        temperatures,
        "mixed",
    )

    # A greedy request must select the largest logit.
    assert result[0].item() == 1

    # For a random request, only verify the valid token range.
    assert 0 <= result[1].item() < 3

