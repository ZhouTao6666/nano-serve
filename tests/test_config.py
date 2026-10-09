from types import SimpleNamespace

import pytest

import nanovllm.config as config_module
from nanovllm.config import Config


@pytest.fixture
def mock_model_config(monkeypatch):
    monkeypatch.setattr(
        config_module.os.path,
        "isdir",
        lambda _: True,
    )
    monkeypatch.setattr(
        config_module.AutoConfig,
        "from_pretrained",
        lambda _: SimpleNamespace(
            max_position_embeddings=4096,
        ),
    )


def test_chunked_prefill_config_defaults(
    mock_model_config,
):
    config = Config(
        model="/fake/model",
    )

    assert config.enable_chunked_prefill is False
    assert config.prefill_chunk_size == 256


def test_chunked_prefill_config_accepts_explicit_values(
    mock_model_config,
):
    config = Config(
        model="/fake/model",
        enable_chunked_prefill=True,
        prefill_chunk_size=128,
    )

    assert config.enable_chunked_prefill is True
    assert config.prefill_chunk_size == 128


@pytest.mark.parametrize(
    "prefill_chunk_size",
    [0, -1],
)
def test_chunked_prefill_config_rejects_invalid_size(
    mock_model_config,
    prefill_chunk_size,
):
    with pytest.raises(AssertionError):
        Config(
            model="/fake/model",
            prefill_chunk_size=prefill_chunk_size,
        )