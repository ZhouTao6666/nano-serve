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

def test_ipc_name_is_unique_and_preserved_for_workers(mock_model_config):
    import pickle

    first = Config(model="/fake/model")
    second = Config(model="/fake/model")
    assert first.ipc_name != second.ipc_name
    worker_config = pickle.loads(pickle.dumps(first))
    assert worker_config.ipc_name == first.ipc_name


@pytest.mark.parametrize(
    "backend,eager,ep,valid",
    [("fused", False, False, True), ("fused", False, True, True),
     ("eager", False, False, False), ("eager", True, True, False)],
)
def test_moe_graph_and_expert_parallel_configuration(monkeypatch, backend, eager, ep, valid):
    monkeypatch.setattr(config_module.os.path, "isdir", lambda _: True)
    monkeypatch.setattr(
        config_module.AutoConfig, "from_pretrained",
        lambda _: SimpleNamespace(model_type="qwen3_moe", num_experts=128,
                                  max_position_embeddings=4096),
    )
    kwargs = dict(model="/fake/model", moe_backend=backend,
                  enforce_eager=eager, enable_expert_parallel=ep, tensor_parallel_size=2)
    if valid:
        config = Config(**kwargs)
        assert config.hf_config.enable_expert_parallel == ep
        assert config.hf_config.moe_backend == backend
    else:
        with pytest.raises(ValueError):
            Config(**kwargs)
