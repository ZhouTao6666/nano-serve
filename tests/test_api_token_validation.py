from fastapi.testclient import TestClient

from nanovllm.engine.async_llm_engine import RequestOutput
from nanovllm.entrypoints import api_server


def test_token_id_validation_reads_tokenizer_length_once(monkeypatch):
    class FakeTokenizer:
        length_calls = 0

        def __len__(self):
            self.length_calls += 1
            return 151936

    tokenizer = FakeTokenizer()

    class FakeEngine:
        def __init__(self, model_path, **kwargs):
            self.is_running = True

        async def start(self):
            pass

        async def close(self):
            pass

        async def add_request(self, prompt, sampling_params, arrival_time):
            return 1

        async def stream(self, request_id):
            yield RequestOutput(
                request_id=request_id,
                token_id=42,
                text="answer",
                full_text="answer",
                finished=True,
                finish_reason="length",
            )

    monkeypatch.setattr(
        api_server.AutoTokenizer,
        "from_pretrained",
        lambda *args, **kwargs: tokenizer,
    )
    monkeypatch.setattr(api_server, "AsyncLLMEngine", FakeEngine)

    app = api_server.create_app("fake-model", max_model_len=2048)

    with TestClient(app) as client:
        response = client.post(
            "/v1/completions",
            json={"prompt": [1] * 1792, "max_tokens": 1},
        )
        assert response.status_code == 200

        invalid = client.post(
            "/v1/completions",
            json={"prompt": [151936], "max_tokens": 1},
        )
        assert invalid.status_code == 400

    assert tokenizer.length_calls == 1
