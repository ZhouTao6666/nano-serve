import json

import httpx
import pytest

from benchmarks.serving.client import send_request


class FragmentedStream(httpx.AsyncByteStream):
    def __init__(self, data, chunk_size):
        self.data = data
        self.chunk_size = chunk_size

    async def __aiter__(self):
        for start in range(0, len(self.data), self.chunk_size):
            yield self.data[start:start + self.chunk_size]


@pytest.mark.asyncio
@pytest.mark.parametrize('newline', ['\n', '\r\n', '\r'])
@pytest.mark.parametrize('chunk_size', [1, 31, 4096])
async def test_stream_preserves_unicode_line_separators(newline, chunk_size):
    texts = ['中文\u0085\u2028\u2029文本', 'done']
    events = [dict(id='test', choices=[dict(text=text, finish_reason=None)],
                   nanovllm=dict(token_id=index + 10)) for index, text in enumerate(texts)]
    wire = ''.join('data: ' + json.dumps(e, ensure_ascii=False) + newline * 2 for e in events)
    wire += 'data: [DONE]' + newline * 2

    async def handler(request):
        return httpx.Response(200, headers={'content-type': 'text/event-stream; charset=utf-8'},
                              stream=FragmentedStream(wire.encode(), chunk_size))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await send_request(client, 'http://test/v1/completions', 0, 'prompt', 1, 2)
    assert result.success, result.error
    assert result.output_tokens == 2
    assert result.token_ids == [10, 11]
