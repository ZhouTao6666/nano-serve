"""Check health, completions and SSE for an already running nano-serve API."""
import argparse
import json
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('url', help='Example: http://NODE:8000')
parser.add_argument('--output', type=Path)
args = parser.parse_args()
base = args.url.rstrip('/')
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with client.open(base + '/health', timeout=10) as response:
    health = json.load(response)
results = {'health': health}
for stream in (False, True):
    body = {'prompt': 'The capital of China is', 'temperature': 0, 'max_tokens': 16, 'stream': stream}
    request = urllib.request.Request(base + '/v1/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with client.open(request, timeout=300) as response:
        text = response.read().decode()
    if stream:
        assert 'data: [DONE]' in text, text
        events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith('data: ') and line != 'data: [DONE]']
        assert any(e['choices'][0].get('text') for e in events), text
        results['stream'] = events
    else:
        result = json.loads(text)
        assert result['choices'][0]['text'], result
        assert result['usage']['completion_tokens'] > 0, result
        results['completion'] = result
print(json.dumps(results, ensure_ascii=False, indent=2))
if args.output:
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
print('DCU_API_PASS')
