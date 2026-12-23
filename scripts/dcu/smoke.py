"""Exercise actual DCU kernels and Qwen3 generation; run through container.sh."""
import importlib.metadata as metadata
import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer
from nanovllm import LLM, SamplingParams

root = Path(os.environ['NANOSERVE_ROOT'])
model = os.environ['NANOSERVE_MODEL']
assert torch.cuda.device_count() == 1
x = torch.ones((16, 16), device='cuda', dtype=torch.bfloat16)
assert (x @ x == 16).all().item()
info = {name: metadata.version(name) for name in ['torch', 'triton', 'flash-attn', 'transformers', 'numpy']}
info['device'] = torch.cuda.get_device_name(0)
print(json.dumps(info, indent=2), flush=True)
tokenizer = AutoTokenizer.from_pretrained(model)
prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': '请用中文回答：中国的首都是哪里？'}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
results = {}
for chunked in (False, True):
    engine = LLM(model, enforce_eager=True, max_model_len=512,
                 max_num_batched_tokens=512, max_num_seqs=4,
                 num_kvcache_blocks=16, gpu_memory_utilization=0.5,
                 enable_chunked_prefill=chunked, chunked_prefill_version='v3', prefill_chunk_size=16)
    try:
        output = engine.generate([prompt], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
        results['v3' if chunked else 'baseline'] = output
        print('chunked=', chunked, output, flush=True)
    finally:
        engine.exit()
assert results['baseline'][0]['token_ids'] == results['v3'][0]['token_ids'], results
(root / '.dcu' / 'smoke-result.json').write_text(json.dumps({'environment': info, 'results': results}, ensure_ascii=False, indent=2))
print('DCU_SMOKE_PASS', flush=True)
