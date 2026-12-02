import os

import pytest
import torch

from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sampling_params import SamplingParams


@pytest.mark.integration
def test_v3_mixed_greedy_matches_legacy_and_preemption_replay():
    path = os.environ.get("NANOVLLM_MODEL_PATH", "/home/zhouziye/huggingface/Qwen3-0.6B")
    if not torch.cuda.is_available() or not os.path.isdir(path):
        pytest.skip("CUDA + model required")
    results = []
    for version, blocks in [("off", 8), ("v3", 8), ("v3", 2)]:
        engine = LLMEngine(path, max_model_len=1024, max_num_batched_tokens=1024,
                           max_num_seqs=4, num_kvcache_blocks=blocks,
                           enforce_eager=False, enable_chunked_prefill=version != "off",
                           chunked_prefill_version="v3", prefill_chunk_size=127)
        try:
            prompts = [engine.tokenizer.encode("Explain how a computer works. " * 70)[:300],
                       engine.tokenizer.encode("Describe the ocean and its animals. " * 70)[:400]]
            params = SamplingParams(temperature=0, max_tokens=12, ignore_eos=True)
            ids = [engine.add_request(prompt, params) for prompt in prompts]
            outputs = {}
            saw_mixed = False
            for _ in range(200):
                if engine.is_finished():
                    break
                for events, finished, _ in engine.step_with_event_batches():
                    outputs.update(dict(finished))
                saw_mixed |= any(s.num_completion_tokens > 0 for s in engine.scheduler.running) and any(s.is_prefilling for s in engine.scheduler.running)
            assert engine.is_finished()
            assert len(engine.scheduler.block_manager.free_block_ids) == blocks
            results.append([outputs[i] for i in ids])
            if version == "v3" and blocks == 8:
                assert saw_mixed
            if blocks == 2:
                assert engine.scheduler.total_preemptions > 0
        finally:
            engine.exit()
    assert results[0] == results[1] == results[2]
