"""Compare a checkpoint's first sparse block across backends, using torchrun."""
import argparse
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from transformers import AutoConfig

from nanovllm.models.qwen3_moe import Qwen3SparseMoeBlock


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    cfg = AutoConfig.from_pretrained(args.model)
    blocks = {}
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        for backend in ("eager", "fused"):
            cfg.moe_backend = backend
            blocks[backend] = Qwen3SparseMoeBlock(cfg)
    prefix = "model.layers.0.mlp."
    shards = defaultdict(list)
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    for name, file in index["weight_map"].items():
        if name.startswith(prefix):
            shards[file].append(name)
    assert sum(map(len, shards.values())) == 1 + 3 * cfg.num_experts
    for file, names in shards.items():
        with safe_open(args.model / file, framework="pt", device="cpu") as handle:
            for name in names:
                weight = handle.get_tensor(name)
                if name == prefix + "gate.weight":
                    for block in blocks.values():
                        block.gate.weight.copy_(weight)
                    continue
                _, expert_id, projection, _ = name[len(prefix):].split(".")
                expert_id = int(expert_id)
                expert = blocks["eager"].experts[expert_id]
                if projection == "down_proj":
                    expert.down_proj.weight_loader(expert.down_proj.weight, weight)
                else:
                    expert.gate_up_proj.weight_loader(expert.gate_up_proj.weight, weight,
                                                     {"gate_proj": 0, "up_proj": 1}[projection])
                blocks["fused"].experts.load_expert_weight(expert_id, projection, weight)
    torch.manual_seed(42)
    for tokens in (1, 16, 64, 512):
        x = torch.randn(tokens, cfg.hidden_size, device="cuda")
        dist.broadcast(x, 0)
        ref = blocks["eager"](x).float()
        out = blocks["fused"](x).float()
        err = (out - ref).norm() / ref.norm()
        cosine = torch.nn.functional.cosine_similarity(ref, out).min()
        assert err.item() < 0.015 and cosine.item() > 0.999, (tokens, err, cosine)
        timings = defaultdict(list)
        for _ in range(7):
            for name, block in blocks.items():
                dist.barrier()
                torch.cuda.synchronize()
                start = time.perf_counter()
                block(x)
                torch.cuda.synchronize()
                timings[name].append((time.perf_counter() - start) * 1000)
        if rank == 0:
            print(json.dumps(dict(tokens=tokens, relative_l2=err.item(),
                                  min_cosine=cosine.item(),
                                  median_ms={k: statistics.median(v[1:]) for k, v in timings.items()})),
                  flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
