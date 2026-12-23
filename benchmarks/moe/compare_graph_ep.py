"""Validate TP/EP expert banks and graph replay using a checkpoint's first MoE layer."""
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
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    cfg = AutoConfig.from_pretrained(args.model)
    blocks = {}
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        for backend in ("fused", "ep"):
            cfg.moe_backend = "fused"
            cfg.enable_expert_parallel = backend == "ep"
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
                for block in blocks.values():
                    block.experts.load_expert_weight(expert_id, projection, weight)
    results = []
    torch.manual_seed(42)
    for tokens in (1, 7, 16, 64):
        x = torch.randn(tokens, cfg.hidden_size, device="cuda")
        dist.broadcast(x, 0)
        ref = blocks["fused"](x).float()
        ep = blocks["ep"](x).float()
        rel = ((ep-ref).norm()/ref.norm()).item()
        assert rel < 0.02, (tokens, rel)
        for backend, block in blocks.items():
            # Warm up the allocator, Triton specializations, and collectives
            # before capture on a side stream, as required by torch.cuda.graph.
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    block(x)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = block(x)
            errors = []
            for _ in range(5):
                x.normal_()
                dist.broadcast(x, 0)
                expected = block(x).clone()
                graph.replay()
                torch.cuda.synchronize()
                error = ((captured.float()-expected.float()).norm()/expected.float().norm()).item()
                errors.append(error)
                assert error < 0.002, (backend, tokens, error)
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            times = {}
            for mode in ("eager", "graph"):
                start.record()
                for _ in range(20):
                    if mode == "graph":
                        graph.replay()
                    else:
                        block(x)
                stop.record()
                stop.synchronize()
                times[mode] = start.elapsed_time(stop)/20
            if rank == 0:
                row = dict(tokens=tokens, backend=backend, ep_vs_tp_relative_l2=rel,
                           replay_errors=errors, ms=times)
                results.append(row)
                print(json.dumps(row), flush=True)
                (args.output_dir / "block.json").write_text(json.dumps(results, indent=2))
            del graph, captured
            torch.cuda.synchronize()
    # Both all-local and all-remote routing must be safe for every EP rank.
    block = blocks["ep"]
    for offset in (0, cfg.num_experts // 2):
        x = torch.randn(3, cfg.hidden_size, device="cuda")
        dist.broadcast(x, 0)
        ids = torch.arange(offset, offset+8, device="cuda").expand(3, -1).contiguous()
        weights = torch.full((3, 8), 1/8, device="cuda")
        partial = block.experts(x, weights, ids)
        if offset != block.experts.expert_start:
            assert torch.count_nonzero(partial).item() == 0
        ref = blocks["fused"].experts(x, weights, ids)
        dist.all_reduce(partial)
        dist.all_reduce(ref)
        rel = ((partial.float()-ref.float()).norm()/ref.float().norm()).item()
        assert rel < 0.02, rel
    if rank == 0:
        (args.output_dir / "edge-cases.COMPLETE").write_text("All-local and all-remote routing passed\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
