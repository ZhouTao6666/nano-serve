"""BF16 Qwen3-30B-A3B TP2 per-rank microbenchmarks, without model or serving."""
import json
import statistics

import torch
import torch.nn.functional as F

from nanovllm.layers.moe_pointwise import fused_normalized_topk, fused_swiglu


def eager_swiglu(packed):
    gate, up = packed.chunk(2, dim=-1)
    return F.silu(gate) * up


def eager_router(logits):
    weights, ids = logits.softmax(dim=-1, dtype=torch.float32).topk(8)
    return (weights / weights.sum(-1, keepdim=True)).to(logits.dtype), ids


def compare_router(logits):
    reference, reference_ids = eager_router(logits)
    weights, ids = fused_normalized_topk(logits, 8)
    selected = logits.gather(1, ids)
    torch.testing.assert_close(selected, logits.gather(1, reference_ids), rtol=0, atol=0)
    assert (ids.sort().values.diff(dim=-1) != 0).all()
    torch.testing.assert_close(weights, reference, rtol=0.008, atol=1e-6)
    changed = (ids.sort().values != reference_ids.sort().values).any(-1)
    return dict(tied_set_changes=int(changed.sum()), max_weight_error=float((weights-reference).abs().max()))


def timings(functions, mode):
    launches = 32
    for fn in functions:
        for _ in range(8):
            fn()
    torch.cuda.synchronize()
    if mode == "graph":
        graphs = []
        for fn in functions:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(launches):
                    fn()
            graphs.append(graph)
        runs = [g.replay for g in graphs]
    else:
        def batch(fn):
            def run():
                for _ in range(launches):
                    fn()
            return run
        runs = [batch(fn) for fn in functions]
    samples = [[], []]
    for r in range(11):
        for i in (range(2) if r % 2 == 0 else reversed(range(2))):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            runs[i]()
            end.record()
            end.synchronize()
            if r:
                samples[i].append(start.elapsed_time(end) * 1000 / launches)
    ref, fused = map(statistics.median, samples)
    return dict(eager_us=ref, fused_us=fused, speedup=ref/fused)


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    opts = dict(dtype=torch.bfloat16, device="cuda")
    print(json.dumps(dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                          dtype="bf16", experts=128, k=8, local_width=384)), flush=True)
    compare_router(torch.zeros(4, 128, **opts))
    for tokens in (1, 16, 64, 128, 512):
        packed = torch.randn(tokens*8, 2*384, **opts)
        logits = torch.randn(tokens, 128, **opts)
        ref, out = eager_swiglu(packed), fused_swiglu(packed)
        torch.testing.assert_close(out, ref, rtol=0.008, atol=2e-6)
        for op, functions, validation in (
            ("swiglu", (lambda: eager_swiglu(packed), lambda: fused_swiglu(packed)),
             dict(max_abs_error=float((out-ref).abs().max()))),
            ("router", (lambda: eager_router(logits), lambda: fused_normalized_topk(logits, 8)),
             compare_router(logits)),
        ):
            result = {mode: timings(functions, mode) for mode in ("eager", "graph")}
            print(json.dumps(dict(op=op, tokens=tokens, **validation, **result)), flush=True)


if __name__ == "__main__":
    main()
