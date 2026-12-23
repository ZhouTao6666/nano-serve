"""Qwen3 MoE with a replicated router and tensor- or expert-parallel experts."""
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from nanovllm.layers.linear import MergedColumnParallelLinear, RowParallelLinear, divide


class Expert(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(hidden, [intermediate, intermediate])
        self.down_proj = RowParallelLinear(intermediate, hidden)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        # Reduce after combining experts, once per layer.
        return F.linear(F.silu(gate) * up, self.down_proj.weight)


class PackedExperts(nn.Module):
    """Contiguous expert banks with TP-sharded or rank-local complete experts.

    Attention TP replicates every token's hidden state on all ranks. EP can
    therefore select local experts directly, then all-reduce their outputs.
    """

    def __init__(self, config):
        super().__init__()
        from nanovllm.layers.grouped_moe import fused_experts

        self.host_schedule = config.moe_backend == "fused-host"
        self.kernel = fused_experts
        self.rank = dist.get_rank()
        self.expert_parallel = getattr(config, "enable_expert_parallel", False)
        experts, hidden = config.num_experts, config.hidden_size
        self.width = config.moe_intermediate_size
        self.expert_start = 0
        if self.expert_parallel:
            experts = divide(experts, dist.get_world_size())
            self.expert_start = self.rank * experts
        else:
            self.width = divide(self.width, dist.get_world_size())
        self.gate_up = nn.Parameter(torch.empty(experts, 2 * self.width, hidden))
        self.down = nn.Parameter(torch.empty(experts, hidden, self.width))

    def load_expert_weight(self, expert_id, projection, weight):
        expert_id -= self.expert_start
        if not 0 <= expert_id < self.gate_up.size(0):
            return
        start = 0 if self.expert_parallel else self.rank * self.width
        if projection == "down_proj":
            self.down.data[expert_id].copy_(weight.narrow(1, start, self.width))
        else:
            offset = {"gate_proj": 0, "up_proj": self.width}[projection]
            self.gate_up.data[expert_id].narrow(0, offset, self.width).copy_(
                weight.narrow(0, start, self.width)
            )

    def forward(self, x, weights, ids):
        if self.expert_parallel:
            local_ids = ids.int() - self.expert_start
            local_ids = torch.where(
                (local_ids >= 0) & (local_ids < self.gate_up.size(0)),
                local_ids, self.gate_up.size(0),
            )
            return self.kernel(x, self.gate_up, self.down, weights, local_ids,
                               zero_invalid=True)
        if self.host_schedule:
            return self.kernel(x, self.gate_up, self.down, weights, ids.int(), host_schedule=True)
        return self.kernel(x, self.gate_up, self.down, weights, ids.int())


class Qwen3SparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.top_k = config.num_experts_per_tok
        self.normalize = config.norm_topk_prob
        self.world_size = dist.get_world_size()
        self.fused = getattr(config, "moe_backend", "eager") in ("fused", "fused-host")
        if self.fused:
            self.experts = PackedExperts(config)
            return
        self.experts = nn.ModuleList(
            Expert(config.hidden_size, config.moe_intermediate_size)
            for _ in range(config.num_experts)
        )

    def forward(self, x):
        probs = self.gate(x).softmax(dim=-1, dtype=torch.float32)
        weights, ids = probs.topk(self.top_k, dim=-1)
        if self.normalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights.to(x.dtype)
        if self.fused:
            output = self.experts(x, weights, ids)
        else:
            output = self.eager_experts(x, weights, ids)
        if self.world_size > 1:
            # TP combines partial MLP channels. EP combines disjoint experts.
            dist.all_reduce(output)
        return output

    def eager_experts(self, x, weights, ids):
        # Group token/expert assignments in one sort and one device-to-host transfer.
        order = ids.flatten().argsort(stable=True)
        counts = torch.bincount(ids.flatten(), minlength=len(self.experts)).tolist()
        output = torch.zeros_like(x)
        for expert, assignments in zip(self.experts, order.split(counts)):
            if assignments.numel():
                tokens = assignments // self.top_k
                values = expert(x[tokens]) * weights.flatten()[assignments, None]
                output.index_add_(0, tokens, values)
        return output
