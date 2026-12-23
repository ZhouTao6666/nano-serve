"""Device-resident expert assignment and grouped projections for BF16/FP16 MoE."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _project(X, W, Y, ORDER, TOKEN_ENDS, TILE_ENDS, TILE_EXPERT, ROUTE_WEIGHT,
             N: tl.constexpr, K: tl.constexpr, EXPERTS: tl.constexpr,
             INPUT_GROUP: tl.constexpr, WEIGHT_OUTPUT: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    expert = tl.load(TILE_EXPERT + tile)
    # The launch size is bounded using only tensor shapes. Padded tiles exit
    # on the device, so the host never needs the actual number of active tiles.
    if expert < EXPERTS:
        first_tile = tl.load(TILE_ENDS + expert - 1, mask=expert > 0, other=0)
        first_token = tl.load(TOKEN_ENDS + expert - 1, mask=expert > 0, other=0)
        end = tl.load(TOKEN_ENDS + expert)
        rows = first_token + (tile - first_tile) * BM + tl.arange(0, BM)
        assignment = tl.load(ORDER + rows, mask=rows < end, other=0)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        inner = tl.arange(0, BK)
        x = X + (assignment // INPUT_GROUP)[:, None] * K
        w = W + expert.to(tl.int64) * N * K + cols[None, :] * K
        acc = tl.full((BM, BN), 0, tl.float32)
        for step in range(tl.cdiv(K, BK)):
            k = step * BK + inner
            a = tl.load(x + k[None, :], mask=(rows < end)[:, None] & (k < K)[None, :], other=0)
            b = tl.load(w + k[:, None], mask=(k < K)[:, None] & (cols < N)[None, :], other=0)
            acc += tl.dot(a, b)
        if WEIGHT_OUTPUT:
            scale = tl.load(ROUTE_WEIGHT + assignment)
            acc = acc.to(X.dtype.element_ty).to(tl.float32) * scale[:, None]
        tl.store(Y + assignment[:, None] * N + cols[None, :], acc,
                 mask=(rows < end)[:, None] & (cols < N)[None, :])


@triton.jit
def _combine(PARTIALS, EXPERT_ORDER, OUTPUT, K: tl.constexpr, H: tl.constexpr,
             BLOCK: tl.constexpr):
    token = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dtype = PARTIALS.dtype.element_ty
    total = tl.full((BLOCK,), 0, dtype)
    # Match the baseline's ascending expert order and rounding after each add.
    for j in tl.static_range(K):
        slot = tl.load(EXPERT_ORDER + token * K + j)
        value = tl.load(PARTIALS + (token * K + slot) * H + cols,
                        mask=cols < H, other=0)
        total = (total.to(tl.float32) + value.to(tl.float32)).to(dtype)
    tl.store(OUTPUT + token * H + cols, total, mask=cols < H)


def fused_experts(x, gate_up, down, weights, ids, zero_invalid=False, host_schedule=False):
    tokens, top_k = ids.shape
    expert_count = gate_up.size(0)
    assignments = tokens * top_k
    if assignments == 0:
        return torch.empty_like(x)
    bm, bn, bk = 16, 64, 32
    device = x.device
    sorted_ids, order = ids.flatten().sort()
    expert_ids = torch.arange(expert_count, device=device, dtype=ids.dtype)
    max_tiles = min(assignments, triton.cdiv(assignments, bm) + expert_count - 1)
    if host_schedule:
        counts = torch.bincount(ids.flatten().long(), minlength=expert_count).tolist()
        ends, tile_ends, tile_experts = [], [], []
        token_end = 0
        for expert, count in enumerate(counts):
            token_end += count
            ends.append(token_end)
            tile_experts.extend([expert] * triton.cdiv(count, bm))
            tile_ends.append(len(tile_experts))
        tile_experts.extend([expert_count] * (max_tiles - len(tile_experts)))
        # Copy the complete CPU-built schedule once; both projections consume it.
        schedule = torch.tensor(ends + tile_ends + tile_experts, dtype=torch.int32, device=device)
        ends, tile_ends, tile_experts = schedule.split([expert_count, expert_count, max_tiles])
    else:
        ends = torch.searchsorted(sorted_ids, expert_ids, right=True, out_int32=True)
        counts = torch.diff(ends, prepend=ends.new_zeros(1))
        tile_ends = ((counts + bm - 1) // bm).cumsum(0, dtype=torch.int32)
        tiles = torch.arange(max_tiles, device=device, dtype=torch.int32)
        tile_experts = torch.searchsorted(tile_ends, tiles, right=True, out_int32=True)


    def project(inputs, bank, input_group, weighted):
        _, n, k = bank.shape
        # EP assignments owned by another rank use a sentinel expert ID.
        # Only the output projection must zero those assignments before reduction.
        if weighted and zero_invalid:
            result = x.new_zeros((assignments, n))
        else:
            result = x.new_empty((assignments, n))
        _project[(max_tiles, triton.cdiv(n, bn))](
            inputs, bank, result, order, ends, tile_ends, tile_experts, weights,
            n, k, expert_count, input_group, weighted, bm, bn, bk,
        )
        return result

    gate, up = project(x.contiguous(), gate_up, top_k, False).chunk(2, dim=-1)
    partials = project(F.silu(gate) * up, down, 1, True)
    expert_order = ids.argsort(dim=1)
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    _combine[(tokens, triton.cdiv(x.size(1), 256))](
        partials, expert_order, output, top_k, x.size(1), 256,
    )
    return output
