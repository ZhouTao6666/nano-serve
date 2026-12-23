"""Standalone inference kernels for packed expert activations and normalized routing."""
import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu(X, Y, ELEMENTS, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    packed = (offsets // WIDTH) * (2 * WIDTH) + offsets % WIDTH
    gate = tl.load(X + packed, mask=offsets < ELEMENTS, other=0).to(tl.float32)
    up = tl.load(X + packed + WIDTH, mask=offsets < ELEMENTS, other=0)
    # Eager SiLU rounds to the input dtype before the multiplication.
    activated = (gate * tl.sigmoid(gate)).to(up.dtype)
    tl.store(Y + offsets, activated.to(tl.float32) * up.to(tl.float32),
             mask=offsets < ELEMENTS)


def fused_swiglu(packed):
    if packed.ndim != 2 or not packed.is_contiguous() or packed.shape[1] % 2:
        raise ValueError("expected contiguous packed [gate | up] rows")
    width = packed.shape[1] // 2
    out = packed.new_empty((packed.shape[0], width))
    if out.numel():
        _swiglu[(triton.cdiv(out.numel(), 256),)](packed, out, out.numel(), width, 256)
    return out


@triton.jit
def _router(X, W, IDS, EXPERTS: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    logits = tl.load(X + row * EXPERTS + cols, mask=cols < EXPERTS,
                     other=-float("inf")).to(tl.float32)
    # For normalized routing, the full softmax denominator cancels.
    maximum = tl.max(logits, 0)
    slots = tl.arange(0, triton.next_power_of_2(K))
    values = tl.full((triton.next_power_of_2(K),), 0, tl.float32)
    indices = tl.full((triton.next_power_of_2(K),), 0, tl.int32)
    for j in tl.static_range(K):
        best = tl.max(logits, 0)
        idx = tl.min(tl.where(logits == best, cols, BLOCK), 0)
        values = tl.where(slots == j, tl.exp(best - maximum), values)
        indices = tl.where(slots == j, idx, indices)
        logits = tl.where(cols == idx, -float("inf"), logits)
    tl.store(W + row * K + slots, values / tl.sum(values, 0), mask=slots < K)
    tl.store(IDS + row * K + slots, indices, mask=slots < K)


def fused_normalized_topk(logits, k):
    """Normalized top-k on finite logits. Lower expert IDs win exact ties."""
    if logits.ndim != 2 or not logits.is_contiguous() or not 1 <= k <= logits.shape[1]:
        raise ValueError("expected contiguous [tokens, experts] logits and a valid k")
    rows, experts = logits.shape
    weights = logits.new_empty((rows, k))
    ids = torch.empty_like(weights, dtype=torch.long)
    if rows:
        _router[(rows,)](logits, weights, ids, experts, k, triton.next_power_of_2(experts),
                         num_warps=1)
    return weights, ids
