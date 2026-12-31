"""Compare EP8 shared-expert output against a closed-form CPU reference.

Adapted from tests/mega_moe_ep8_shared.py, using the full build.
"""

import deep_gemm
import torch

FP8_ONE = 0x38  # E4M3
FP4_ONE = 0x02  # E2M1
UNIT_EXPONENT = 127  # E8M0


def make_weights(buffer, rank):
    """Single-column projections give each expert rank a distinct contribution."""
    local_experts = buffer.num_experts // buffer.group.size()
    hidden, mid = buffer.hidden, buffer.intermediate_hidden

    def projection(rows, cols, *, shared, exponent=0):
        # The first column is 2**exponent, all other entries are zero.
        # E2M1 packs two FP4 values per byte. E8M0 has exponent bias 127.
        batch = () if shared else (local_experts,)
        shape = (*batch, rows, cols if shared else cols // 2)
        data = torch.zeros(shape, dtype=torch.int8, device="npu")
        data[..., 0] = FP8_ONE if shared else FP4_ONE
        if shared:
            data = data.view(torch.float8_e4m3fn)
        scales = torch.full(
            (*batch, rows, cols // 32),
            UNIT_EXPONENT + exponent,
            dtype=torch.uint8,
            device="npu",
        )
        return data, scales.view(torch.int16)

    def weights(shared):
        return buffer.transform_weights(
            projection(2 * mid, hidden, shared=shared),
            projection(hidden, mid, shared=shared, exponent=0 if shared else -rank),
        )

    return weights(False), weights(True)


def fill_inputs(buffer, rows):
    # Repeat all 64 masks, including the empty mask. Ignored slots keep nonzero weights.
    slots = torch.arange(buffer.num_topk)
    masks = torch.arange(rows)[:, None]
    active = (masks & (1 << slots)) != 0
    ranks = buffer.group.size()
    owners = (masks + slots) % ranks
    ids = (owners * (buffer.num_experts // ranks)).masked_fill(~active, -1)
    route_weights = (1 + slots.float()) / 17
    buffer.x[:rows].view(torch.uint8).fill_(FP8_ONE)
    buffer.x_sf[:rows].view(torch.uint8).fill_(UNIT_EXPONENT)
    buffer.topk_idx[:rows].copy_(ids)
    buffer.topk_weights[:rows].copy_(route_weights.expand_as(ids).contiguous())

    return active, owners, route_weights


def reference(active, owners, route_weights, scale):
    # Both first projections produce 1. Each expert down projection scales by 2**(-rank).
    gate = torch.nn.functional.silu(torch.tensor(1.0))
    down = torch.exp2(-owners.float()).masked_fill(~active, 0)
    shared = gate.to(torch.float8_e4m3fn).float()
    if scale is None:
        weighted = (gate * route_weights).to(torch.float8_e4m3fn).float()
        routed = (down * weighted).sum(dim=1)
    else:
        # Round the routed sum once before scaling, even for scale=1.
        routed = (down * shared * route_weights).sum(dim=1).bfloat16().float() * scale
    return (shared + routed).bfloat16()
