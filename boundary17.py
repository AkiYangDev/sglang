"""Replay a BF16 tie and nearby inputs on native TopK and both fused gates."""

from pathlib import Path
import torch
import torch_npu  # noqa: F401 -- register NPU operators
import deep_gemm, json, sys
from sgl_kernel_npu.operators.moe import moe_gating_top_k


def run(m, i, j, bias_delta, delta):
    x = torch.zeros(m, 5120, dtype=torch.bfloat16)
    w = torch.zeros(384, 5120, dtype=torch.bfloat16)
    bias = torch.zeros(384, dtype=torch.float32)
    x[:, 0] = 1
    x[:, 1] = 1
    w[:5, 0] = torch.arange(8, 3, -1)
    w[i, 0] = w[j, 0] = 1
    w[j, 1] = delta
    bias[j] = bias_delta
    x, w, bias = x.npu(), w.npu(), bias.npu()
    native_logits = torch.nn.functional.linear(x, w).float()
    weights, idx, _ = moe_gating_top_k(
        x=native_logits, k=6, bias=bias, norm_type=2, routed_scaling_factor=1.0
    )
    ids = torch.empty(m, 6, dtype=torch.int64, device="npu")
    out = torch.empty(m, 6, dtype=torch.float32, device="npu")
    deep_gemm.bf16_mega_gate(
        x,
        w,
        6,
        routed_scaling_factor=1.0,
        ep_rank=0,
        bias=bias,
        use_shared_as_routed=False,
        num_shared_experts=0,
        out=(ids, out),
    )

    def sixth(top):
        result = top.cpu().tolist()
        assert all(row == result[0] for row in result)
        picked = set(result[0]) - set(range(5))
        assert len(picked) == 1 and picked.issubset({i, j})
        return picked.pop()

    assert torch.isfinite(out).all() and torch.isfinite(weights).all()
    return dict(
        m=m,
        i=i,
        j=j,
        bias_delta=bias_delta,
        delta=delta,
        native=float(native_logits[0, j].item()),
        standard=sixth(idx),
        mega=sixth(ids),
    )


with Path(sys.argv[1], "boundary.jsonl").open("x") as f:
    for size in [2, 128]:
        for pair in [(106, 136), (63, 64), (16, 336), (200, 201)]:
            for step, bias in [
                (0, 0),
                (1 / 512, 0),
                (1 / 128, 0),
                (-1 / 128, 0),
                (0, 1 / 1024),
                (0, -1 / 1024),
            ]:
                print(json.dumps(run(size, *pair, bias, step)), file=f, flush=True)
print("boundary done")
