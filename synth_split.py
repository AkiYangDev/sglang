"""Compare full-width accumulation to the eight 640-channel partials seen in the JIT trace."""

import torch
import torch_npu  # noqa: F401 -- register NPU operators
import deep_gemm, json
from torch.nn import functional as F


def run(folder):
    torch.set_num_threads(1)

    def mm(x, w):
        dest = torch.empty((128, 384), device=x.device, dtype=torch.float)
        deep_gemm.aclnn_bf16_gemm_nt(x.contiguous(), w.contiguous(), dest)
        return dest

    with (folder / "splits.jsonl").open("x") as file:
        for seed in range(256):
            torch.manual_seed(6113 + seed)
            x = torch.randn((128, 5120), dtype=torch.bfloat16).npu()
            w = (torch.randn((384, 5120)) * 0.014).bfloat16().npu()
            bias = (torch.randn(384) * (0.01 if seed < 128 else 2.0)).npu()
            ids = torch.empty(128, 6, dtype=torch.int64, device="npu")
            out = torch.empty(128, 6, dtype=torch.float32, device="npu")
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
            full = mm(x, w).cpu()
            native = F.linear(x, w).cpu().float()
            parts = [mm(a, b).cpu() for a, b in zip(x.split(640, 1), w.split(640, 1))]
            split = parts[0]
            for part in parts[1:]:
                split = split + part
            ids = ids.cpu()
            out = out.cpu()
            assert torch.isfinite(out).all()

            def rounded(v):
                return v.bfloat16().float()

            def err(v):
                s = F.softplus(v.gather(1, ids)).sqrt()
                return (s / s.sum(1, keepdim=True) - out).abs().amax(1)

            e1 = err(native)
            e2 = err(rounded(split))
            diff = rounded(split) != native
            bad = e1 > 1e-6
            change = diff.gather(1, ids).any(1)
            print(
                json.dumps(
                    dict(
                        seed=6113 + seed,
                        bias_std=0.01 if seed < 128 else 2.0,
                        full_vs_native=int((rounded(full) != native).sum()),
                        split_vs_native=int(diff.sum()),
                        changed_selected_rows=int(change.sum()),
                        full_errors=int(bad.sum()),
                        split_errors=int((e2 > 1e-6).sum()),
                        recovered=int((bad & change & (e2 <= 1e-6)).sum()),
                        full_max=float(e1.max()),
                        split_max=float(e2.max()),
                    )
                ),
                file=file,
                flush=True,
            )
    print("split probe done")


if __name__ == "__main__":
    from pathlib import Path
    import sys

    run(Path(sys.argv[1]))
