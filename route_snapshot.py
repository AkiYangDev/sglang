import json, os
from pathlib import Path
import torch
import deep_gemm
from sglang.srt.runtime_context import get_parallel


def snapshot(moe, x, batch, out):
    if get_parallel().moe_ep_rank:
        return True
    root = Path(os.environ["ROUTE_OUT"])
    if not (root / "sample").exists():
        return False
    assert not moe.is_hash
    actual = out.topk_ids.cpu().long()
    weights = out.topk_weights.cpu().float()
    logits = moe.gate(x, forward_batch=batch)
    raw = torch.empty_like(logits, dtype=torch.float32)
    deep_gemm.aclnn_bf16_gemm_nt(x, moe.gate.weight, raw)
    native = moe.topk(x, logits)
    native_ids = native.topk_ids.cpu().long()
    native_w = native.topk_weights.cpu().float()
    bf = logits.float().cpu()
    fp = raw.cpu()
    bias = moe.gate.e_score_correction_bias.float().cpu()
    assert torch.isfinite(fp).all() and (native_ids >= 0).all() and (actual >= 0).all()
    from route_eval import compare

    row = compare(moe.layer_id, actual, weights, native_ids, native_w, bf, fp, bias)
    with (root / "detail.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    return True
