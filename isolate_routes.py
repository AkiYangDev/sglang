from pathlib import Path
import json, os, torch
from sglang.srt.runtime_context import get_parallel

root = Path(os.environ["ROUTE_OUT"])


def mode():
    path = root / "mode"
    return path.read_text().strip() if path.exists() else ""


def mix(moe, x, batch, output, test_mode):
    assert not moe.is_hash
    logits = moe.gate(x, forward_batch=batch)
    ordinary = moe.topk(x, logits)
    ids, w = output.topk_ids, output.topk_weights
    orig_ids, orig_w = ordinary.topk_ids, ordinary.topk_weights
    identical = (ids == orig_ids).all(dim=1, keepdim=True)
    if test_mode == "audit":
        a, b = ids.cpu(), orig_ids.cpu()
        wa, wb = w.cpu(), orig_w.cpu()
        active = (a >= 0).all(1) & (b >= 0).all(1)
        eq = (a == b).all(1) & active
        match = (a.sort(1).values == b.sort(1).values).all(1) & active
        diff = (wa - wb).abs().amax(1)
        row = dict(
            layer=moe.layer_id,
            n=len(x),
            valid=int(active.sum()),
            equal=int(eq.sum()),
            sets=int(match.sum()),
            small=int((eq & (diff > 0) & (diff <= 1e-6)).sum()),
            large=int((eq & (diff > 1e-6)).sum()),
            max=float((eq * diff).max()),
        )
        with (root / f"count{get_parallel().moe_ep_rank}.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        return
    if test_mode == "copy":
        ids.copy_(orig_ids)
        w.copy_(orig_w)
        return
    mask = {"w": identical, "ids": ~identical}.get(test_mode)
    if mask is None:
        large = (w - orig_w).abs().amax(dim=1, keepdim=True) > 1e-6
        mask = {"tiny": identical & ~large, "large": identical & large}[test_mode]
    ids.copy_(torch.where(mask, ids, orig_ids))
    w.copy_(torch.where(mask, w, orig_w))
