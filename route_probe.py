"""Eager-only router comparison on common real hidden states. Persist aggregates only."""

import json
import os
from pathlib import Path
import torch
from sglang.srt.runtime_context import get_parallel

done = set()


def score(x, w):
    import deep_gemm

    out = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=torch.float32)
    deep_gemm.aclnn_bf16_gemm_nt(x, w, out)
    return out


def compare(moe, x, inputs, batch, route):
    if get_parallel().moe_ep_rank or moe.layer_id in done or x.shape[0] != 128:
        return
    done.add(moe.layer_id)
    output = Path(os.environ["ROUTE_OUT"])
    actual_w = route.topk_weights.cpu().float()
    actual_id = route.topk_ids.cpu().long()
    logits = moe.gate(x, forward_batch=batch)
    kw = {"input_ids": inputs} if moe.is_hash else {}
    ordinary = moe.topk(x, logits, **kw)
    orig_w = ordinary.topk_weights.cpu().float()
    orig_id = ordinary.topk_ids.cpu().long()
    valid = (actual_id >= 0).all(1) & (actual_w.sum(1) > 0) & (orig_w.sum(1) > 0)
    full = score(x, moe.gate.weight).cpu()
    bf = logits.cpu().float()

    def ref(l):
        return torch.nn.functional.softplus(l).sqrt()

    weight32 = ref(full)
    weight16 = ref(bf)
    bias = moe.gate.e_score_correction_bias
    correction = bias.cpu().float() if bias is not None else 0.0

    def choose(weights):
        return (weights + correction).topk(actual_id.size(1) + 1, dim=1)

    val32, idx32 = choose(weight32)
    val16, idx16 = choose(weight16)

    def same(a, b):
        return (a.sort(dim=1).values == b.sort(dim=1).values).all(dim=1)

    def norm(weights):
        return weights / weights.sum(dim=1, keepdim=True)

    def error(w, ix, ref):
        return (norm(w) - norm(ref.gather(1, ix.clamp_min(0)))).abs().amax(1)

    def stats(t):
        a = t[valid].float()
        return [float(a.mean()), float(a.max())]

    def count(t):
        return int((valid & t).sum())

    agree = same(actual_id, orig_id)
    d = dict(
        layer=moe.layer_id,
        hash=moe.is_hash,
        logits=str(logits.dtype),
        rows=count(valid),
        same_ids=count(agree),
        same_order=count((actual_id == orig_id).all(1)),
        ordinary_sum=stats(orig_w.sum(1)),
        gate_sum=stats(actual_w.sum(1)),
        native_bf16_err=stats(error(orig_w, orig_id, weight16)),
        native_fp32_err=stats(error(orig_w, orig_id, weight32)),
        mega_bf16_err=stats(error(actual_w, actual_id, weight16)),
        mega_fp32_err=stats(error(actual_w, actual_id, weight32)),
        rounded_equal=count((full.bfloat16().float() == bf).all(1)),
    )
    if not moe.is_hash:
        core = idx32[:, :-1]
        rounded = idx16[:, :-1]
        d.update(
            native_bf16=count(same(orig_id, rounded)),
            native_fp32=count(same(orig_id, core)),
            mega_bf16=count(same(actual_id, rounded)),
            mega_fp32=count(same(actual_id, core)),
            explained=count(~agree & same(orig_id, rounded) & same(actual_id, core)),
            near_tie=count(~agree & (val32[:, -2] - val32[:, -1] <= 0.001)),
            fp32_margin=stats(val32[:, -2] - val32[:, -1]),
        )
        different = (valid & ~agree).nonzero().flatten()
        if len(different):
            i = int(different[0])
            d["example"] = dict(
                row=i,
                native=orig_id[i].tolist(),
                mega=actual_id[i].tolist(),
                raw_top7=idx32[i].tolist(),
                rounded_top7=idx16[i].tolist(),
                raw_score=val32[i].tolist(),
                rounded_score=val16[i].tolist(),
            )
    with (output / "routes.jsonl").open("a") as f:
        print(json.dumps(d), file=f)


def mode():
    f = Path(os.environ["ROUTE_OUT"]) / "mode"
    return f.read_text().strip() if f.exists() else ""
