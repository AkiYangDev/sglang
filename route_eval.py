"""Summarize the same activation tensor against both score precision references."""

import torch
from torch.nn.functional import softplus


def compare(layer, actual, weights, native, native_w, bf, fp, bias):
    assert actual.shape == native.shape == (128, 6)
    assert bf.shape == fp.shape == (128, 384)
    assert all(torch.isfinite(t).all() for t in (weights, native_w, bf, fp, bias))

    def eq(x, y):
        return (x.sort(dim=1).values == y.sort(dim=1).values).all(dim=1)

    def count(x):
        return int(x.sum())

    def score(x):
        return softplus(x).sqrt()

    def stats(w, ids, x):
        gold = score(x).gather(1, ids)
        err = (w / w.sum(1, keepdim=True) - gold / gold.sum(1, keepdim=True)).abs()
        return [float(err.amax(1).mean()), float(err.max())]

    rank = score(bf) + bias
    full = score(fp) + bias
    ids32 = full.topk(6, 1).indices
    ids16 = rank.topk(6, 1).indices
    stable = rank.argsort(dim=1, descending=True, stable=True)[:, :6]
    same = eq(actual, native)
    match16 = eq(native, ids16)
    match32 = eq(actual, ids32)
    a = rank.topk(7, 1).values
    margin = a[:, 5] - a[:, 6]
    details = []
    for i in (
        ((~same) | (~match16) | (~eq(actual, stable))).nonzero().flatten().tolist()
    ):
        u = sorted(
            set(
                native[i].tolist()
                + actual[i].tolist()
                + ids16[i].tolist()
                + ids32[i].tolist()
            )
        )
        details.append(
            dict(
                row=i,
                orig=native[i].tolist(),
                gate=actual[i].tolist(),
                cpu16=ids16[i].tolist(),
                cpu32=ids32[i].tolist(),
                stable16=stable[i].tolist(),
                margin=float(margin[i]),
                experts=u,
                scores16=rank[i, u].tolist(),
                scores32=full[i, u].tolist(),
                logits16=bf[i, u].tolist(),
                bias=bias[u].tolist(),
            )
        )
    return dict(
        layer=layer,
        rows=len(actual),
        same=count(same),
        same_order=count((native == actual).all(1)),
        mismatch=count(~same),
        explained=count((~same) & match16 & match32),
        native16=count(match16),
        native32=count(eq(native, ids32)),
        gate32=count(match32),
        gate16=count(eq(actual, ids16)),
        native_stable=count(eq(native, stable)),
        gate_stable=count(eq(actual, stable)),
        tie=count(margin == 0),
        mismatch_tied=count((margin == 0) & ~same),
        native16_tied=count((margin == 0) & ~match16),
        rounded=count((fp.bfloat16().float() == bf).all(1)),
        native16_err=stats(native_w, native, bf),
        gate16_err=stats(weights, actual, bf),
        gate32_err=stats(weights, actual, fp),
        details=details,
    )
