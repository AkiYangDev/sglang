"""Reference check for bidirectional, independent image sequences. CPU PyTorch only."""

import itertools

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


def boundaries(lengths):
    return torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)


def attend(q, k, v, allow=None):
    # Convert [T, H, D] or [B, T, H, D] to the shape SDPA expects.
    x = [tensor.transpose(-3, -2) for tensor in (q, k, v)]
    return F.scaled_dot_product_attention(*x, attn_mask=allow).transpose(-3, -2)


def separate(triples):
    return torch.cat([attend(*triple) for triple in triples])


def padded(triples, mask_keys=True):
    lengths = [len(q) for q, _, _ in triples]
    width = max(lengths)
    valid = torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]
    q, k, v = [
        pad_sequence(tensors, batch_first=True)
        for tensors in zip(*triples, strict=True)
    ]
    allow = valid[:, None, None, :] if mask_keys else None
    return attend(q, k, v, allow)[valid]


def packed(triples):
    return tuple(torch.cat(tensors) for tensors in zip(*triples, strict=True))


def segmented(qkv, cu):
    # Reference loop over intervals, not a variable-length device kernel.
    starts = cu.tolist()
    return torch.cat(
        [attend(*(x[i:j] for x in qkv)) for i, j in itertools.pairwise(starts)]
    )


def blocks(qkv, cu):
    # A dense block mask is useful for checking correctness, not for saving work.
    ids = torch.repeat_interleave(torch.arange(len(cu) - 1), cu.diff())
    allow = ids[:, None] == ids[None, :]
    return attend(*qkv, allow=allow)


def ledger(lengths):
    total = sum(lengths)
    print("lengths", lengths, "cu", boundaries(lengths).tolist(), "max", max(lengths))
    print("valid / padded rows", total, len(lengths) * max(lengths))
    print(
        "pairs: valid / padded / unrestricted",
        sum(n * n for n in lengths),
        len(lengths) * max(lengths) ** 2,
        total**2,
    )


def toy():
    lengths = [2, 4, 3]
    cu = boundaries(lengths)
    ledger(lengths)
    values = torch.arange(2.0, 20.0, 2.0).view(9, 1, 1)
    z = torch.zeros_like(values)
    for change in (0, 90):
        v = values.clone()
        v[6:] += change
        xs = list(
            zip(z.split(lengths), z.split(lengths), v.split(lengths), strict=True)
        )
        joined = packed(xs)
        ref = separate(xs)
        print("C shift", change)
        for name, actual in [
            ("independent", ref),
            ("padded, masked", padded(xs)),
            ("loop over cu", segmented(joined, cu)),
            ("block mask", blocks(joined, cu)),
        ]:
            torch.testing.assert_close(actual, ref)
            print(name, [round(x, 5) for x in actual.flatten()[[0, 2, 6]].tolist()])
        for name, bad in [
            ("zeros only", padded(xs, False)),
            ("no boundaries", attend(*joined)),
            ("wrong boundary", segmented(joined, torch.tensor([0, 3, 6, 9]))),
        ]:
            assert not torch.allclose(bad, ref)
            print(name, "A[0]", round(float(bad[0, 0, 0]), 5))


if __name__ == "__main__":
    toy()
