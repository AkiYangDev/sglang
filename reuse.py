"""CPU tensor aliasing and a deliberately simplified fixed-size arena."""

import torch

width = 1024
large, small = 3240, 1521
buf = torch.empty((large, width), dtype=torch.bfloat16)


def encode(n, value):
    y = buf[:n]
    y.fill_(value)
    return y


one = encode(small, 1)
saved = one.clone()
print(
    "one payload",
    one.numel() * one.element_size(),
    "backing",
    one.untyped_storage().nbytes(),
)
print("saved backing", saved.untyped_storage().nbytes())
two = encode(large, 2)
assert one.data_ptr() == two.data_ptr()
assert (one == 2).all() and (saved == 1).all()
print("after reuse", one[0, 0].item(), "snapshot", saved[0, 0].item())
tail = encode(small, 3)
assert (two[small:] == 2).all() and (tail == 3).all()
print(
    "valid rows",
    len(tail),
    "stale rows",
    large - small,
    "first stale value",
    two[small, 0].item(),
)


# Host-side first-fit model. Units are MiB, not CUDA allocator settings.
def holes(arena):
    runs = []
    for part in "".join(arena).split("X"):
        if part:
            runs.append(len(part))
    return runs


arena = list("AAAAXXXXBBBB")
for tag in "ABX":
    arena = ["." if x == tag else x for x in arena]
    free = holes(["X" if x != "." else "." for x in arena])
    print(
        "release", tag, "free", sum(free), "largest", max(free), "fit 6", max(free) >= 6
    )
