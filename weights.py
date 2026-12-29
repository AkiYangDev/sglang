"""Run the released vision weights layer by layer on CPU, up through span assembly."""

import json

import torch

from ranges import cache


def weights(i):
    meta = json.loads((cache / f"{i}.json").read_text())
    data = bytearray((cache / f"{i}.bf16").read_bytes())
    for name, spec in meta.items():
        a, b = spec["data_offsets"]
        yield (
            name,
            torch.frombuffer(data, dtype=torch.bfloat16, offset=a, count=(b - a) // 2)
            .view(spec["shape"])
            .float(),
        )


def load(mod, state, prefix):
    mod.load_state_dict(
        {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)},
        assign=True,
    )
    return mod.eval()
