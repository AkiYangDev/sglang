"""Run from an SGLang checkout with PyTorch and both Git revisions available."""

import ast, subprocess
from types import SimpleNamespace as NS
import torch
from unittest.mock import patch

path = "python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py"


def probe(src):
    node = next(
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.FunctionDef) and n.name == "_forward_low_ratio_attention"
    )

    def dsl(q, *, out, lse, **kwargs):
        active = kwargs["ori_topk_length"].flatten() > 0
        out[active] = q[active]

    scope = dict(
        torch=torch,
        is_npu_arch35=lambda: True,
        _ds41_ops=lambda: NS(mixed_quant_sparse_flash_mla_dsl=dsl),
    )
    exec("from __future__ import annotations\n" + ast.unparse(node), scope)
    fm = NS(
        kernel_metadata={"win_metadata": True},
        dsv41_win_sparse_indices=None,
        swa_page_table=torch.zeros(1),
        actual_seq_lengths_q_pa=None,
    )
    m = NS(
        forward_metadata=fm,
        token_to_kv_pool=NS(get_swa_buffer=lambda _: torch.zeros(1)),
        _dsv41_query_row_count=lambda _: None,
        _dsv41_attention_sinks=lambda *_: None,
        _dsv4_q_head_num=1,
    )
    orig = torch.empty

    def dirty(*a, **k):
        return orig(*a, **k).fill_(float("nan"))

    for graph, lens in [
        (True, [0, 0]),
        (True, [1, 0]),
        (True, [1, 1]),
        (False, [1, 1]),
    ]:
        fm.dsv41_win_topk_length = torch.tensor(lens)
        fm.dsv41_live_mask_buf = torch.tensor(lens).bool() if graph else None
        x = torch.ones((2, 1, 4), dtype=torch.bfloat16)
        with patch.object(torch, "empty", dirty):
            y = scope[node.name](m, x, NS(layer_id=0, scaling=1), None, None, 0)
        yield torch.equal(y, x * torch.tensor(lens)[:, None, None])


def source(rev):
    return subprocess.check_output(["git", "show", rev + ":" + path]).decode()


# CPU only. The mock writes active rows and leaves the other rows untouched.
before = list(probe(source("db735a34e7cb337d2feddf2d69ef8944f633cd26")))
after = list(probe(source("1c945ba97a8cf4bd064f1773f197dbf53dcbc0ab")))
print("mock skipped rows:", before, after)
assert before == [False, False, True, True] and all(after)
