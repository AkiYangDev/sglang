import ast
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

import torch
import torch_npu
from sgl_kernel_npu.operators.moe import moe_gating_top_k


ROOT = Path(__file__).resolve().parent
CASE = json.loads((ROOT / "manifest.json").read_text())["47629"]
DEVICE = "npu:0"


def extract(source, names, namespace):
    nodes = [n for n in ast.parse(source).body if getattr(n, "name", None) in names]
    assert len(nodes) == len(names), names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "production topk", "exec"), namespace)


def load(name, expected_sha):
    source = (ROOT / name).read_bytes()
    assert hashlib.sha256(source).hexdigest() == expected_sha, name
    recorder = Mock()
    namespace = dict(
        torch=torch, Optional=Optional, moe_gating_top_k=moe_gating_top_k,
        get_global_expert_distribution_recorder=lambda: recorder,
        capture_routed_experts_if_allowed=lambda *args: None,
        solve_lplb_prob=lambda *args: None,
        topk_ids_logical_to_physical=lambda ids, *args: ids,
        routing_simulation_enabled=lambda: False,
        StandardTopKOutput=lambda weights, ids, logits: (weights, ids),
    )
    extract((ROOT / "shared-topk.py").read_bytes(), {"fused_topk_torch_native", "_zero_topk_weights_padded_region", "_padded_row_mask"}, namespace)
    extract(source, {"fused_topk_npu", "_finalize_topk_npu"}, namespace)
    return namespace["fused_topk_npu"], recorder


def cfg(score, renorm, scale, k, shared=0):
    return SimpleNamespace(
        use_grouped_topk=False, correction_bias=None, renormalize=renorm,
        scoring_func=score, apply_routed_scaling_factor_on_output=scale,
        routed_scaling_factor=2.5, num_shared_topk_slots=shared, top_k=k,
    )


def scores(logits, config):
    x = logits.float()
    return x.sigmoid() if config.scoring_func == "sigmoid" else x.softmax(-1)


def reference(logits, config, live, result, recorder_ids=None):
    weights, ids = result
    w, i = weights.cpu(), ids.cpu().long()
    raw = scores(logits, config)
    # A BF16/FP16 score tie at the cutoff can select either equally scored ID.
    picked = raw.gather(1, i)
    expected_values, _ = raw.topk(config.top_k, dim=-1)
    eps = 2e-6 if logits.dtype == torch.float32 else 5e-3
    selected_ok = torch.allclose(picked.sort(dim=-1).values, expected_values.sort(dim=-1).values, atol=eps, rtol=eps)
    if config.renormalize:
        picked = picked / (picked.sum(dim=-1, keepdim=True) + 1e-20)
    n_routed = config.top_k - config.num_shared_topk_slots
    if config.apply_routed_scaling_factor_on_output:
        picked[:, :n_routed] *= config.routed_scaling_factor
    picked[live:] = 0
    check = dict(selected=selected_ok, weights=torch.allclose(w, picked, atol=eps, rtol=eps), dtype=(weights.dtype == torch.float32 and ids.dtype == torch.int32), padding=not bool(w[live:].any()))
    if recorder_ids is not None:
        expected = i[:, :n_routed].int()
        expected[live:] = -1
        check["recorder"] = torch.equal(recorder_ids.cpu(), expected)
    check["max_abs"] = float((w - picked).abs().max())
    return check


def logits_for(dtype, tokens, seed):
    cpu = torch.randn(tokens, 32, generator=torch.Generator().manual_seed(seed)).to(dtype)
    return cpu, cpu.to(DEVICE), torch.zeros(tokens, 16, dtype=dtype, device=DEVICE)


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    arms = [load(f"47629-{name}.py", CASE[key]) for name, key in (("base", "base_sha256"), ("pr", "pr_sha256"))]
    cases = itertools.product((torch.float32, torch.float16, torch.bfloat16), ("softmax", "sigmoid"), (False, True), (False, True), (1, 4), (2, 4), (False, True))
    rows = []
    for dtype, score, renorm, scale, tokens, k, padded in cases:
        host, logits, hidden = logits_for(dtype, tokens, 42)
        config = cfg(score, renorm, scale, k)
        live = tokens // 2 if padded else tokens
        count = torch.tensor(live, dtype=torch.int32, device=DEVICE) if padded else None
        row = dict(dtype=str(dtype), score=score, renorm=renorm, scale=scale, tokens=tokens, k=k, padded=padded)
        for (route, recorder), name in zip(arms, ("before", "after"), strict=True):
            recorder.reset_mock()
            try:
                out = route(hidden, logits, config, count)
                recorder.on_select_experts.assert_called_once()
                ids = recorder.on_select_experts.call_args.kwargs["topk_ids"]
                row[name] = reference(host, config, live, out, ids)
            except Exception as exc:
                row[name] = {"error": str(exc)}
        rows.append(row)
    def good(metrics):
        return "error" not in metrics and all(v for k, v in metrics.items() if k != "max_abs")

    route, recorder = arms[1]
    shared = []
    for mode in ("softmax", "sigmoid"):
        host, logits, hidden = logits_for(torch.float32, 4, 43)
        config = cfg(mode, False, True, 4, shared=1)
        out = route(hidden, logits, config)
        recorded = recorder.on_select_experts.call_args.kwargs["topk_ids"]
        shared.append(reference(host, config, 4, out, recorded))
    result = dict(commit=CASE["head"], base=CASE["base"], source_sha256=CASE["pr_sha256"], device=torch.npu.get_device_name(0), torch=torch.__version__, torch_npu=torch_npu.__version__, cases=len(rows), before_pass=sum(good(r["before"]) for r in rows), after_pass=sum(good(r["after"]) for r in rows), shared_pass=sum(map(good, shared)), shared=shared, rows=rows)
    (ROOT / "result-47629.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("rows", "shared")}), flush=True)
    bad = [r for r in rows if not good(r["after"])]
    if bad:
        print(json.dumps(bad[:3]), flush=True)
    assert not bad and result["shared_pass"] == 2

