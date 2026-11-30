import itertools
import json

import torch

from validate_topk import CASE, DEVICE, ROOT, cfg, load, reference


def good(metrics):
    return all(value for key, value in metrics.items() if key != "max_abs")


def capture(route, recorder, hidden, logits, config, count):
    recorder.reset_mock()
    route(hidden, logits, config, count)
    torch.npu.synchronize()
    recorder.reset_mock()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, auto_dispatch_capture=True):
        result = route(hidden, logits, config, count)
    recorder.on_select_experts.assert_called_once()
    return graph, result, recorder.on_select_experts.call_args.kwargs["topk_ids"]


@torch.inference_mode()
def main():
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    route, recorder = load("47629-pr.py", CASE["pr_sha256"])
    cases = itertools.product(
        (("softmax", False), ("softmax", True), ("sigmoid", False), ("sigmoid", True)),
        (torch.int32, torch.int64),
    )
    rows = []
    for (score, renorm), count_dtype in cases:
        n, experts, k = 320, 384, 6
        rng = torch.Generator().manual_seed(103)
        first = torch.randn(n, experts, generator=rng).to(torch.bfloat16)
        second = torch.roll(first, 13, dims=1)
        logits = first.to(DEVICE)
        hidden = torch.zeros(n, 16, device=DEVICE, dtype=torch.bfloat16)
        count = torch.tensor(n - 15, device=DEVICE, dtype=count_dtype)
        config = cfg(score, renorm, True, k)
        graph, result, recorded = capture(route, recorder, hidden, logits, config, count)
        for host, live in ((first, 305), (first, 0), (second, 320), (second, 17)):
            logits.copy_(host)
            count.fill_(live)
            graph.replay()
            torch.npu.synchronize()
            row = reference(host, config, live, result, recorded)
            row.update(score=score, renorm=renorm, count_dtype=str(count_dtype), live=live)
            checks = {name: row[name] for name in ("selected", "weights", "dtype", "padding", "recorder")}
            assert good(checks), row
            rows.append(row)
    result = dict(commit=CASE["head"], captures=8, replays=len(rows), rows=rows)
    (ROOT / "result-47629-graph.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}), flush=True)


if __name__ == "__main__":
    main()

