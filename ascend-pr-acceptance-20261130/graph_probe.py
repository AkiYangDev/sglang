"""Paired device test of the actual upstream and patched routing entry points."""

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.eplb import expert_distribution
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import topk
from sglang.srt.layers.moe import hash_topk
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.utils import Withable

EXPERTS = 384
ROUTED = 6
PROFILE_REPLAYS = 5


def load_base_module(name, candidate, root, manifest):
    relative = Path(candidate.__file__).relative_to(root / "candidate")
    base = root / "base" / relative
    for arm, path in (("base", base), ("candidate", Path(candidate.__file__))):
        expected = manifest["files"][relative.as_posix()][arm]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    spec = importlib.util.spec_from_file_location(name, base)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def make_recorder(module, layers, real):
    if not real:
        return module._ExpertDistributionRecorderNoop(), None
    metadata = SimpleNamespace(num_physical_experts=EXPERTS)
    gatherer = module._SelectExpertsSinglePassGatherer.__new__(
        module._SelectExpertsSinglePassGatherer
    )
    gatherer._expert_location_metadata = metadata
    gatherer._data = torch.zeros((layers, EXPERTS), device="npu", dtype=torch.int32)
    recorder = module._ExpertDistributionRecorderReal.__new__(
        module._ExpertDistributionRecorderReal
    )
    recorder._disable_all = recorder._record_current_pass = recorder._recording = False
    recorder._current_layer_idx = Withable()
    recorder._current_debug_name = Withable()
    recorder._single_pass_gatherers = {"primary": gatherer}
    recorder._accumulator = SimpleNamespace(
        get_single_pass_gatherer_key=lambda _: "primary",
        reset=lambda: None,
    )
    return recorder, gatherer._data


def capture(arm, inputs, kind, layers, real, count_dtype=torch.int32):
    recorder_mod, topk_mod, hash_mod = arm
    hidden, logits, input_ids = inputs
    assert hash_mod._is_npu
    recorder, counts = make_recorder(recorder_mod, layers, real)
    recorder_mod.set_global_expert_distribution_recorder(recorder)
    count = torch.tensor(len(input_ids) - 15, device="npu", dtype=count_dtype)
    config = TopKConfig(
        top_k=ROUTED,
        scoring_func="sqrtsoftplus",
        correction_bias=torch.zeros(EXPERTS, device="npu"),
    )
    if kind == "hash":
        with get_model().override(
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1)
        ):
            router = hash_mod.HashTopK(
                topk=ROUTED,
                num_experts=EXPERTS,
                vocab_size=len(input_ids),
                scoring_func="softmax",
            ).to("npu")

    def forward():
        outputs = []
        for layer in range(layers):
            with recorder.with_current_layer(layer):
                if kind == "standard":
                    output = topk_mod.fused_topk_npu(
                        hidden, logits, config, count, layer_id=layer
                    )
                else:
                    output = router(hidden, logits, input_ids, count)
                outputs.append(output)
        return outputs

    with envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.override(False):
        forward()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, auto_dispatch_capture=True):
            assert torch.npu.is_current_stream_capturing()
            outputs = forward()
    if real:
        assert not recorder.recording
        recorder.start_record()
        assert recorder.recording
    # Capture only records addresses. Keep router weights and other graph
    # inputs alive until the last replay.
    return SimpleNamespace(
        graph=graph, outputs=outputs, valid=count, counts=counts, forward=forward
    )


def check_outputs(base, candidate, valid):
    for arm in (base, candidate):
        arm.valid.fill_(valid)
        if arm.counts is not None:
            arm.counts.zero_()
        arm.graph.replay()
        torch.npu.synchronize()
    for layer, (before, after) in enumerate(zip(base.outputs, candidate.outputs)):
        before_ids, after_ids = before.topk_ids.cpu(), after.topk_ids.cpu()
        before_weights = before.topk_weights.cpu().view(torch.int32)
        after_weights = after.topk_weights.cpu().view(torch.int32)
        assert torch.equal(before_ids, after_ids), (layer, valid, "ids")
        assert torch.equal(before_weights, after_weights), (layer, valid, "weights")
        assert (after_ids >= 0).all()
        assert (after_weights[valid:] == 0).all()
        if base.counts is not None:
            expected = torch.bincount(
                before_ids[:valid, :ROUTED].reshape(-1).long(), minlength=EXPERTS
            )
            for arm in (base, candidate):
                assert torch.equal(arm.counts[layer].cpu().long(), expected), (
                    layer,
                    valid,
                    "histogram",
                )
    return {
        "valid_rows": valid,
        "matching_dispatch_layers": len(base.outputs),
        "histogram_sum_per_layer": valid * ROUTED if base.counts is not None else None,
    }


def replay_sample(run, repeats):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        run.graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def paired_times(base, candidate):
    for run in (base, candidate):
        replay_sample(run, 15)
    samples = []
    for index in range(10):
        pair = (("base", base), ("candidate", candidate))
        if index % 2:
            pair = pair[::-1]
        samples.append({name: replay_sample(run, 20) for name, run in pair})
    return {
        "unit": "us/replay",
        "samples": samples,
        "replays_per_sample": 20,
        "median": {
            name: statistics.median(pair[name] for pair in samples)
            for name in ("base", "candidate")
        },
        "median_paired_saving": statistics.median(
            pair["base"] - pair["candidate"] for pair in samples
        ),
    }


def profile_graph(run, output):
    profiler = torch_npu.profiler
    cfg = profiler._ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.AiCoreNone,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        record_shapes=True,
        experimental_config=cfg,
        on_trace_ready=profiler.tensorboard_trace_handler(str(output)),
    ):
        for _ in range(PROFILE_REPLAYS):
            run.graph.replay()
        torch.npu.synchronize()


def main():
    parser = argparse.ArgumentParser()
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--profile", action="store_const", dest="kind", const="standard")
    profile.add_argument("--profile-hash", action="store_const", dest="kind", const="hash")
    args = parser.parse_args()
    torch.npu.set_device(0)
    root = Path.cwd()
    manifest = json.loads((root / "source-manifest.json").read_text())
    candidate = (expert_distribution, topk, hash_topk)
    base = tuple(
        load_base_module(f"baseline_topk_probe_{i}", module, root, manifest)
        for i, module in enumerate(candidate)
    )
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    torch.manual_seed(29)
    report = {
        "upstream": manifest["base"],
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "comparisons": {},
    }
    trace_suffix = "-hash" if args.kind == "hash" else ""
    result_file = root / (f"profile{trace_suffix}-result.json" if args.kind else "graph-result.json")
    with get_parallel().override(
        tp_size=1, attn_dp_size=1, attn_tp_size=1, attn_tp_rank=0, moe_ep_size=1
    ):
        cases = [
            ("standard", 320, 40, False, torch.int32),
            ("standard", 480, 40, False, torch.int32),
            ("standard", 320, 1, True, torch.int32),
            ("hash", 320, 1, False, torch.int32),
            ("hash", 320, 1, True, torch.int64),
        ]
        if args.kind:
            cases = [case for case in cases if case[0] == args.kind and not case[3]][:1]
        for kind, rows, layers, real, count_dtype in cases:
            name = f"{kind}.{rows}.{layers}.{'stat' if real else 'noop'}"
            print("START", name, flush=True)
            inputs = (
                torch.zeros((rows, 4), device="npu", dtype=torch.bfloat16),
                torch.randn((rows, EXPERTS), dtype=torch.float32).to("npu"),
                torch.arange(rows).to("npu"),
            )
            a = capture(base, inputs, kind, layers, real, count_dtype)
            b = capture(candidate, inputs, kind, layers, real, count_dtype)
            report["comparisons"][name] = {
                "count_dtype": str(count_dtype),
                "captured_with_recording_off": real,
                "dispatch_and_counts": [
                    check_outputs(a, b, valid) for valid in (0, rows, rows - 15)
                ],
            }
            if args.kind:
                for label, arm in (("base", a), ("candidate", b)):
                    profile_graph(arm, root / f"trace-{label}{trace_suffix}")
                report["profile_replays_per_arm"] = PROFILE_REPLAYS
            elif not real:
                report["comparisons"][name]["timing"] = paired_times(a, b)
            result_file.write_text(json.dumps(report, indent=2) + "\n")
            print("PASS", name, flush=True)
            del a, b
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()

