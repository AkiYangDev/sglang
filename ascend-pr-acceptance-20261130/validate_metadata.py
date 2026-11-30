import ast
import hashlib
import itertools
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
import torch_npu
from torch.utils._python_dispatch import TorchDispatchMode


ROOT = Path(__file__).resolve().parent
CASE = json.loads((ROOT / "manifest.json").read_text())["47663"]
DEVICE = "npu:0"


def load(name, digest):
    source = (ROOT / name).read_bytes()
    assert hashlib.sha256(source).hexdigest() == digest
    members = {"_build_seq_metadata_prefill", "_extend_prefix_lens_cpu", "_to_cpu_int_list"}
    nodes = [
        node
        for cls in ast.parse(source).body
        if isinstance(cls, ast.ClassDef)
        for node in cls.body
        if getattr(node, "name", None) in members
    ]
    assert len(nodes) == len(members)
    backend = ast.parse("class Backend: pass").body[0]
    backend.body = nodes
    namespace = dict(torch=torch, Optional=Optional, ForwardBatch=object)
    exec(compile(ast.Module(body=[backend], type_ignores=[]), name, "exec"), namespace)
    return namespace["Backend"]


class CountD2H(TorchDispatchMode):
    def __init__(self, cu):
        self.cu = cu
        self.cu_copies = 0
        self.other_copies = 0

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        device = kwargs.get("device")
        if (fn == torch.ops.aten._to_copy.default and args[0].device.type == "npu"
                and device is not None and torch.device(device).type == "cpu"):
            if args[0] is self.cu:
                self.cu_copies += 1
            else:
                self.other_copies += 1
        return fn(*args, **kwargs)


def fixture(backend_type, lengths, mirror, prefix):
    bs = len(lengths)
    offsets = [0, *itertools.accumulate(lengths)]
    history = [idx * 37 + 7 for idx in range(bs)]
    cu_host = torch.tensor(offsets, dtype=torch.int64)
    seq = torch.tensor([h + n for h, n in zip(history, lengths)], device=DEVICE, dtype=torch.int64)
    fm = SimpleNamespace(actual_seq_lengths_q_pa=cu_host.to(DEVICE))
    if mirror != "missing":
        fm.actual_seq_lengths_q_pa_cpu = cu_host if mirror == "present" else None
    batch = SimpleNamespace(batch_size=bs, seq_lens=seq, extend_prefix_lens=None)
    if prefix == "device":
        batch.extend_prefix_lens = torch.tensor(history, device=DEVICE, dtype=torch.int64)
    elif prefix == "host":
        batch.extend_prefix_lens_cpu = history
    elif prefix == "derived":
        batch.seq_lens_cpu = [h + n for h, n in zip(history, lengths)]
        batch.extend_seq_lens_cpu = lengths
    elif prefix == "short_host":
        batch.extend_prefix_lens_cpu = history[:1]
    oracle_prefix = batch.extend_prefix_lens_cpu if prefix == "short_host" else history
    if prefix == "absent":
        oracle_prefix = None
    oracle_start = (oracle_prefix or []) + [0] * (bs - len(oracle_prefix or []))
    oracle = (offsets, oracle_prefix, oracle_start, lengths, max([1, *lengths]))
    backend = backend_type()
    backend.forward_metadata = fm
    return backend, batch, oracle


def run_case(backend, batch, oracle):
    fm = backend.forward_metadata
    observed = CountD2H(fm.actual_seq_lengths_q_pa)
    with observed:
        cu, prefix = backend._build_seq_metadata_prefill(batch)
    start = fm.start_pos.cpu().tolist()
    used = fm.seqused.cpu().tolist()
    got = (cu, prefix, start, used, fm.dsv4_max_input_capacity)
    assert got == oracle, (got, oracle)
    assert fm.start_pos.dtype == fm.seqused.dtype == torch.int32
    assert fm.start_pos.device.type == fm.seqused.device.type == "npu"
    return [observed.cu_copies, observed.other_copies]


def block(backend, batch, reps):
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(reps):
        backend._build_seq_metadata_prefill(batch)
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / (1000 * reps)


def measure(backends, bs, mirror):
    lengths = [((idx + 1) * 63) % 193 for idx in range(bs)]
    arms = [fixture(backend, lengths, mirror, "host")[:2] for backend in backends]
    for backend, batch in arms:
        block(backend, batch, 64)
    samples = [[], []]
    for rep in range(9):
        for arm in ([0, 1] if rep % 2 == 0 else [1, 0]):
            samples[arm].append(block(*arms[arm], 128))
    return dict(
        bs=bs, mirror=mirror, iterations_per_sample=128, samples_us=samples,
        before_us=statistics.median(samples[0]), after_us=statistics.median(samples[1]),
        paired_delta_us=statistics.median([a - b for a, b in zip(*samples)]),
    )


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    backends = [
        load(f"47663-{name}.py", CASE[key])
        for name, key in (("base", "base_sha256"), ("pr", "pr_sha256"))
    ]
    cases = itertools.product(
        ([], [0], [6], [0, 5, 2], [4096, 0, 32, 100]),
        ("present", "missing", "none"),
        ("device", "host", "derived", "short_host", "absent"),
    )
    rows = []
    for lengths, mirror, prefix in cases:
        baseline, candidate = (
            run_case(*fixture(backend, lengths, mirror, prefix))
            for backend in backends
        )
        assert baseline == [1, int(prefix == "device")], (baseline, mirror, prefix)
        assert candidate == [int(mirror != "present"), int(prefix == "device")], (candidate, mirror, prefix)
        rows.append(dict(lengths=lengths, mirror=mirror, prefix=prefix, before_d2h=baseline, after_d2h=candidate))
    perf = [measure(backends, bs, mirror) for bs, mirror in itertools.product((1, 16, 64), ("present", "missing"))]
    result = dict(
        commit=CASE["head"], base=CASE["base"], source_sha256=CASE["pr_sha256"],
        device=torch.npu.get_device_name(0), torch=torch.__version__, torch_npu=torch_npu.__version__,
        cases=len(rows), rows=rows, perf=perf,
    )
    (ROOT / "result-47663.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}), flush=True)

