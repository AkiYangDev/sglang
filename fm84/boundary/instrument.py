from pathlib import Path

root = Path("python/sglang/srt")
p = root / "model_executor/model_runner.py"
s = p.read_text()
marker = "        return output\n\n    def _reset_new_request_rows"
assert s.count(marker) == 1
s = s.replace(
    marker,
    """        # Log PyTorch high-water marks without synchronizing every decode step.
        self._mem_seq = getattr(self, "_mem_seq", 0) + 1
        if self._mem_seq % 64 == 0 or not forward_batch.forward_mode.is_decode():
            import time as _clock
            _npu = torch.npu
            _free, _total = _npu.mem_get_info()
            with open(f"/out/peak{_npu.current_device()}.tsv", "a") as _f:
                print(_clock.time(), self._mem_seq, forward_batch.forward_mode.name,
                      _npu.memory_allocated(), _npu.memory_reserved(),
                      _npu.max_memory_allocated(), _npu.max_memory_reserved(),
                      _free, _total, file=_f, sep="\\t")
"""
    + marker,
)
p.write_text(s)
for rel in (
    "managers/scheduler_components/profiler_manager.py",
    "observability/profile_utils.py",
):
    p = root / rel
    s = p.read_text()
    marker = "torch.profiler.profile(\n"
    assert s.count(marker) == 1
    i = s.index(marker)
    indent = len(s[s.rfind("\n", 0, i) + 1 : i]) - len(
        s[s.rfind("\n", 0, i) + 1 : i].lstrip()
    )
    p.write_text(
        s.replace(marker, marker + " " * (indent + 4) + "profile_memory=True,\n")
    )
