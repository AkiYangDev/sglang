from pathlib import Path
import sys

p = Path(sys.argv[1]) / "sglang/srt/models/deepseek_v2.py"
s = p.read_text()
start = s.index("            topk_output = (\n                try_mega_gate(")
idx = s.index(
    "            if (\n                not self._combine_includes_shared", start
)
s = (
    s[:idx]
    + """            if _is_npu and forward_batch.forward_mode.is_extend() and hidden_states.size(0) == 128 and topk_output is not None and not self._route_snapshot:
                from route_snapshot import snapshot
                self._route_snapshot = snapshot(self, hidden_states, forward_batch, topk_output)
"""
    + s[idx:]
)
s = s.replace(
    "class DeepseekV2MoE(nn.Module):",
    "class DeepseekV2MoE(nn.Module):\n    _route_snapshot = False",
)
assert "_route_snapshot = False" in s
compile(s, str(p), "exec")
p.write_text(s)
