"""Intervene on the router only in a private eager prefill server. No timings."""

from pathlib import Path
import sys

p = Path(sys.argv[1]) / "sglang/srt/models/deepseek_v2.py"
s = p.read_text()
start = s.index("            topk_output = (\n                try_mega_gate(")
end = s.index(
    "            if (\n                not self._combine_includes_shared", start
)
s = (
    s[:start]
    + """            test_mode = ""
            if _is_npu and forward_batch.forward_mode.is_extend():
                from isolate_routes import mode, mix
                test_mode = mode()
            topk_output = (
                try_mega_gate(self, hidden_states, input_ids_global, forward_batch)
                if _is_npu and test_mode != "native"
                else None
            )
            if topk_output is None:
                router_logits = self.gate(hidden_states, forward_batch=forward_batch)
            elif test_mode and test_mode != "fused":
                mix(self, hidden_states, forward_batch, topk_output, test_mode)
"""
    + s[end:]
)
compile(s, str(p), "exec")
p.write_text(s)
