from pathlib import Path
import sys

p = Path(sys.argv[1]) / "sglang/srt/models/deepseek_v2.py"
s = p.read_text()
point = s.index("            topk_output = (\n                try_mega_gate(")
end = s.index(
    "            if (\n                not self._combine_includes_shared", point
)
s = (
    s[:point]
    + """            diag = ""
            if _is_npu and forward_batch.forward_mode.is_extend() and hidden_states.size(0) == 128:
                from route_probe import compare, mode, score
                diag = mode()
            topk_output = (
                try_mega_gate(self, hidden_states, input_ids_global, forward_batch)
                if _is_npu and diag not in ("native", "fp32", "rounded")
                else None
            )
            if topk_output is None:
                if diag in ("fp32", "rounded"):
                    router_logits = score(hidden_states, self.gate.weight)
                    if diag == "rounded":
                        router_logits = router_logits.bfloat16()
                else:
                    router_logits = self.gate(hidden_states, forward_batch=forward_batch)
            elif diag == "compare":
                compare(self, hidden_states, input_ids_global, forward_batch, topk_output)
"""
    + s[end:]
)
compile(s, str(p), "exec")
p.write_text(s)
