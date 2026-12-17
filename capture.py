"""Save request timestamps after both native reports. Client copy only."""

import sys
from pathlib import Path

p = Path(sys.argv[1]) / "sglang/benchmark/steady_state_serving.py"
s = p.read_text()
needle = "        _append_metrics(output_file, steady_state_metrics)"
assert s.count(needle) == 1
s = s.replace(
    needle,
    needle
    + """
        with Path(output_file).with_name("timing.json").open("w") as stream:
            json.dump([[o.start_time, o.latency, o.ttft, o.output_len, o.success]
                       for o in captured["outputs"]], stream)
""",
)
compile(s, str(p), "exec")
p.write_text(s)
