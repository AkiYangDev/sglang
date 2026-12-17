"""Set the measured per-DP limit on an idle service, then verify all ranks."""
from pathlib import Path
import requests

session = requests.Session()
session.trust_env = False
session.headers["Authorization"] = " ".join(("Bearer", Path(".admin").read_text().strip()))
base = "http://127.0.0.1:30000"
metrics = session.get(base + "/metrics", timeout=10)
metrics.raise_for_status()
active = [float(line.split()[-1]) for line in metrics.text.splitlines()
          if line.startswith(("sglang:num_queue_reqs{", "sglang:num_running_reqs{"))]
if len(active) != 32 or any(active):
    raise SystemExit("Wait for all 16 DP groups to be ready and idle")
response = session.post(base + "/set_internal_state",
                        json={"server_args": {"pp_max_micro_batch_size": 21}}, timeout=30)
response.raise_for_status()
info = session.get(base + "/server_info", timeout=15)
info.raise_for_status()
caps = [d.get("pp_max_micro_batch_size") for d in info.json()["internal_states"]]
print("Per-DP limits:", caps)
if caps != [21] * 16:
    raise SystemExit("The DP limits do not match the measured setup")
