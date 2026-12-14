"""Check one independent greedy generation before starting the timed run."""
import hashlib
import json
from pathlib import Path

import requests

response = requests.post(
    "http://127.0.0.1:30000/generate",
    json={
        "input_ids": json.loads(Path("prompt.ids.json").read_text()),
        "routed_dp_rank": 0,
        "sampling_params": {"max_new_tokens": 1024, "temperature": 0, "ignore_eos": True},
    },
    timeout=200,
)
response.raise_for_status()
data = response.json()
info = data["meta_info"]
ids = data["output_ids"]
if info["cached_tokens"] != 130944 or info["completion_tokens"] != 1024 or len(ids) != 1024:
    raise SystemExit("Unexpected cache or output length")
digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
print("Independent greedy check", len(ids), digest)
if digest != "f99a9a51f505f4acc4f0402a87c8e58c52733bd062764134a57f8bfcdb0728b8":
    raise SystemExit("Generated IDs differ from the reference for this fixed prompt")
