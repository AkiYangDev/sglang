"""Run after the timed groups. Persist only response hashes and usage."""

import hashlib
import json
import runpy
from urllib.request import Request, urlopen

make = runpy.run_path("/work/limits.py")["make"]
for case, fill in [("one", 3876), ("three", 3474)]:
    for sample in (0, 37):
        req = make(case, sample, 32, fill)
        body = json.loads(req.data)
        body["stream"] = False
        del body["stream_options"]
        call = Request(
            req.full_url,
            json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(call, timeout=90) as response:
            obj = json.load(response)
        choice = obj["choices"][0]
        text = choice["message"]["content"]
        usage = obj["usage"]
        assert text and choice["finish_reason"] == "length"
        assert usage["prompt_tokens"] == 4096 and usage["completion_tokens"] == 32
        print(
            case,
            sample,
            usage["prompt_tokens"],
            usage["completion_tokens"],
            hashlib.sha256(text.encode()).hexdigest(),
            flush=True,
        )
