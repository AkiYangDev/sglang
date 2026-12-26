import json
import os
import random
import statistics
import time
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.openai import candidate_tok as b
from sglang.srt.entrypoints.openai import serving_tokenize as a
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from transformers import PreTrainedTokenizerFast

reset_context()
publish(ServerArgs(model_path="dummy"), role="tokenizer")
tok = PreTrainedTokenizerFast(tokenizer_file=os.environ["MODEL"] + "/tokenizer.json")
tm = SimpleNamespace(
    tokenizer=tok,
    model_config=SimpleNamespace(vocab_size=len(tok)),
    server_args=None,
    request_logger=SimpleNamespace(log_requests=False),
)
handlers = [cls.OpenAIServingDetokenize(tm) for cls in (a, b)]
app = FastAPI()
app.router.routes.extend(
    r
    for r in http_server.app.routes
    if getattr(r, "path", "") in ["/v1/detokenize", "/detokenize"]
)
rng = random.Random(337)
print(len(tok), [getattr(r, "path", None) for r in app.routes])
with TestClient(app) as c:

    def call(j, path, body):
        app.state.openai_serving_detokenize = handlers[j]
        t = time.perf_counter_ns()
        resp = c.post(path, content=body, headers={"content-type": "application/json"})
        return (time.perf_counter_ns() - t) / 1e6, resp.status_code, resp.content

    for path in ("/detokenize", "/v1/detokenize"):
        for tokens in [
            [],
            [[]],
            [[1, 2], []],
            [1, 2],
            [True, "17", 91.0],
            [-1],
            [[123], [len(tok)]],
            [1, [2]],
        ]:
            body = json.dumps(dict(tokens=tokens)).encode()
            m, h = [call(j, path, body) for j in range(2)]
            assert m[1] < 500 and m[1:] == h[1:], (m, h)
        print(path, "parity 8")
    for rows, n in ((1, 4096), (1, 32768), (1, 131072), (8, 16384)):
        ids = [[rng.randrange(1000, 50000) for _ in range(n)] for r in range(rows)]
        body = json.dumps(
            dict(tokens=ids[0] if rows == 1 else ids), separators=(",", ":")
        ).encode()
        times = [[], []]
        for i in range(-3, 16):
            for j in [i % 2, 1 - i % 2]:
                elapsed, status, data = call(j, "/v1/detokenize", body)
                assert status == 200, (status, data[:200])
                if i == -3 and j == i % 2:
                    ref = data
                assert data == ref
                if i >= 0:
                    times[j].append(elapsed)
        print(
            json.dumps(
                dict(
                    rows=rows,
                    n=n,
                    ms=list(map(statistics.median, times)),
                    samples=times,
                )
            )
        )
print("PASS")
