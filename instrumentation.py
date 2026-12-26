from pathlib import Path

f = Path("python/sglang/srt/entrypoints/http_server.py")
s = f.read_text()
old = "    contract_error = generate_contract_error(await request.json())"
assert s.count(old) == 1
s = s.replace(
    old,
    """    from sglang.srt.entrypoints.test_pr_contract import generate_contract_error as candidate
    from time import perf_counter_ns
    arm = request.headers.get("x-validator", "main")
    body = await request.json()
    check = candidate if arm == "head" else generate_contract_error
    start = perf_counter_ns()
    contract_error = check(body)
    duration = perf_counter_ns() - start
    if "x-measure" in request.headers:
        with open("validate.tsv","a") as log:
            print(request.headers["x-measure"],arm,len(body.get("input_ids",[])),duration,file=log)
    del body""",
)
f.write_text(s)
