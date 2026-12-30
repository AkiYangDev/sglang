"""Instrument a separate eager validation server. Never use this for timing."""
from pathlib import Path

layer = Path("python/sglang/srt/layers/engram.py")
baseline = Path("orig.py").read_text()
candidate = Path("engram.py").read_text()
assert layer.read_text() == candidate
start = baseline.index("def engram_gate(")
end = baseline.index("class Engram(", start)
reference = baseline[start:end].replace("def engram_gate(", "def _original_gate(", 1)
wrapper = '''
def engram_gate(x, *args, **kwargs):
    expected = _original_gate(x, *args, **kwargs)
    actual = _candidate_gate(x, *args, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    rank = torch.distributed.get_rank()
    with open(f"/out/verified{rank}.tsv", "a") as log:
        print(x.size(0), x.size(1), x.size(2), str(x.dtype), file=log, sep="\\t")
    return actual


'''
layer.write_text(candidate.replace("def engram_gate(", reference + wrapper + "def _candidate_gate(", 1))
