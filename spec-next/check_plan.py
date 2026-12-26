"""CPU examples for a local prefill + verify plan. No inference or KV writes."""
from __future__ import annotations
import ast
from itertools import product
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import torch

spec = Path(sys.argv[1]) / 'python/sglang/srt/speculative'
Plan = runpy.run_path(str(spec/'dp_spec_prefill_coordination.py'))['DPSpecPrefillCoordinationPlan']
# Run only the unmodified tail helper to avoid loading device-only imports.
path = spec/'eagle_utils.py'
node = next(n for n in ast.parse(path.read_text(encoding='utf8')).body
            if isinstance(n, ast.FunctionDef) and n.name == '_eagle_prefill_tail_tokens')
exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'))
r, s = object(), object()
batch = SimpleNamespace(reqs=[r,s], chunked_req=r, input_ids=torch.tensor([10,11,12,20]),
                        chunked_req_next_prompt_token=13)
sample = torch.tensor([99,88])
tail = _eagle_prefill_tail_tokens(batch, sample)
assert tail.tolist()==[13,88] and sample.tolist()==[99,88]
batch.chunked_req_next_prompt_token=None
assert _eagle_prefill_tail_tokens(batch, sample).tolist()==[99,88]
print('EAGLE prefill tail: intermediate',tail.tolist(),'final',sample.tolist())

# Rank 0: one 510-token chunk and two running rows. Rank 1: two running rows.
# Feed a synthetic ordinary mixed batch to the existing count function.
plan = Plan([512,2], [3,2], torch.tensor([True,False]), 1, 2)
assert plan.phase_counts('target')[0] == [512,4]
print('Current phase_counts(target), W=2:',plan.phase_counts('target')[0])
print('Proposed split counts: prefill [510, 0], verify [4, 4]')

def commit(rows, widths, accepted):
    if len(rows)!=len(set(rows)) or not len(rows)==len(widths)==len(accepted):
        raise ValueError('row mapping')
    offset, ranges = 0, {}
    for row, w, a in zip(rows,widths,accepted):
        if not 1 <= a <= w:
            raise ValueError('invalid length')
        ranges[row] = range(offset, offset+a)
        offset += w
    return ranges

# Reference only: compare a flattened prefix gather against a per-row mask.
for width in [2,16]:
    rows = [19, 4]
    slots = torch.arange(2*width).view(2,width)
    for lens in product(range(1,width+1),repeat=2):
        ranges = commit(rows,[width]*2,lens)
        mask = torch.arange(width)[None,:] < torch.tensor(lens)[:,None]
        assert [i for row in rows for i in ranges[row]] == slots[mask].tolist()
        assert [ranges[row][-1] for row in reversed(rows)] == [width+lens[1]-1,lens[0]-1]
    print(f'Reference prefix gather W={width}: {width**2} pairs passed')
assert [r[-1] for r in commit([19,4],[2,2],[1,2]).values()]==[0,3]
for bad in ([0,2],[1,3]):
    try:
        commit([19,4],[2,2],bad)
    except ValueError:
        continue
    raise AssertionError(bad)

