"""Exercise local graph admission on a CPU, with no device operations or timings.

Pass the unmodified dsv41_vit_graph.py from sgl-project/sglang at
8810f7dbf5d98113bfa089a0dcb817a895cf9dff. Only its local policy is exercised.
"""

import ast
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import sys

EXPECTED = "97488e926af592d02541c813eec5703da71caa431f5fbfb59a148de343177a32"
A = ((34, 46),)
B = ((46, 34),)
C = ((36, 48),)
D = ((48, 48),)
X = ((24, 32), (24, 40))
Y = ((24, 36), (24, 36))


def load_cache(path):
    source = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(source).hexdigest() != EXPECTED:
        raise ValueError("Expected the unmodified file at commit 8810f7dbf5")
    # Use the real constants and class, without importing torch or msgspec.
    tree = ast.parse(source)
    tree.body = [node for node in tree.body
                 if isinstance(node, ast.Assign)
                 or (isinstance(node, ast.ClassDef)
                     and node.name == "DSV41VisionGraphCache")]
    stream = SimpleNamespace(npu_stream=1)
    npu = SimpleNamespace(current_stream=lambda device: stream)
    env = dict(OrderedDict=OrderedDict, torch=SimpleNamespace(npu=npu),
               _can_capture=lambda: True)
    exec(compile(tree, str(path), "exec"), env)
    return env["DSV41VisionGraphCache"]


class Buffer:
    device = "fake-device"
    dtype = "bf16"

    def __init__(self, value, shape=()):
        self.value = value
        self.shape = shape

    def copy_(self, other):
        self.value = other.value

    def clone(self):
        return Buffer(self.value, self.shape)


class Tower:
    @staticmethod
    def prepare_grids(grids, device):
        return Buffer(grids), Buffer(grids), None

    @staticmethod
    def _run_blocks(patches, cos, sin, metadata):
        return Buffer((patches.value, cos.value, sin.value))


def capture(tower, patches, grids, stream, inputs):
    cos, sin, _ = inputs
    entry = SimpleNamespace(patches=patches.clone(), grids=grids,
                            plays=0, tables={grids: (cos, sin)}, cos=cos.clone(),
                            sin=sin.clone(), output=Buffer(None))

    def replay():
        entry.plays += 1
        entry.output.copy_(tower._run_blocks(entry.patches, entry.cos, entry.sin, None))

    entry.graph = SimpleNamespace(replay=replay)
    return entry


def trial(cache_type, sequence, capacity, max_patches=4096):
    cache = cache_type(capacity, max_patches=max_patches)
    cache._capture = capture
    actions, outputs = [], []
    for i, grids in enumerate(sequence):
        n = sum(h*w for h, w in grids)
        patches = Buffer(i, (n, 588))
        before = len(cache.graphs)
        # Classify by actual branch, independent of the warmup threshold.
        plays = sum(e.plays for e in cache.graphs.values())
        outputs.append(cache.run(Tower, patches, grids))
        if len(cache.graphs) > before:
            actions.append("C")
        elif sum(e.plays for e in cache.graphs.values()) > plays:
            actions.append("R")
        else:
            actions.append("E")
    # Earlier returned values must survive later writes into the same graph.
    if [x.value for x in outputs] != [(i, g, g) for i, g in enumerate(sequence)]:
        raise ValueError("Stale input, grid or returned buffer")
    return "".join(actions)


if __name__ == "__main__":
    cache_type = load_cache(Path(sys.argv[1]))
    for name, seq, capacity, limit, expected in [
        ("A A A B C", [A, A, A, B, C], 2, 4096, "EECRE"),
        ("X X X Y X", [X, X, X, Y, X], 2, 4096, "EECER"),
        ("D3 A9", [D]*3 + [A]*9, 1, 4096, "EEC" + "E"*9),
        ("A9 D3", [A]*9 + [D]*3, 1, 4096, "EEC" + "R"*6 + "E"*3),
        ("D3 A9", [D]*3 + [A]*9, 2, 4096, "EECEEC" + "R"*6),
        ("64x64", [((64, 64),)]*4, 1, 3072, "EEEE"),
        ("64x64", [((64, 64),)]*4, 1, 4096, "EECR"),
    ]:
        actions = trial(cache_type, seq, capacity, limit)
        if actions != expected:
            raise ValueError((name, actions, expected))
        print(f"{name:10} cap={capacity} limit={limit} {actions}")
