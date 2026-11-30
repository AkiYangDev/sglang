"""Materialize the tested upstream and PR source files from a local Git clone."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
FILES = {
    "47629": "python/sglang/srt/hardware_backend/npu/moe/topk.py",
    "47659": "python/sglang/srt/hardware_backend/npu/memory_pool_npu.py",
    "47663": "python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py",
}
DEPENDENCIES = {
    "dcp-layout.py": (
        "python/sglang/srt/layers/dcp/layout.py",
        "f3a2791e0bcd290cadeb8d7c654fe7a3c3bc8e068f8c545bd2bda62f7a191614",
    ),
    "shared-topk.py": (
        "python/sglang/srt/layers/moe/topk.py",
        "10b87fb71ed7a997bdf7f4c225b9822237dd2c112f8fc7d641ed0e522f6ddb44",
    ),
}


def read_source(repo, commit, path, digest):
    data = subprocess.check_output(["git", "-C", str(repo), "show", f"{commit}:{path}"])
    assert hashlib.sha256(data).hexdigest() == digest, (commit, path)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Path to the SGLang Git clone")
    args = parser.parse_args()
    manifest = json.loads((HERE / "manifest.json").read_text())
    for pr, source in FILES.items():
        entry = manifest[pr]
        for label, key in (("base", "base"), ("pr", "head")):
            data = read_source(args.repo, entry[key], source, entry[f"{label}_sha256"])
            (HERE / f"{pr}-{label}.py").write_bytes(data)
    for name, (source, digest) in DEPENDENCIES.items():
        data = read_source(args.repo, manifest["47629"]["base"], source, digest)
        (HERE / name).write_bytes(data)


if __name__ == "__main__":
    main()

