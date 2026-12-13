"""Read-only checks before loading a model on a new 1P1D pair."""
import argparse
from importlib import metadata
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request

def run(*args):
    return subprocess.check_output(args, text=True).strip()

def require(ok, message):
    if not ok:
        raise SystemExit("CHECK FAILED: " + message)

def value(name):
    v = os.environ.get(name)
    require(v, "set " + name)
    return v

def version(name):
    try:
        print(name, metadata.version(name))
    except metadata.PackageNotFoundError:
        raise SystemExit("Missing package " + name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["prefill", "decode", "client"])
    role = ap.parse_args().role
    p, d = value("P_HOST"), value("D_HOST")
    require(p != d and all(ipaddress.ip_address(x).version == 4 for x in (p, d)),
            "expected two distinct IPv4 addresses")
    model = Path(value("MODEL_PATH"))
    require((model/"config.json").is_file(), "missing model config.json")
    if role == 'client':
        import ais_bench.benchmark as bench
        print("AISBench", bench.__version__)
        for prog in ("curl","flock"):
            require(shutil.which(prog), "missing " + prog)
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for target in [p+":31151/metrics", d+":31152/metrics", "127.0.0.1:31153/readyz"]:
            with http.open("http://"+target, timeout=8) as res:
                require(res.status==200, "server not ready")
        print("Client HTTP checks passed")
        return
    require(any(model.glob("*.safetensors")), "no local safetensors shards")
    repo = value("SGLANG_REPO")
    revision = run("git", "-C", repo, "rev-parse", "HEAD")
    require(revision == "b4507d7a679b0a772b9590dba3f24b1f7533194e",
            "wrong base revision " + revision)
    if role == "prefill":
        run("git", "-C", repo, "apply", "--reverse", "--check",
            str(Path("pr1508.patch").resolve()))
    if role == "decode":
        require(shutil.which("sgl-router"), "missing sgl-router")
        print(run("sgl-router","--version"))
    for path in ["/usr/local/Ascend/cann/set_env.sh",
                 "/usr/local/Ascend/nnal/atb/set_env.sh", "/etc/hccn.conf"]:
        require(Path(path).is_file(), "missing " + path)
    for pkg in ("torch","torch-npu","sgl-kernel-npu","memfabric-hybrid"):
        version(pkg)
    from memfabric_hybrid import TransferEngine
    require(hasattr(TransferEngine.TransDataOpType, "DEVICE_URMA"),
            "MemFabric does not expose DEVICE_URMA")
    import torch
    import torch_npu
    require(torch.npu.device_count()==8, "expected eight visible NPUs")
    config=Path("/etc/hccn.conf").read_text()
    addresses=re.findall(r"(?m)^address_([0-7])\s*=\s*([0-9.]+)\s*$", config)
    require(len(dict(addresses)) == 8, "check the eight local UBoE addresses")
    local = p if role=="prefill" else d
    ifaces = json.loads(run("ip","-j","address","show","dev",value("NIC_IFNAME")))
    require(any(a.get("local")==local for i in ifaces for a in i.get("addr_info",[])),
            "local service address not found on NIC_IFNAME")
    if role=="prefill":
        l3=Path(value("L3_DIR"))
        require(l3.is_absolute() and l3.is_dir() and os.access(l3,os.W_OK),
                "set L3_DIR to a writable absolute path")
        require(not any(l3.iterdir()), "choose an empty, dedicated L3 directory for a fresh run")
        fs=run("findmnt","-T",str(l3),"-n","-o","FSTYPE")
        print("L3 filesystem:",fs)
        require(fs not in {"nfs","nfs4","tmpfs","ramfs","cifs","ceph"},
                "use a local SSD for this experiment")
        free=shutil.disk_usage(l3).free/2**30
        print("L3 free GiB:", round(free,2))
        require(free>30, "file backend configured to retain 30 GiB free")
        print("Confirm physical NVMe backing on the host, especially for overlay mounts.")
    print("Local checks passed. Verify cross-node KV transfer with the short request.")

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit("CHECK FAILED: " + str(exc))
