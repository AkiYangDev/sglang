"""Generate role-local Mooncake config files. No service or remote access."""
import json
import os
import sys
from pathlib import Path

role, = sys.argv[1:]
if role not in ("prefill", "decode"):
    raise SystemExit("Use prefill or decode")
ip = os.environ["P_HOST" if role=="prefill" else "D_HOST"]
tent = {
    "metadata_type":"p2p", "rpc_server_hostname":ip, "rpc_server_port":0, "log_level":"info",
    "transports":{"memfabric":{"enable": True}, **{n: {"enable":False} for n in
        "ascend_direct rdma tcp shm gds hp_tcp fabric mnnvl nvlink".split()}},
    "policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}],
}
Path("tent.json").write_text(json.dumps(tent,indent=2)+"\n")
if role=="prefill":
    path = Path(os.environ["L3_DIR"]).resolve()
    path.mkdir(parents=True,exist_ok=True)
    if any(path.iterdir()):
        raise SystemExit("Use a new empty SSD directory for a new run")
    store = {
        "master_server_address":"127.0.0.1:31482", "local_hostname":ip,
        "metadata_server":"P2PHANDSHAKE", "protocol":"ascend",
        "global_segment_size":"2gb", "local_buffer_size":134217728,
        "extra_backend_tag":"mc13ssd1", "enable_ssd_offload":True,
        "ssd_offload_path":str(path),
    }
    Path("store.json").write_text(json.dumps(store,indent=2)+"\n")
