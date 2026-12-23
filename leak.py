"""Inject a resource-tracker failure after source creation and check rollback."""
from pathlib import Path
from unittest.mock import patch
import hashlib
import torch
from sglang.srt.multimodal.transport import staged_shm as stage

print("module SHA256", hashlib.sha256(Path(stage.__file__).read_bytes()).hexdigest())
name = stage.make_shm_name("mm")
path = Path("/dev/shm") / name
assert not path.exists()
data = torch.arange(64, dtype=torch.uint8)
try:
    with patch.object(stage, "make_shm_name", return_value=name), patch(
        "multiprocessing.resource_tracker.register", side_effect=OSError("tracker unavailable")
    ):
        result = stage.stage_feature_in_shm(data)
    print("input preserved:", result is data, "| orphaned source:", path.exists())
    assert result is data
finally:
    path.unlink(missing_ok=True)
print("source exists after probe cleanup:", path.exists())
