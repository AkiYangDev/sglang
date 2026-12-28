import acl, time, os
from pathlib import Path

rc = acl.init()
print("acl init", rc)
assert rc == 0
for i in range(4):
    rc = acl.rt.set_device(i)
    assert rc == 0
    before, total, ret = acl.rt.get_mem_info(0)
    assert ret == 0
    size = int(os.environ["HOLD_MIB"]) << 20
    ptr, ret = acl.rt.malloc(size, 0)
    assert ret == 0
    after, total, ret = acl.rt.get_mem_info(0)
    print(
        i,
        "before_MiB",
        before >> 20,
        "after_MiB",
        after >> 20,
        "total_MiB",
        total >> 20,
        "held_MiB",
        (before - after) >> 20,
        flush=True,
    )
    assert ret == 0 and before - after >= size
Path("/out/" + os.environ["TAG"] + ".held").touch()
while True:
    time.sleep(60)
