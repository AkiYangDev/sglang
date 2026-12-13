import torch, torch_npu
from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

torch.npu.set_device(0)
torch.manual_seed(17)
def idx(rows):
    return (torch.tensor(rows, device="npu")[:, None]*128 + torch.arange(128, device="npu")).flatten()
keep=[]
for slots in [128,64,64,128]:
    for dtype,width in [(torch.uint8,320),(torch.int8,64),(torch.float32,1)]:
        cpu=torch.randint(0,120,(9,slots,1,width)).to(dtype)
        dev=cpu.npu()
        pool=DeepSeekV4PagedHostPool(pool_name='test', device_buffers=[dev], item_bytes=cpu[0].nbytes, num_host_pages=11,slot_page_size=128, page_aligned_only=True)
        keep.append((pool,dev))
        host=idx([3,1,8])
        pool.backup_from_device_all_layer(None,host,idx([4,6,2]),"kernel_ascend")
        torch.npu.synchronize()
        ref=cpu[[4,6,2]]
        assert torch.equal(pool._host_page_view(0)[0,[3,1,8]],ref), "backup failed"
        dev.zero_()
        pool.load_to_device_per_layer(None,host,idx([7,2,5]),0,"kernel_ascend")
        torch.npu.synchronize()
        expected=torch.zeros_like(cpu)
        expected[[7,2,5]]=ref
        assert torch.equal(dev.cpu(),expected), "restore failed"
        print("PASS",slots,dtype,width,cpu[0].nbytes,flush=True)
