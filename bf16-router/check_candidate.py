"""Check the fused BF16 router against a BF16 projection followed by CANN TopK."""
import os
from statistics import median
import torch
import torch_npu  # noqa: F401
import deep_gemm
from sgl_kernel_npu.operators.moe import moe_gating_top_k

torch.set_num_threads(1)
dev = torch.device("npu")
print("AI cores",torch.npu.get_device_properties(0).cube_core_num,"package",deep_gemm.__file__, "BF16",os.getenv("DG_MEGA_GATE_BF16_ROUTER"))

def measure(fn):
    for _ in range(12):
        fn()
    torch.npu.synchronize()
    values=[]
    for _ in range(5):
        start,end=[torch.npu.Event(enable_timing=True) for i in range(2)]
        start.record()
        for i in range(100):
            fn()
        end.record()
        end.synchronize()
        values.append(round(start.elapsed_time(end)*10,4))
    return median(values)

def run(m,k=6,nsteps=8,masked=False):
    torch.manual_seed(13844+m)
    ids=torch.empty((m,k),device=dev,dtype=torch.long)
    values=torch.empty_like(ids,dtype=torch.float32)
    w=(torch.randn(384,5120)*0.014).bfloat16().to(dev)
    mask=None
    active=m
    if masked:
        active=m-3
        mask=torch.arange(m,device=dev)<active
    def fused():
        deep_gemm.bf16_mega_gate(x,w,k,routed_scaling_factor=1.,ep_rank=0,bias=bias,use_shared_as_routed=False,num_shared_experts=0,out=(ids,values),mask=mask)
    def normal():
        return moe_gating_top_k(x=torch.nn.functional.linear(x,w).float(),k=k,bias=bias,norm_type=2,routed_scaling_factor=1.)
    diff=[]
    for step in range(nsteps):
        x=torch.randn(m,5120,dtype=torch.bfloat16).to(dev)
        bias=(torch.randn(384)*(0.01 if step%2 else 2.)).to(dev)
        a,b,_=normal()
        fused()
        if masked:
            assert (ids[active:].cpu()==-1).all() and (values[active:].cpu()==0).all()
        equal=(b[:active].cpu()==ids[:active].cpu()).all(1)
        err=(a[:active].cpu()-values[:active].cpu()).abs().amax(1)
        assert torch.isfinite(err).all()
        diff.append((int((~equal).sum()),int((equal & (err>0)).sum()),float(err[equal].max()) if equal.any() else 0))
    print(f"rows={m} k={k} masked={masked} tested={nsteps*active} id_mismatch={sum(x[0] for x in diff)} weight_mismatch={sum(x[1] for x in diff)} max={max(x[2] for x in diff):.8g}",flush=True)
    if not masked:
        print("event_us",m,k,measure(fused),measure(normal),flush=True)

for m in (128,2,16,512,1):
    run(m,nsteps=64 if m==128 else 12)
run(128,masked=True)
run(128,32)
