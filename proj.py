import torch

def projection(shape, shared):
    n,k=shape[-2:]
    scales=torch.full((*shape[:-1], k//32), 127, dtype=torch.uint8, device='npu')
    if shared:
        w=torch.zeros(shape, dtype=torch.uint8, device='npu')
        if k==5120:
            w[35,3]=w[2304+35,36]=0x38
            scales[35,0],scales[2304+35,1]=128,126
        else:
            w[:,35]=0x38
            scales[:,1]=125
        w=w.view(torch.float8_e4m3fn)
    else:
        w=torch.zeros((*shape[:-1],k//2), dtype=torch.uint8,device='npu')
        if k==5120:
            w[:,33,0]=0x20
            w[:,2304+33,17]=0x02
            scales[:,33,0],scales[:,2304+33,1]=126,128
        else:
            scales[:,:,1]=126
    return w,scales.view(torch.int16)
