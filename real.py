"""Run the released vision weights layer by layer on CPU, up through span assembly."""
import json
import io
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from ranges import cache, digest
from trace41 import args, hf, method, sg, vision


def weights(i):
    meta = json.loads((cache / f"{i}.json").read_text())
    data = bytearray((cache / f"{i}.bf16").read_bytes())
    for name, spec in meta.items():
        a,b = spec["data_offsets"]
        yield name, torch.frombuffer(data, dtype=torch.bfloat16, offset=a, count=(b-a)//2).view(spec["shape"]).float()


def load(mod, state, prefix):
    mod.load_state_dict({k.removeprefix(prefix):v for k,v in state.items() if k.startswith(prefix)}, assign=True)
    return mod.eval()


records = {}
def diff(label, xs):
    a, b = xs
    delta = (a - b).flatten(1)
    rms = delta.square().mean(-1).sqrt()
    records[label] = dict(shape=list(a.shape), changed=int((delta != 0).any(1).sum()),
                          over_1e_6=int((rms > 1e-6).sum()), first=rms[0].item(),
                          last=rms[-1].item(), maximum=rms.max().item(), rms=rms.tolist())
    print(label, records[label]["changed"], records[label]["over_1e_6"], rms[0].item(), rms[-1].item(), flush=True)


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    hashes = json.loads(Path("hashes.json").read_text())
    for i in range(1,35):
        assert digest(i) == hashes[str(i)]
    patches = []
    for altered in (False, True):
        image = Image.new("RGB", (640,320), "red")
        if altered:
            image.paste("blue", (0,0,6,6))
        data = io.BytesIO()
        image.save(data, format="PNG")
        x, a, b, m, n = hf.load_image({"data":data.getvalue()}, args)
        assert torch.equal(sg.patchify_image(image,args)[0], x)
        patches.append(x.float())
    assert [a,b,m,n] == [28,55,10,19]
    diff("patches", patches)
    assert records["patches"]["changed"] == 1
    with torch.device("meta"):
        vit, align = vision.ViT(args), vision.Aligner(args)
    state = dict(weights(1))
    load(vit.patch_embed, state, "vision.patch_embed.")
    load(vit.norm, state, "vision.norm.")
    load(align, state, "aligner.")
    del state
    xs = [vit.patch_embed(z) for z in patches]
    diff("embed", xs)
    cos, sin = vision.get_vision_cos_sin(a, b, vit.rope_dim, vit.rope_theta)
    for i, block in enumerate(vit.blocks):
        load(block, dict(weights(i+3)), f"vision.blocks.{i}.")
        if i == 0:
            after_attn = [z + block.attn(block.norm1(z), cos, sin) for z in xs]
            diff("attention_1", after_attn)
            control = xs[0] + block.attn(block.norm1(xs[0]), cos, sin)
            assert torch.equal(control,after_attn[0])
        xs = [block(z, cos, sin) for z in xs]
        diff(f"block_{i+1}", xs)
        block.to("meta")
    xs = [vit.norm(z) for z in xs]
    diff("norm", xs)
    ys = [align(z,a,b) for z in xs]
    diff("aligner", ys)
    types = hf.image_token_types(m,n)
    spans = []
    for z, feat in zip(patches, ys):
        ref = SimpleNamespace(**dict(weights(2)), encode_image=lambda *unused: feat)
        h = torch.zeros(1, len(types), args.dim)
        method("Transformer","merge_image_embeddings")(ref,[[hf.ImageInput(0,z,a,b,types)]],h)
        spans.append(h[0])
    diff("span",spans)
    assert torch.equal(spans[0][types != hf.IMAGE],spans[1][types != hf.IMAGE])
    assert torch.equal(spans[0][types == hf.IMAGE],ys[0])
    Path("vision.json").write_text(json.dumps(dict(torch=str(torch.__version__), dtype="FP32", records=records)))


if __name__ == "__main__":
    run()

