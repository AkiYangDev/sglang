"""Exercise SGLang source functions on CPU without a server. See README for boundaries."""

import ast
import asyncio
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from PIL import Image

from colors import png
from reference import args, cfg, hf, method, root, sg, vision
from spans import examples, expand


def extract(file, names, **env):
    tree = ast.parse((root / file).read_text("utf8"))
    nodes = []
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in names
        ):
            nodes.append(node)
        if (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", None) in names
        ):
            nodes.append(node)
    assert len(nodes) == len(names)
    exec(compile(ast.Module(nodes, []), file, "exec"), env)  # noqa: S102 - pinned, hash-verified functions
    return env


normalize = extract(
    "config91.py",
    {"normalize_deepseek_v41_config", "_config_dict", "_VISION_FIELDS"},
    PretrainedConfig=type("Unused", (), {}),
)
config = NS(**normalize["normalize_deepseek_v41_config"](cfg))
proc_file = "deepseek_v41.py"
tree = ast.parse((root / proc_file).read_text("utf8"))
(cls,) = [
    c
    for c in tree.body
    if isinstance(c, ast.ClassDef) and c.name == "DeepseekV41ImageProcessor"
]
(models,) = [
    n.value.elts[0].id
    for n in cls.body
    if isinstance(n, ast.Assign) and n.targets[0].id == "models"
]
entry = extract(
    "deepseek_v4.py", {"EntryClass"}, DeepseekV4ForCausalLM=type(models, (), {})
)["EntryClass"][0]
assert entry.__name__ == models == config.architectures[0] == "DeepseekV4ForCausalLM"
# Supply a single registration, then run the actual lookup (legacy native path).
select = extract(
    "multimodal_processor.py",
    {"get_mm_processor_cls"},
    get_model=lambda: NS(model_impl="sglang"),
    get_mm=lambda: NS(enable_token_space_processor=False),
    PROCESSOR_MAPPING={entry: cls},
)["get_mm_processor_cls"]
assert select(NS(**cfg)) is None
assert select(config) is cls
print(cfg["architectures"][0], "->", models, "->", cls.name)


async def loaded(_, image_data, **kwargs):
    return NS(images=image_data)


methods = extract(
    proc_file,
    {"process_mm_data_async", "_patchify_images", "_patchify_image"},
    asyncio=asyncio,
    Modality=NS(IMAGE="image"),
    image_token_types=sg.image_token_types,
    MultimodalDataItem=NS,
    MultimodalProcessorOutput=NS,
)
im = config.image_token_id
processor = NS(
    image_token_id=im,
    _uses_artifact_cache=lambda _: False,
    validate_mm_data=lambda _: None,
    fast_load_mm_data=loaded,
    mm_tokens=None,
    _prepare_mm_items_for_transport=lambda items: items,
    cpu_patchify=sg.patchify_image,
    hf_config=config,
    preprocess_backend="cpu",
    keep_mm_features_on_device=False,
)
for name in ("_patchify_images", "_patchify_image", "process_mm_data_async"):
    setattr(processor, name, methods[name].__get__(processor))


def run(names, ids):
    images = [Image.open(io.BytesIO(png(c))) for c in names]
    return asyncio.run(processor.process_mm_data_async(images, ids, None))


assert run([], [7, 8]).input_ids == [7, 8]
try:
    run(["red"], [7, 8])
except ValueError as exc:
    assert "image placeholders" in str(exc)
    print("mismatch rejected:", exc)
else:
    raise AssertionError("missing placeholder accepted")

prompt, orders = examples()
for batch, middle in zip(orders, (185, 193), strict=True):
    tokens, items = expand(prompt, batch)
    actual = asyncio.run(processor.process_mm_data_async(batch, prompt, None))
    assert tokens == actual.input_ids
    assert len(tokens) == 379 and tokens.index(42) == middle
    for (start, end, height, width, tensor), result in zip(
        items, actual.mm_items, strict=True
    ):
        assert result.offsets == [(start, end)]
        assert result.model_specific_data == {"n_vit_h": height, "n_vit_w": width}
        assert torch.equal(result.feature, tensor)
    print("mixed shapes", [i.offsets for i in actual.mm_items], "middle", middle)

single = run(["red"], [7, im, 8])
print("single", single.mm_items[0].offsets, len(single.input_ids))
names = ["red", "lime", "blue"]
for order in (names[::-1], names):
    out = run(order, [7, im, im, im, 8])
    cursor = 1
    for name, item in zip(order, out.mm_items, strict=True):
        ref, h, w, lh, lw = hf.load_image({"data": png(name)}, args)
        assert torch.equal(item.feature, ref)
        assert item.model_specific_data == {"n_vit_h": h, "n_vit_w": w}
        length = hf.num_image_tokens(lh, lw)
        assert item.offsets == [(cursor, cursor + length - 1)]
        cursor += length
    assert out.input_ids == [7] + [im] * (cursor - 1) + [8]
    print(
        order,
        (h, w),
        (lh, lw),
        [i.offsets for i in out.mm_items],
        "PIL matches reference",
    )


@torch.inference_mode()
def visual():
    from ranges import digest
    from weights import load, weights

    torch.set_num_threads(5)
    hashes = json.loads(Path("hashes.json").read_text())
    for i in range(1, 35):
        assert digest(i) == hashes[str(i)]
    with torch.device("meta"):
        vit, align = vision.ViT(args), vision.Aligner(args)
    state = dict(weights(1))
    load(vit.patch_embed, state, "vision.patch_embed.")
    load(vit.norm, state, "vision.norm.")
    load(align, state, "aligner.")
    del state
    for i, layer in enumerate(vit.blocks):
        load(layer, dict(weights(i + 3)), f"vision.blocks.{i}.")
    encode = extract(
        "deepseek_v4.py",
        {"_encode_spans"},
        torch=torch,
        GPU_PLAN_KEY=sg.GPU_PLAN_KEY,
        PACKED_PATCHES_KEY=sg.PACKED_PATCHES_KEY,
        image_token_types=sg.image_token_types,
    )["_encode_spans"]
    model = NS(vision=vit, aligner=align, config=config, **dict(weights(2)))
    items = out.mm_items
    for item in items:
        item.n_vit_h, item.n_vit_w = h, w
        item.reconstruct = lambda _: None
    outputs = []
    align.register_forward_hook(lambda mod, inp, output: outputs.append(output))
    spans = encode(model, items)
    types = hf.image_token_types(lh, lw)
    for item, span, features in zip(items, spans, outputs, strict=True):
        image = hf.ImageInput(0, item.feature, h, w, types)
        ref_model = NS(
            **dict(weights(2)), encode_image=lambda *_, result=features: result
        )
        expected = torch.empty(1, len(types), args.dim)
        method("Transformer", "merge_image_embeddings")(ref_model, [[image]], expected)
        assert torch.equal(expected[0], span) and torch.isfinite(span).all()
    print(
        "same aligner outputs, identical assembled spans",
        len(spans),
        list(spans[0].shape),
    )
    assert not torch.equal(spans[0], spans[2])
    assert all(
        torch.equal(a, b)
        for a, b in zip(spans[::-1], encode(model, items[::-1]), strict=True)
    )
    print("reversed inputs -> reversed spans")


if "--vision" in sys.argv:
    visual()
