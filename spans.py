"""Minimal image-placeholder expansion for a single pretokenized 1214 prompt."""

from PIL import Image

from reference import args, cfg, sg


def expand(ids, images):
    image_id = cfg["image_token_id"]
    if ids.count(image_id) != len(images):
        raise ValueError("Expected one placeholder per image")
    pending = iter(images)
    tokens, items = [], []
    for token in ids:
        if token != image_id:
            tokens.append(token)
            continue
        patches, h, w, rows, cols = sg.patchify_image(next(pending), args)
        count = rows * (cols + 1) + 2
        start = len(tokens)
        tokens.extend([image_id] * count)
        items.append((start, len(tokens) - 1, h, w, patches))
    return tokens, items


def examples():
    image_id = cfg["image_token_id"]
    prompt = [7, image_id, 42, image_id, 8]
    red = Image.new("RGB", (384, 384), "red")
    blue = Image.new("RGB", (756, 420), "blue")
    return prompt, ([red, blue], [blue, red])


if __name__ == "__main__":
    ids, orders = examples()
    for batch in orders:
        tokens, items = expand(ids, batch)
        print("images", [img.size for img in batch])
        for start, end, h, w, patches in items:
            print("span", start, end, "grid", h, w, "shape", list(patches.shape))
        print("middle", tokens.index(42), "total", len(tokens))
