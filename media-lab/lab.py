"""CPU exercises against selected SGLang f85f186 definitions. No model weights."""
import hashlib
import logging
import os
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace as Obj
from zipfile import ZipFile

import numpy as np
import torch

logger = logging.getLogger("lab")
source = Path(__file__).with_name("sglang-source.zip")
digest = "02eb30cb6176f30b281a40be7dd7159d3768524fbd9f2054e7bc9eecfe624b92"
if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
    raise ValueError("Use the matching git archive")


def use(name, first=1, last=None):
    """Load only the quoted definitions, without importing a server."""
    with ZipFile(source) as z:
        path, = [p for p in z.namelist() if p.endswith("/" + name + ".py")]
        lines = z.read(path).decode().splitlines()[first-1:last]
    code = textwrap.dedent("\n".join(lines))
    if first > 1:
        code = "from __future__ import annotations\n" + code
    exec(compile(code, path, "exec"), globals())


def positions():
    use("mrope_rope_index")
    use("forward_batch_info", 1747, 1769)
    start, image, end = 151652, 151655, 151653

    def compare(shapes, *, prefix=1, between=1, suffix=1):
        ids = [10] * prefix
        grids, spans = [], []
        for i, (h, w) in enumerate(shapes):
            ids.append(start)
            spans.append((len(ids), len(ids) + h*w))
            grids.append([1, 2*h, 2*w])
            ids += [image]*(h*w) + [end]
            ids += [11] * (between if i + 1 < len(shapes) else suffix)
        direct, delta = get_image_mrope_positions(
            len(ids), spans, grids, 2, torch.long, torch.device("cpu")
        )
        ref, shift = get_rope_index(
            2, image, 151656, start, "qwen3_vl", input_ids=torch.tensor([ids]),
            image_grid_thw=torch.tensor(grids)
        )
        assert torch.equal(ref, direct) and torch.equal(delta, shift)
        mm = Obj(mrope_positions=direct[:, 0], mrope_position_delta=delta,
                 mrope_position_delta_repeated_cache=None)
        steps = [_expand_mrope_from_input(mm, len(ids)+i) for i in (1, 2)]
        assert all((step == ref.max()+i).all() for i, step in enumerate(steps, 1))
        print(shapes, "length", len(ids), "delta", delta.item(),
              "next", [x[0, 0].item() for x in steps])
        return direct[:, 0]

    a = compare([(2, 3)])
    for label, axis in zip("THW", a):
        print(label, *axis.tolist())
    b = compare([(3, 2)])
    print("same offset, different positions:", (a != b).any().item())
    compare([(1, 6)])
    compare([(2, 3), (3, 2)])
    # The two-image prompt in issue 68.
    full = compare([(16, 16), (8, 32)], prefix=4, between=3, suffix=21)
    assert full.shape == (3, 544) and full.max().item() == 79
    assert full[:, 266].tolist() == [26, 26, 26]
    bad = get_image_mrope_positions(10, [(2, 7)], [[1, 4, 6]], 2,
                                    torch.long, torch.device("cpu"))
    assert bad is None
    print("short span: fallback, all five valid cases match the general path")


class VideoDecoderWrapper:
    """Constant-rate test source. A white lamp stays on for three frames."""
    avg_fps = 24

    def __init__(self, onset=55):
        self.onset = onset

    def __len__(self):
        return 120

    def get_frames_as_tensor(self, indices):
        frames = torch.zeros(len(indices), 448, 448, 3, dtype=torch.uint8)
        for j, index in enumerate(indices):
            if self.onset <= index < self.onset + 3:
                frames[j, 96:160, 96:160] = 255
        return frames


def _resize_frames(frames, size, *args, **kwargs):
    assert list(frames.shape[-2:]) == size == [448, 448]
    return frames


def video(path):
    from tokenizers import Tokenizer
    expected = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError("Use Qwen3-VL-8B-Instruct tokenizer at revision 0c351dd")
    tokenizer = Tokenizer.from_file(str(path))
    use("vision_geometry")
    use("modality")
    global MAX_PIXELS, InterpolationMode
    MAX_PIXELS = 16384 * 28**2
    InterpolationMode = Obj(BILINEAR=None)
    use("qwen_vl_media_processing", 30, 31)
    use("qwen_vl_media_processing", 33, 43)
    use("qwen_vl_media_processing", 92, 200)
    use("qwen_vl_media_processing", 249, 329)
    use("preprocessor", 977, 989)
    use("qwen_vl", 413, 502)
    use("mrope_rope_index")
    start, video_id, end = 151652, 151656, 151653
    for fps in (2, 4):
        frames, meta = preprocess_video_sync(VideoDecoderWrapper(), video_config={"fps": fps})
        idx = meta["frames_indices"].tolist()
        lit = [i for i, f in zip(idx, frames) if f[0, 100, 100].item()]
        assert lit == ([] if fps == 2 else [56])
        shifted, info = preprocess_video_sync(VideoDecoderWrapper(52), video_config={"fps": fps})
        assert info["frames_indices"].tolist() == idx
        earlier = [i for i, f in zip(idx, shifted) if f[0, 100, 100].item()]
        assert earlier == ([52] if fps == 2 else [])
        ts = _calculate_timestamps(None, idx.copy(), meta["fps"], 2)
        stamps = []

        def encode(text, **kwargs):
            values = tokenizer.encode(text, **kwargs).ids
            stamps.append((text, len(values)))
            return values

        dummy = Obj(VIDEO_TOKEN_ID=video_id, vision_start_token_id=start,
                    vision_end_token_id=end, spatial_merge_size=2,
                    _processor=Obj(tokenizer=Obj(encode=encode)))
        grid = torch.tensor([[len(idx)//2, 28, 28]])
        ids, offsets, mods = build_input_ids_with_timestamps(
            dummy, [10, start, video_id, end, 11], None, None, grid, [ts]
        )
        assert len(ts) == len(mods) == len(offsets)
        assert all(ids[l:r+1] == [video_id]*196 for l, r in offsets)
        assert ids.count(video_id) == len(ts)*196
        pos, _ = get_rope_index(2, 151655, video_id, start, "qwen3_vl",
                                input_ids=torch.tensor([ids]), video_grid_thw=grid)
        assert pos.shape[-1] == len(ids)
        print("fps", fps, "indices", idx, "lit", lit)
        print("lit if shifted to 52-54", earlier)
        print("tags", " ".join(t[0].split()[0][1:] for t in stamps))
        print("visual", ids.count(video_id), "timestamp tokens", sum(n for _, n in stamps),
              "total", len(ids), "first span", offsets[0])
        if lit:
            j = idx.index(lit[0])//2
            print("lamp pair", idx[2*j:2*j+2], "tag", stamps[j][0], "span", offsets[j])
    print("short clip: 24 frames at 24 fps, target 2 ->", smart_nframes({"fps": 2}, 24, 24))

def audio():
    from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor
    use("modality")
    use("preprocessor", 868, 886)
    use("qwen_audio", 53, 114)
    use("qwen2_audio", 104, 118)
    use("base_processor", 638, 703)
    global MultimodalDataItem, MultimodalProcessorOutput
    MultimodalDataItem = MultimodalProcessorOutput = Obj
    extractor = WhisperFeatureExtractor(feature_size=128, return_attention_mask=True)
    demo = Obj(model_type="qwen2_audio", audio_token_id=101, audio_start_id=100,
               audio_end_id=102, _processor=Obj(feature_extractor=extractor))
    demo.build_input_ids = lambda *a, **kw: build_input_ids(demo, *a, **kw)
    # Test signals. The 31 s clip has a tone only after 30 s.
    def tone(n):
        return np.sin(2*np.pi*440*np.arange(n)/16000).astype(np.float32)

    waves = [tone(16000), tone(16480), np.zeros(480000, np.float32)]
    waves.append(np.concatenate([waves[-1], tone(16000)]))
    _warn_if_audio_exceeds_window(demo, waves)
    options = dict(sampling_rate=16000, truncation=True, padding="max_length", return_tensors="pt")
    implicit = extractor(waves[:1], **options)
    batch = extractor(waves, return_attention_mask=True, **options)
    print("mask width: implicit", implicit.attention_mask.size(-1),
          "explicit", batch.attention_mask.size(-1))
    mel = batch.input_features
    raw = batch.attention_mask.sum(-1)
    lengths = _get_feat_extract_output_lengths(demo, raw)
    print("mel", list(mel.shape), "valid", raw.tolist(), "rows", lengths.tolist())
    assert torch.equal(mel[2], mel[3])
    print("same mel for silence and silence + late tone:", torch.equal(mel[2], mel[3]))
    assert lengths.tolist() == [25, 26, 750, 750]

    class Markers:
        dtype = torch.float32

        def __call__(self, data):
            rows = torch.arange(1, len(data)+1).view(-1, 1, 1).expand(-1, 750, 1)
            return Obj(last_hidden_state=rows)

    tower = Obj(audio_tower=Markers(), multi_modal_projector=lambda x: x)
    packed = get_audio_feature(tower, [Obj(feature=mel[:2], audio_feature_lens=lengths[:2])])
    prompt = [10, 100, 101, 102, 11, 100, 101, 102, 12]
    for name, input_lens in [("raw", raw[:2]), ("twice", lengths[:2])]:
        output = get_mm_data(demo, prompt, {Modality.AUDIO: packed},
                             audio_feature_lens=input_lens)
        items = output.mm_items
        spans = [x.offsets[0] for x in items]
        markers = [x.precomputed_embeddings[0, 0].item() for x in items]
        print(name, "spans", spans, "markers", markers, "input", len(output.input_ids))
        if name == "raw":
            assert spans == [(2, 26), (30, 55)] and markers == [1, 2]
        else:
            assert markers == [1, 1]
    edge = extractor([tone(160*n) for n in range(100, 105)],
                     return_attention_mask=True, **options)
    counts = edge.attention_mask.sum(-1)
    rows = _get_feat_extract_output_lengths(demo, counts)
    assert rows.tolist() == [25, 25, 25, 26, 26]
    print("boundary", counts.tolist(), "rows", rows.tolist())
    demo.model_type = "qwen3_asr"
    print("qwen3_asr rows for 100 frames:", _get_feat_extract_output_lengths(demo, raw[:1]).item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    logging.basicConfig(stream=sys.stdout, format="%(levelname)s %(message)s")
    if sys.argv[1] == "positions":
        positions()
    elif sys.argv[1] == "video":
        video(sys.argv[2])
    elif sys.argv[1] == "audio":
        audio()
    else:
        raise SystemExit("Use positions, video tokenizer.json, or audio")
