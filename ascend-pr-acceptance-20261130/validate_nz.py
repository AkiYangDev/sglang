import ast
import hashlib
import itertools
import json
from pathlib import Path

import torch
import torch_npu


ROOT = Path(__file__).resolve().parent
CASE = json.loads((ROOT / "manifest.json").read_text())["47659"]
DCP_SOURCE = ROOT / "dcp-layout.py"
DEVICE = "npu:0"


def load(file, expected_sha):
    source = file.read_bytes()
    assert hashlib.sha256(source).hexdigest() == expected_sha, file
    syntax = ast.parse(source)
    helper = next(n for n in syntax.body if getattr(n, "name", None) == "_mla_fia_nz_scatter_indices")
    dcp = ast.parse(DCP_SOURCE.read_bytes())
    dcp_functions = [n for n in dcp.body if getattr(n, "name", None) in {"localize_dcp_indices", "dcp_local_row"}]
    pool = next(n for n in syntax.body if getattr(n, "name", None) == "NPUMLATokenToKVPool")
    methods = {
        "_copy_indices_for_buffer", "physical_page_size", "_kv_local_offset", "_set_fia_nz_kv_buffer",
        "_uses_fia_nz_cpu_offload", "_cpu_offload_kv_rows", "_get_kv_cache_layer_buffers",
        "_get_kv_cache_cpu_copy", "_load_kv_cache_cpu_copy", "_get_index_cache_layer_buffers",
        "_get_index_cache_cpu_copy", "_load_index_cache_cpu_copy", "get_cpu_copy", "load_cpu_copy",
    }
    pool.bases = []
    pool.body = [n for n in pool.body if getattr(n, "name", None) in methods]
    namespace = {"torch": torch, "torch_npu": torch_npu}
    exec(compile(ast.Module(body=[helper, *dcp_functions, pool], type_ignores=[]), str(file), "exec"), namespace)
    return namespace[pool.name]


def local_slots(ids, dcp_size, rank, page_size):
    slots = []
    for token in ids.tolist():
        page, offset = divmod(token, page_size)
        if page % dcp_size == rank:
            slots.append((page // dcp_size) * page_size + offset)
    return slots


def nz_rows(buf):
    pages, slots, _, dim = buf.shape
    tile = 32 // buf.element_size()
    return buf.view(pages, dim // tile, slots, tile)


def fixture(pool_type, dtype, layout, owner, index_kpool, tokens):
    pool = pool_type()
    pool.page_size, pool.start_layer, pool.layer_num = 16, 5, 2
    pool.index_kpool, pool.cpu_offloading_chunk_size = index_kpool, 17
    pool.dcp_size, pool.dcp_rank = (2, 1) if owner == "dcp" else (1, 0)
    pool.is_draft_worker = owner == "draft"
    pool.kv_lora_rank, pool.qk_rope_head_dim = 128, 64
    pool.use_fia_nz = layout != "ND"
    pool.use_combined_kv_buffer = layout == "combined"
    pool.dsa_kv_cache_store_c8 = layout == "packed C8"
    pool.kpool_use_compress = False

    rng = torch.Generator().manual_seed(47659)
    def buffer(dim, storage_dtype=dtype):
        return torch.randint(1, 120, (48, pool.physical_page_size, 1, dim), generator=rng).to(storage_dtype).to(DEVICE)

    if pool.use_combined_kv_buffer:
        joint = [buffer(192) for _ in range(2)]
        pool.k_buffer = [x[..., :128] for x in joint]
        pool.v_buffer = [x[..., 128:] for x in joint]
    else:
        pool.k_buffer = [buffer(192 if pool.dsa_kv_cache_store_c8 else 128, torch.uint8 if pool.dsa_kv_cache_store_c8 else dtype) for _ in range(2)]
        pool.v_buffer = [buffer(0 if pool.dsa_kv_cache_store_c8 else 64) for _ in range(2)]
    pool.indexer_layer_id_to_slot = {pool.start_layer + 1: 0}
    pool.index_k_buffer = [buffer(32, torch.uint8)]
    pool.index_k_scale_buffer = [buffer(1, torch.float32)]

    src = torch.arange(19, 19 + tokens, dtype=torch.int64)
    dst = src + 128
    exact_nz = layout == "FIA-NZ"
    entries = []
    for buf in pool.k_buffer + pool.v_buffer:
        raw = buf.cpu()
        expected = raw.clone()
        local_src = src.tolist() if pool.is_draft_worker else local_slots(src, pool.dcp_size, pool.dcp_rank, pool.page_size)
        local_dst = dst.tolist() if pool.is_draft_worker else local_slots(dst, pool.dcp_size, pool.dcp_rank, pool.page_size)
        for s, d in zip(local_src, local_dst, strict=True):
            sp, ss = divmod(s, pool.physical_page_size)
            dp, ds = divmod(d, pool.physical_page_size)
            if exact_nz:
                nz_rows(expected)[dp, :, ds] = nz_rows(raw)[sp, :, ss]
            else:
                expected[dp, ds] = raw[sp, ss]
        entries.append((buf, expected))

    for buf in pool.index_k_buffer + pool.index_k_scale_buffer:
        raw = buf.cpu()
        expected = raw.clone()
        si = torch.unique_consecutive(src // index_kpool)
        di = torch.unique_consecutive(dst // index_kpool)
        expected.flatten(0, 1)[di] = raw.flatten(0, 1)[si]
        entries.append((buf, expected))

    snapshot = pool.get_cpu_copy(src.to(DEVICE))
    pool.load_cpu_copy(snapshot, dst.to(DEVICE))
    torch.npu.synchronize()
    return sum(int(torch.count_nonzero(buf.cpu() != want)) for buf, want in entries)


def check_writer(pool_type, dtype, index_kpool):
    pool = pool_type()
    pool.page_size, pool.start_layer, pool.index_kpool = 16, 5, index_kpool
    pool.kv_lora_rank, pool.qk_rope_head_dim = 128, 64
    pool.k_buffer = [torch.zeros((6, pool.physical_page_size, 1, 128), dtype=dtype, device=DEVICE)]
    pool.v_buffer = [torch.zeros((6, pool.physical_page_size, 1, 64), dtype=dtype, device=DEVICE)]
    ids = torch.tensor([1, pool.physical_page_size - 1, pool.physical_page_size + 1])
    values = [(torch.arange(3 * width).reshape(3, 1, width) % 83 + 1).to(dtype) for width in (128, 64)]
    pool._set_fia_nz_kv_buffer(5, ids.to(DEVICE), *(x.to(DEVICE) for x in values))
    for buf, val in zip(pool.k_buffer + pool.v_buffer, values, strict=True):
        expected = torch.zeros(buf.shape, dtype=dtype)
        view = nz_rows(expected)
        for row, token in enumerate(ids.tolist()):
            page, slot = divmod(token, pool.physical_page_size)
            view[page, :, slot] = val[row].reshape_as(view[page, :, slot])
        assert torch.equal(buf.cpu(), expected), (dtype, index_kpool)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    before = load(ROOT / "47659-base.py", CASE["base_sha256"])
    after = load(ROOT / "47659-pr.py", CASE["pr_sha256"])
    for dtype, index_kpool in itertools.product((torch.bfloat16, torch.int8), (1, 2)):
        check_writer(after, dtype, index_kpool)
    matrices = itertools.product((torch.bfloat16, torch.int8), ("FIA-NZ", "ND", "packed C8", "combined"), ("local", "dcp", "draft"), (1, 2), (0, 5, 19, 65))
    rows = []
    for dtype, layout, owner, index_kpool, tokens in matrices:
        differences = [fixture(pool, dtype, layout, owner, index_kpool, tokens) for pool in (before, after)]
        rows.append(dict(dtype=str(dtype), layout=layout, owner=owner, index_kpool=index_kpool, tokens=tokens, mismatches=differences))
    result = dict(commit=CASE["head"], base=CASE["base"], source_sha256=CASE["pr_sha256"], device=torch.npu.get_device_name(0), torch=torch.__version__, torch_npu=torch_npu.__version__, cases=len(rows), before_failures=sum(x["mismatches"][0] > 0 for x in rows), after_failures=sum(x["mismatches"][1] > 0 for x in rows), physical_writer_cases=4, rows=rows)
    (ROOT / "result-47659.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)
    assert result["before_failures"] > 0 and result["after_failures"] == 0

