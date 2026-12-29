"""Experiment for the four-rank 1214 checkpoint. Run once on a fresh test copy."""
from pathlib import Path

loader = Path("python/sglang/srt/model_loader/loader.py")
source = loader.read_text()
start = source.index("    def postprocess_weights(model, target_device):")
anchor = "        for module, quant_method in _modules_with_quant_method(model):"
pos = source.index(anchor, start)
end = source.index("        finalize_gfx115_weight_padding(model)", pos)
before = """        # Free the dense tables and the vision tower while packing the MoE experts.
        tables = (model.model.embed_tokens.weight, model.lm_head.weight,
                  *model.vision.parameters(), *model.aligner.parameters())
        device = tables[0].device
        assert device.type == "npu" and tables[0] is not tables[1]
        host = [table.detach().cpu() for table in tables]
        for table, copy in zip(tables, host):
            table.data = copy
        torch.npu.empty_cache()
        print("Staged tables MiB", sum(t.nbytes for t in host) / 2**20, flush=True)
"""
after = """        torch.npu.empty_cache()
        for table in tables:
            table.data = table.data.to(device)
        print("Restored tables", torch.npu.mem_get_info(), flush=True)
"""
loader.write_text(source[:pos] + before + source[pos:end] + after + source[end:])
