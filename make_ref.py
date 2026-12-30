"""Build the isolated 1202 MoE comparison on the same SGLang host as the PR stack."""

import io
import subprocess
import sys
import tarfile

REV = "fd5cd0a24dfc2b2a0323b6e0840e617220bb4769"
SRT = "python/sglang/srt/"
NPU = SRT + "hardware_backend/npu/"
D = NPU + "moe/deepgemm.py"
O = SRT + "layers/moe/token_dispatcher/ascend_ops.py"
G = SRT + "layers/moe/mega_gate.py"
T = NPU + "moe/topk.py"
K = "python/sglang/kernels/ops/moe/mega_gate.py"


def old(path):
    return subprocess.check_output(
        ["git", "-C", sys.argv[1], "show", REV + ":" + path]
    ).decode()


def one(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)


ref_gate = old(G)
ref_ops = old(O)
# Keep the host model, checkpoint, EP registration, shared pack and graph runner fixed.
edits = {
    K: old(K),
    NPU + "moe/deepgemm_prefill.py": old(NPU + "moe/deepgemm_prefill.py"),
    NPU + "dsv4/mxfp8_handoff.py": one(
        old(NPU + "dsv4/mxfp8_handoff.py"),
        "return envs.SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF.get() and has_mega_mhc_fp8_output()",
        "return False  # no producer outside the MoE comparison",
    ),
}
with tarfile.open("stack.tar.gz") as ar:

    def src(path):
        return ar.extractfile(path).read().decode()

    # The reference wraps NPU forwards too. Keep only its routing scope;
    # QKV index reuse belongs to the attention comparison.
    model = SRT + "models/deepseek_v4.py"
    assert "with mega_gate_forward_scope(forward_batch):" in old(model)
    entry = src(model)
    anchor = entry.index(
        "from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope"
    )
    start = entry.rindex("        if not _is_cuda:", 0, anchor)
    edits[model] = (
        entry[:start]
        + """        if not _is_cuda:
            from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope

            with mega_gate_forward_scope(forward_batch):
                return self._forward_impl(
                    input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
                )
        """
        + entry[anchor:]
    )
    g = src(G)
    prefix = g[: g.index("@contextmanager\ndef mega_gate_forward_scope")]
    scope = ref_gate[
        ref_gate.index("@contextmanager\ndef mega_gate_forward_scope") : ref_gate.index(
            "def ascend_ops_mega_moe_buffer"
        )
    ]
    run = ref_gate[ref_gate.index("def run_mega_gate(") :]
    # No synthetic load or simulated routes in any test.
    run = one(run, "envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE_ROUND_ROBIN.get()", "False")
    edits[G] = (
        prefix
        + '_ROW_MASKS_CAPTURING_ATTR = "_mega_gate_row_masks_capturing"\ndef _stream_is_capturing(): return torch.npu.is_current_stream_capturing()\n'
        + scope
        + run
    )
    t = src(T)
    edits[T] = (
        t[: t.index("    routing = mega_gate.run_mega_gate(")]
        + """    from types import SimpleNamespace
    slots = mega_gate_output(moe, hidden_states.shape[0])
    buf = SimpleNamespace(topk_idx=slots[0], topk_weights=slots[1]) if slots is not None else None
    routing = mega_gate.run_mega_gate(moe, hidden_states, input_ids, buf, forward_batch)
    if routing is None:
        return None
    if routing.in_buffer:
        return StandardTopKOutput(buf.topk_weights, buf.topk_idx,
                                  hidden_states.new_empty((0, moe.gate.weight.shape[0])))
"""
        + t[t.index("    # AscendOps consumes only") :]
    )
    o = one(
        src(O),
        "    max_rows: int = 0",
        """    max_rows: int = 0
    low_latency: bool = False
    tile_count: int = 1
    tile_barrier_group: object = None""",
    )
    rule = ref_ops[
        ref_ops.index(
            "            # The two phases share a packed weight layout"
        ) : ref_ops.index("        # Capture forces")
    ]
    o = one(
        o,
        "        is_prefill = get_is_extend_in_batch() or is_in_prefill_graph_scope()",
        "        if self.fused_experts is not None:\n"
        + rule
        + "        is_prefill = get_is_extend_in_batch() or is_in_prefill_graph_scope()",
    )
    edits[O] = one(
        o,
        "                max_rows=max_rows,",
        """                max_rows=max_rows,
                low_latency=not is_prefill,
                tile_count=(max(max_rows,1)+buffer_capacity-1)//buffer_capacity,
                tile_barrier_group=get_parallel().tp_group.cpu_group if self.fused_experts and max_rows > buffer_capacity else None,""",
    )
    d = src(D)
    d = one(
        d,
        "        self._shared_expert = moe.shared_experts",
        """        self._shared_expert = moe.shared_experts
        self.ref_scale = 1.0 if moe.routed_scaling_factor_fused_in_topk else moe.routed_scaling_factor""",
    )
    edits[D] = (
        d[
            : d.index(
                "        self._shared_expert = None\n",
                d.index("    def pack_shared_weights"),
            )
        ]
        + """        self._shared_expert = None
        from types import SimpleNamespace
        from .deepgemm_prefill import PackedSharedExpert
        (w13,s13),(w2,s2)=self.routed
        layer = SimpleNamespace(w13_weight=w13,w13_weight_scale_inv=s13,w2_weight=w2,w2_weight_scale_inv=s2,
                                _ascend_shared_weights=PackedSharedExpert(*self.shared,self.ref_scale))
        self.ref_config=SimpleNamespace(hidden_size=self.geometry["hidden"], swiglu_limit=self.swiglu_limit,layer=layer)

    def run(self, x, buffer, state, max_rows):
        from .deepgemm_prefill import run_deepgemm_mega_moe
        return run_deepgemm_mega_moe(x, self.ref_config, state, buffer)
"""
    )
    with tarfile.open("ref.tar.gz", "w:gz", compresslevel=3) as out:
        for item in ar:
            if item.name not in edits:
                out.addfile(item, ar.extractfile(item) if item.isfile() else None)
        for path, s in edits.items():
            compile(s, path, "exec")
            header = tarfile.TarInfo(path)
            b = s.encode()
            header.size = len(b)
            out.addfile(header, io.BytesIO(b))
            print(path, len(b))
