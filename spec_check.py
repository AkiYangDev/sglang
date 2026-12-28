"""Check spec_walk against selected reference functions in a pinned SGLang checkout.

Run with Python 3.10+, torch, msgspec and git. Reads committed files via git show,
without checking them out or importing the full serving stack. No device kernels.
"""

import ast
import subprocess
import sys
from types import SimpleNamespace

import msgspec
import torch

from spec_walk import cases, patterns, verify

REV = "9a3e407e2148804e11591bd18730619b3adb434b"
SOURCES = {
    "kernels/ops/speculative/dflash": ["compute_dflash_correct_drafts_and_bonus"],
    "kernels/ops/speculative/dspark/dspark_accept": [
        "accept_greedy", "FinalizeAcceptLensResult", "finalize_accept_lens"
    ],
    "kernels/ops/speculative/dspark/dspark_verify_window": ["build_out_tokens"],
    "srt/managers/schedule_batch": ["_compute_chunked_req_next_prompt_token"],
    "srt/speculative/eagle_utils": ["_eagle_prefill_tail_tokens"],
    "srt/speculative/dspark_components/dspark_verify": ["candidate_request_length_bound"],
}


def reference_functions(repo):
    # Only compile the named, undecorated definitions. No top-level imports or registration.
    namespace = {"torch": torch, "msgspec": msgspec}
    for path, names in SOURCES.items():
        name = f"python/sglang/{path}.py"
        source = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", repo, "show", f"{REV}:{name}"]
        ).decode()
        nodes = [n for n in ast.parse(source).body if getattr(n, "name", None) in names]
        assert len(nodes) == len(names) and not any(n.decorator_list for n in nodes)
        snippet = "\n".join(ast.get_source_segment(source, n) for n in nodes)
        code = compile("from __future__ import annotations\n" + snippet, name, "exec")
        exec(code, namespace)
    return SimpleNamespace(**namespace)


def check_window(ref, inputs, predictions):
    consumed, output, length = verify(inputs[0], inputs[1:], predictions, 222)
    n = len(inputs)
    candidates = torch.tensor([inputs])
    # Supply the hypothetical target argmax directly. No logits or model execution.
    k, bonus, trim = ref.accept_greedy(
        candidates=candidates, target_logits=None, target_predict=torch.tensor([predictions]),
        verify_num_draft_tokens=n,
    )
    progress = ref.finalize_accept_lens(
        correct_len=k, cap_trim_lens=trim, prefix_lens=torch.tensor([222])
    )
    packed = ref.build_out_tokens(
        draft_tokens=candidates[:, 1:], correct_len=k, bonus=bonus,
        verify_num_draft_tokens=n, gamma=n - 1,
    )
    assert progress.new_seq_lens.item() == length
    assert progress.commit_lens.item() == len(output)
    assert packed[0].tolist() == list(output) + [0] * (n - len(output))
    assert candidates[0, : progress.commit_lens.item()].tolist() == list(consumed)


def check_boundaries(ref):
    for following, expected in [(24, 24), (1_000_001, 47), (None, 47)]:
        suffix = [] if following is None else [following]
        req = SimpleNamespace(extend_end=2, origin_input_ids=[3, 1_000_000] + suffix)
        tail = ref._compute_chunked_req_next_prompt_token(req, 100)
        batch = SimpleNamespace(
            reqs=[req, object()], chunked_req=req, input_ids=torch.tensor([3, 1_000_000, 12]),
            chunked_req_next_prompt_token=tail,
        )
        got = ref._eagle_prefill_tail_tokens(batch, torch.tensor([47, 48]))
        assert got.tolist() == [expected, 48]
        print("following", following, "override", tail, "tails", got.tolist())

    req = SimpleNamespace(
        sampling_params=SimpleNamespace(max_new_tokens=8),
        origin_input_ids=[1, 2], multimodal_inputs=object(),
    )
    assert ref.candidate_request_length_bound([req]) is None
    req.multimodal_inputs = None
    assert ref.candidate_request_length_bound([req]) == 10


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Run python3 spec_check.py /path/to/sglang without -O")
    ref = reference_functions(sys.argv[1])
    for _, anchor, drafts, target in cases():
        check_window(ref, (anchor, *drafts), target)
    count = 0
    for inputs, target, _ in patterns():
        check_window(ref, inputs, target)
        count += 1
    assert count == 510
    check_boundaries(ref)
    print("PASS 510 patterns, 3 examples, 3 tails and 2 length bounds")
