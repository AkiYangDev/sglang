"""Sample only the rank 0 thread after model startup. No locals or arguments."""

from pathlib import Path

p = Path("python/sglang/srt/model_executor/model_runner.py")
src = p.read_text()
marker = "            _free, _total = _npu.mem_get_info()"
sample = """
            if _npu.current_device() == 0 and self._mem_seq == 1:
                import os as _os
                import sys
                import threading
                def observe(tid, tag):
                    with open(f"/out/{tag}.frames", "w", buffering=1) as out:
                        for _ in range(3600):
                            _clock.sleep(0.10)
                            frame = sys._current_frames().get(tid)
                            stack = []
                            while frame is not None and len(stack) < 32:
                                code = frame.f_code
                                stack.append(f"{_os.path.basename(code.co_filename)}:{frame.f_lineno}:{code.co_name}")
                                frame = frame.f_back
                            print(f"{_clock.time():.5f}", *stack, file=out)
                threading.Thread(target=observe, args=(threading.get_ident(),_os.environ["TAG"]), daemon=True).start()
"""
assert src.count(marker) == 1
p.write_text(src.replace(marker, marker + sample))
