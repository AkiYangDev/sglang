import ast
from pathlib import Path
import subprocess
import textwrap

parent = "511e5c9f809ae66c0ee70c7860cf203526b2f9f8"
module = "python/sglang/srt/managers/mm_utils.py"
src = subprocess.check_output(["git", "show", f"{parent}:{module}"]).decode()
cls = next(n for n in ast.parse(src).body
           if isinstance(n, ast.ClassDef) and n.name == "ShmPointerMMData")
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
              and n.name == "_create_posix_segment")
lines = src.splitlines(keepends=True)[method.lineno - 1:method.end_lineno]
Path(__file__).with_name("baseline.py").write_bytes(textwrap.dedent("".join(lines)).encode())
