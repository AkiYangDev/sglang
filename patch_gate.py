"""Private JIT experiment. Apply only in an unpacked wheel inside the test container."""

from pathlib import Path
from hashlib import sha256
import sys

header = Path(sys.argv[1]) / "deep_gemm/include/deep_gemm/simd/mega_gate.hpp"
assert (
    sha256(header.read_bytes()).hexdigest()
    == "3875e7bc11f47e07ee8e4fa21f6a566a84201920bc61c84ce302eec37cd03064"
)
anchor = "            asc_sub(invalid, value, value, mask);"
source = header.read_text()
assert source.count(anchor) == 1
header.write_text(
    source.replace(
        anchor,
        """            // Match a BF16 router projection, then compute scores in FP32.
            vector_bfloat16_t rounded;
            asc_float2bfloat16_rn(rounded, value, mask, ASC_POSITION_EVEN);
            asc_bfloat162float(value, rounded, mask, ASC_POSITION_EVEN);
"""
        + anchor,
    ), newline="\n"
)
print(
    "gate score BF16 experimental", sha256(header.read_bytes()).hexdigest(), flush=True
)
