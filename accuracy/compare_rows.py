"""Compare two aligned floating-point matrices in .npy files, without model code."""

import argparse
from pathlib import Path

import numpy as np


def compare(reference, candidate, *, atol=0.0, rtol=0.0):
    if reference.shape != candidate.shape or reference.ndim != 2 or not reference.size:
        raise ValueError("Expected nonempty matrices with the same shape")
    if reference.dtype.kind != "f" or candidate.dtype.kind != "f":
        raise TypeError("Export floating-point values, not raw BF16 integer bits")
    if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError("Tolerances must be finite and nonnegative")
    for label, matrix in (("reference", reference), ("candidate", candidate)):
        bad = ~np.isfinite(matrix)
        if bad.any():
            i, j = np.unravel_index(bad.argmax(), matrix.shape)
            raise ValueError(f"Nonfinite {label}[{i}, {j}]")
    ref = reference.astype(np.float64, copy=False)
    delta = np.abs(candidate.astype(np.float64, copy=False) - ref)
    failed = (delta > atol + rtol * np.abs(ref)).any(axis=1)
    i, j = np.unravel_index(delta.argmax(), delta.shape)
    return dict(
        failed_rows=int(failed.sum()),
        first_failed=int(failed.argmax()) if failed.any() else None,
        max_abs=float(delta[i, j]),
        max_at=(int(i), int(j)) if delta[i, j] else None,
        mae=float(delta.mean()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", metavar="MATRIX")
    parser.add_argument("--example", action="store_true", help="run the one-row example")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args()
    if args.example and not args.files:
        x = np.eye(6, dtype=np.float32)[[3] + ([0] * 13 + [4]) * 13 + [5]]
        y = x.copy()
        y[34] = [0, 0, 1, 0, 0, 0]
    elif not args.example and len(args.files) == 2:
        x, y = (np.load(p, allow_pickle=False) for p in args.files)
    else:
        parser.error("Supply reference.npy candidate.npy or --example")
    print("shape and dtype:", x.shape, x.dtype, y.shape, y.dtype)
    print(compare(x, y, atol=args.atol, rtol=args.rtol))
