### Historical benchmark checkout

These are the earlier revisions used for the historical serving and GPQA results in [SGLang #63114](https://github.com/sgl-project/sglang/pull/63114).

At `32f76715`, CPU and Ascend each passed 51 tests and 8 subtests standalone. With #61681 `5569052a`, #63242 `fa0dc757` and #63113 `3e229b02`, each passed 194 tests and 37 subtests. Adding #63366 `df573ba5` gave 195 tests and 37 subtests. A single-NPU check with a stand-in provider verified direct slot aliasing, static placement and weight sums of 1 and 2.5 under the two scaling policies.

Benchmark revisions include #61681 `16ce4008`, #63113 `3e229b02`, #63114 `57193323`, #63242 `6b1335e6` and #63338 `377f00f8`. The combined `python/sglang` tree is `0e3d3f05`.

After benchmarking, #61681 advanced to `748995a4` and #63242 to `dad116d5`. With the same #63113, #63114 and Engram changes, the new five-PR runtime tree is `0f98f617`. [All 120 squash orders](https://github.com/AkiYangDev/sglang/blob/a5000cb416abfa904cc27c0afcd31ce889782b64/merge-check.log) agreed on upstream `67f19a30`. The timing and GPQA results below retain the exact earlier revisions.

CPU tests in the aarch64 container passed on both individual branches (52 AscendOps-related tests each) and on the combined tree (195 NPU unit tests and 57 shared MoE tests). These tests use CPU tensors and mocks. Separate capacity probes checked mixed serving, dedicated prefill, decode, speculative verify, role switching and the explicit MegaGate limit.

To reproduce the benchmark checkout, start from a clean working tree.

```bash
set -e
git fetch --no-tags https://github.com/sgl-project/sglang.git 377f00f81a6246832a62382b003060c2bb1d9b69 16ce400838e788da619811c983c62d983eb3269a 3e229b02d2ac6b32291627659631be16833f2284 57193323da66b40e864b08cde3dc93398282c58a 6b1335e6e2967d359ae4a1f4e60c4cfe8c9c3d47
git switch -c ascend-single-launch 16ce400838e788da619811c983c62d983eb3269a
git merge --no-edit --no-ff 3e229b02d2ac6b32291627659631be16833f2284
git merge --no-edit --no-ff 57193323da66b40e864b08cde3dc93398282c58a
git merge --no-edit --no-ff 6b1335e6e2967d359ae4a1f4e60c4cfe8c9c3d47
git cherry-pick 377f00f81a6246832a62382b003060c2bb1d9b69
test "$(git rev-parse HEAD:python/sglang)" = 0e3d3f05bb74ad760f18cfcb7dd813477fa3fc07
```

Cherry-picking the Engram fix excludes unrelated upstream changes in its newer base. Separately, applying all five changes on upstream `6d1222c9` gave the same tree for all 120 squash orders.

[CPU test output](https://github.com/AkiYangDev/sglang/blob/a5000cb416abfa904cc27c0afcd31ce889782b64/unit.log) · [EP8 operator checks](https://github.com/AkiYangDev/sglang/blob/a5000cb416abfa904cc27c0afcd31ce889782b64/operator.log)

