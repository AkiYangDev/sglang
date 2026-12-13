# 原生 AISBench 文本输入 · 纯 D 128K/1K

完整环境、数据准备和预热见 [issue #12](https://github.com/AkiYangDev/sglang/issues/12)。以下各组都用 CANN 9.2.0、8 卡、[c5b9a8f3](https://github.com/Ascend/sglang/commit/c5b9a8f3641f29042ac182c0427de5c7bbc9279f) 加 [草稿 PR #1574](https://github.com/Ascend/sglang/pull/1574) 的单文件改动。精度仍待验证。H 为历史原生文本对照组，使用 2 个分词进程，每卡上限 56。I、J、K 用 8 个分词进程，每卡上限分别是 56、40、44。各组只测性能，使用同一份合成文本。未加载静态专家布局，关闭 EPLB。

## 从独立源码目录启动

下载这个分支的文件并在该目录执行。预先设置 `MODEL_PATH` 为服务端模型目录，`SGLANG_REPO` 为已包含目标提交的本地 Git 仓库绝对路径。新建的工作树包含补丁，不会覆盖原目录。需要已安装好服务端依赖。

```bash
set -e
: "${MODEL_PATH:?请先设置模型路径}"
: "${SGLANG_REPO:?请先设置源码仓库路径}"
git -C "$SGLANG_REPO" worktree add --detach "$PWD/sglang-test" c5b9a8f3641f29042ac182c0427de5c7bbc9279f
git -C sglang-test apply --check "$PWD/verify.patch"
git -C sglang-test apply "$PWD/verify.patch"
echo '9a8eeb2766879542316b00a38852a7c0c58157a6a69f95364f5606997fde2ef7  sglang-test/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py' | sha256sum -c -
export MODEL_PATH SGLANG_PATH="$PWD/sglang-test/python"
bash serve-J.sh
```

复测其他组时，选择相应的 `serve-I.sh` 或 `serve-K.sh`，每次只运行一套。实测先用 I 启动，执行 448 条独立预热，随后顺序跑 I、J、K，K 在同一服务上再测一轮，记为 R，每轮客户端重新发起 3072 条。J 和 K 在同一热服务上通过 SGLang 管理接口热调 `pp_max_micro_batch_size`，各轮之前均检查 8 个 rank 的有效配置。便携脚本直接写入对应的启动参数。尚未分别冷启动这两个脚本测性能。

服务端就绪后可在同一网络命名空间执行以下只读检查。J 应得到 8 个 40，K 为 8 个 44，I 为 8 个 56。

```bash
python3 - <<'PY'
import json, urllib.request
with urllib.request.urlopen("http://127.0.0.1:30000/server_info") as r:
    s = json.load(r)
print(s["tokenizer_worker_num"], [x["pp_max_micro_batch_size"] for x in s["internal_states"]])
PY
```

## 客户端

在客户端的单独目录准备 `prefix.jsonl` 和分词器，沿用 issue 第 1、2 步。保持 `MODEL_PATH` 指向客户端可读的模型目录。将本分支的 `warm.sh`、`formal.sh` 放在该目录执行。

```bash
bash warm.sh && bash formal.sh
```

两份脚本只含原生 AISBench 命令。I、J、K 及复测 R 对应的 PNG 是正式运行期间在终端跟随原始日志并在结束时截取的统计表，TXT 是保存的原始表格。每个窗口计入全部 3072 条，吞吐为总输出 token 数除以完整窗口时长。请求的逐条延迟取自 AISBench 时间点，保留在 `results.json` 中的是复算后的统计值。客户端并发 512，服务端 `--max-running-requests 448` 固定。

`results.json` 同时记录每轮的缓存增量、DP 日志核验、服务端指标和原始命令。服务端的 `running_per_rank` 是 Decode 日志的采样统计。服务端 `aggregate_output_per_verify` 为总输出除以验证次数，仅用于排查负载变化。原生接口没有给出逐请求 AL 和严格草稿接受计数，这两项均记为 `NOT_OBSERVED`。历史固定 token ID 测试单独报告。
