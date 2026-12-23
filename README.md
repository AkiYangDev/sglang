# DeepSeek-V4.1 host transport checks for [SGLang #60711](https://github.com/sgl-project/sglang/pull/60711)

These results are for [713ae8080a](https://github.com/sgl-project/sglang/commit/713ae8080a70799d4451d9dfd55341d958195178). Only the combined regression includes #59860. All checks ran in a Linux CPU container. The route probe sets the device configuration without running CUDA or NPU kernels.

| Capture | Raw output | What it checks |
| --- | --- | --- |
| [Live route check](live.png) | [routes.log](routes.log) | The terminal launcher runs [test_routes.py](test_routes.py). Each tensor remains alive through the link count check. |
| [Standalone](tests.png) | [Regression](fine-transport.log), [two processes](fine-process.log) | CPU suite and independent receiver |
| [Combined](both.png) | [Regression](fine-both.log) | Additional coverage with #59860 at 93c3bbaabc |
| [Handoff](bench.png) | [Measurements](fine-bench.log) | One patch tensor, one or four sequential dispatches |
| [Unstaged path](probe.png) | [Empty registry](empty-registry.log), [one held source](host-controls.log) | Plain CPU tensors on the parent and PR methods |
| [Local experiment](config.png) | [Measurements](cuda-host-ab.log) | Explicitly overriding the staging decision in a CPU-only CUDA configuration |

The live check streams the test output to a terminal. The other captures show the original log files printed with `type`. The four earlier logs were checked against the Linux originals by SHA-256. The scripts here are test harnesses, separate from the PR code.

## Reproduce

From a Linux SGLang development environment at the PR revision, save the Python files from this directory together outside the checkout. Set `PROBES` to that directory and `TOKENIZER_JSON` to the Flash-1214 tokenizer.json path. Run the commands from the SGLang repository root. Use a 4 GiB shared-memory mount and two PyTorch threads for the timing comparisons.

```bash
export OMP_NUM_THREADS=2
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python3 -m pytest -q -s "$PROBES/test_routes.py"
python3 -m pytest -q -s "$PROBES/fine_bench.py"
python3 -m pytest -q -s "$PROBES/fine_process.py"
python3 "$PROBES/extract_parent.py"
python3 -m pytest -q -s "$PROBES/test_plain.py"
python3 -m pytest -q -s "$PROBES/controls.py"
python3 -m pytest -q -s "$PROBES/cuda_host_ab.py"
```

The controls alternate only the POSIX creation method in one process, using the parent method extracted from git. They time pointer construction plus cleanup. The empty-registry test keeps 60 paired blocks after four warmups. The one-source test keeps 28. Each block measures 500 small sends or 30 image-sized sends per arm.

The experimental JPEG comparison alternates the actual processor setting and a forced staging decision, with the same processor, JPEG data URL, PIL backend and disabled preprocessing cache. It includes image processing, identity finalization and wrapping. It excludes IPC delivery, receiver work, device transfer, inference and HTTP. All pairs are checked for equal output tensors outside the timed interval.
