# Earlier processor controls

“Main” and “PR” use the default Rust processor. “+ device” sets `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1`, selecting the generic implementation on main and the NPU implementation on this PR. Keeping the default was faster for the four small single-image inputs on 910C. Device preprocessing was faster across the tested inputs on 950DT.

**Ascend 910C · P50 (ms)**

| Input | Main | PR | vLLM Ascend | Main + device | PR + device |
| --- | ---: | ---: | ---: | ---: | ---: |
| JPEG 574 × 424 | 51.70 | 27.78 | 36.93 | 49.16 | 29.48 |
| JPEG 424 × 574 | 44.91 | 28.06 | 36.86 | 48.78 | 29.50 |
| PNG 574 × 424 | 49.13 | 29.76 | 41.16 | 53.68 | 31.06 |
| JPEG 573 × 424 | 51.22 | 28.13 | 37.07 | 48.70 | 29.74 |
| Pair | 104.58 | 49.21 | 54.32 | 97.14 | 49.09 |
| Triple | 155.17 | 70.14 | 86.53 | 142.85 | 69.73 |
| Large JPEG | 268.85 | 231.37 | 280.03 | 266.26 | 225.06 |
| Large PNG | 335.45 | 253.42 | 344.63 | 330.69 | 248.87 |
| Large pair | 432.78 | 339.36 | 395.56 | 398.97 | 334.92 |
| Mixed triple | 556.92 | 455.20 | 511.39 | 518.58 | 448.21 |

**Ascend 950DT · P50 (ms)**

| Input | Main | PR | vLLM Ascend | Main + device | PR + device |
| --- | ---: | ---: | ---: | ---: | ---: |
| JPEG 574 × 424 | 61.21 | 25.48 | 35.66 | 57.94 | 20.52 |
| JPEG 424 × 574 | 62.57 | 25.55 | 35.76 | 63.23 | 20.61 |
| PNG 574 × 424 | 67.64 | 27.49 | 41.59 | 66.61 | 22.18 |
| JPEG 573 × 424 | 63.99 | 25.39 | 37.69 | 61.52 | 20.57 |
| Pair | 116.84 | 34.39 | 53.36 | 104.43 | 30.75 |
| Triple | 186.49 | 38.41 | 73.56 | 156.63 | 33.93 |
| Large JPEG | 140.61 | 98.95 | 173.05 | 127.98 | 91.08 |
| Large PNG | 207.66 | 126.29 | 242.78 | 203.92 | 114.95 |
| Large pair | 218.02 | 141.60 | 231.45 | 212.15 | 129.79 |
| Mixed triple | 307.21 | 188.84 | 287.80 | 297.76 | 174.64 |

The pair is a landscape cat and a portrait dog. The triple repeats the cat after the pair. Large is 2400 × 1700. The large pair adds a 1050 × 1050 JPEG. The mixed triple uses the large JPEG, the dog and a 1792 × 896 JPEG.

- **Measurement.** One logical device, one request at a time, identical image bytes and checkpoint weights within each platform. Each configuration ran separately with eight warmups and 20 unprofiled calls per case. All 2,000 timed calls completed. The SGLang processor cache was disabled. I called `process_mm_data_async` and `get_image_feature` in process. vLLM used `ImageMediaIO` with four decode threads for multiple images, `DeepseekV4VLProcessor` and `_process_image_input`.
- **Versions.** CANN 9.3.0 B116 on 910C and 9.3.0.P250 B221 on 950DT. I used the [vLLM Ascend vision files](https://github.com/vllm-project/vllm-ascend/tree/03ae2adf189356c33e21775b21f67ad6053097af/vllm_ascend/models/deepseek_v41) and [shared vLLM vision sources](https://github.com/vllm-project/vllm/tree/0e94d321cae600b177156c72d74fcf8dc887780a/vllm/models/deepseek_v41/common) over installed vLLM 0.34.0 environments. These were source overlays with existing kernels. SGLang used torch_npu 2.15.0.dev20261120 on 910C and 2.13.0.post1+dev20261216 on 950DT. vLLM used 2.13.0.post1 on both.
- **Output checks.** Row counts matched for every image. Both PR configurations matched main with default Rust preprocessing element for element on all 20 device/input combinations. The generic device preprocessing on main and vLLM Ascend produced numerical differences. This comparison does not measure answer accuracy.
