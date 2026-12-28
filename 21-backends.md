# SGLang 多模态模型的 GPU 与 NPU 后端设计对比

把 SGLang 里的 DeepSeek V4.1 从 GPU 搬到 NPU，图片该切成多少块、每张图在对话里占多长，都可以沿用原来的代码。连一张图分两轮处理，第二轮该从哪里接着读，SGLang 也已经算好了。

真正需要后端动手的地方，有时小到只是一张表按行存还是按列存。先看两条实际请求。

一张是横着的红图，640 × 320。另一张是竖着的蓝图，320 × 640。让 DeepSeek V4.1 按顺序报出颜色，再把两张图交换一下。H20、Ascend 910C 和 950DT 上的这两条记录都一样。

| 图片顺序 | 图像位置 | 总输入 | 回答 |
| --- | ---: | ---: | --- |
| 红、蓝 | 413 | 439 | `RED,BLUE` |
| 蓝、红 | 413 | 439 | `BLUE,RED` |

要是用了两张一样大的横图，即使程序偷了个懒，按总长度平分，也恰好能把它们分开。这次红图占 202 个位置，蓝图占 211 个。只看日志里的 413，连第二张图从哪儿开始都看不出来。

![红图在前时，第二张图从第 203 个图像位置开始。蓝图在前时，第二张图从第 212 个开始。](plates/gpu-pair.png)

图里把文字拿掉了，只数图片占的位置。实际送给语言模型的 439 个位置中，还有 26 个来自提问和对话模板。

**图片占几个位置、按什么顺序排，由模型规定。后端可以自己选办法，把正确的向量填到这些位置上。**

<details>
<summary>两条请求的原文、逐设备记录和源码版本</summary>

两次提问都是 `List the two colors in image order. Answer only RED,BLUE or BLUE,RED.`

[15 条服务响应摘录](backends/responses.jsonl)保留了每台设备五条请求的返回文本、结束原因和计数字段。`wide-tall` 和 `tall-wide` 对应表中两行。单图的 `red`、`same-size-blue`、`red-again` 则用相同尺寸换颜色，再换回来。这里的蓝色单图是横图。

这些是 1214 权重在不同轮次的回归记录。表里摘了相同的字段，缓存状态有差别。例如红图在前的双图请求，H20 的 `cached_tokens` 为 0，两套 Ascend 记录为 128。它们能验证这几条请求的计数和答复，不能用来排名设备速度，也不能证明中间向量逐位相等。

下文统一读 [SGLang #59860](https://github.com/sgl-project/sglang/pull/59860) 的 [`545ba0b` 快照](https://github.com/sgl-project/sglang/tree/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt)，比较同一份源码里的 CUDA 路径与 Ascend 适配。历史记录没有在这个提交上重新跑一遍。红框加在 GitHub 原始代码页面的截图上。

</details>

## 竖图多出来的九个位置

语言模型读一段话时，每个 token 都会变成一串数，叫作向量。图片也要变成许多向量，每个都和文字向量一样长，才能插在文字中间。把整条输入想成一张表，一个位置就是表里的一行。

先看红图。按[这组视觉配置](https://github.com/sgl-project/sglang/blob/7c06e90c63902862e3e6826a4816632ead307cac/test/registered/unit/npu/dsv4/test_dsv41_vision_preprocess.py#L41-L48)和模型的[尺寸规则](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L94-L116)，它经过缩放和补边，得到宽 770、高 392 的画布。每 14 × 14 个像素切一块，排成 28 行、55 列。负责看图的网络叫 ViT，它要处理 1,540 块。

这些小块要是全写进语言模型，光一张图就占 1,540 行。ViT 后面还有一层叫 `Aligner`，它把相邻的 3 × 3 块合在一起，边上凑不齐的地方补零，再把每一组变成一个语言模型能读的向量。28 行补到 30 行，55 列补到 57 列，合完就剩 10 行、19 列，共 190 组。

蓝图的宽高恰好反过来，合完是 19 行、10 列，依然是 190 组。差别出在模型还给**每行末尾**留了一个位置，表示这一行到此结束。图的开头和末尾再各占一个。

- 横图有 10 行，合计 190 + 10 + 2 = **202**。
- 竖图有 19 行，合计 190 + 19 + 2 = **211**。

这九个位置全是换行。这里的换行和文本里的回车有点像，实际填进去的是模型学出来的向量。两边连[行尾放在哪里](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/multimodal/deepseek_v41_image_processing.py#L148-L152)都得一致。换到 Qwen3-VL，虽然也能看到 [`VisionAttention`](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/models/qwen3_vl.py#L394-L404)，它却有自己的[图像块合并层](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/models/qwen3_vl.py#L615-L622)。上面的加法只适用于这里的 DeepSeek V4.1。

## 同一层注意力，两种长度写法

翻到模型初始化，会看到 GPU 和 NPU 用的都是 `self.vision` 和 `self.aligner`。红框上半段给 Ascend 选了两个子类，下半段保留了通用类。往下再看，图像开头和结尾的参数已经写在分支外面了。

[deepseek_v4.py · 模型初始化时选择视觉编码器和投影层](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/models/deepseek_v4.py#L5252-L5269)

![deepseek_v4.py 红框标出模型初始化时选择视觉编码器和投影层](plates/code-22-deepseek_v4-5252.png)

[`AscendViT` 继承了 `ViT`](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L89-L101)，先调用父类的初始化。这样，模型有多少层，每一层的权重叫什么，都沿用原来的定义。差异出现在用这些权重做计算的时候。

做视觉注意力时，一个块可以参考同一张图里的其他块。算子需要知道这一张图从哪里开始，到哪里结束。这里按图分别调用，长度按单张图计算。

GPU 上，通用 ViT 准备一对边界 `[0, 1540]`，意思是从下标 0 开始，到 1540 之前结束。这份边界会送到 GPU。以默认选择 FA3 的 Hopper GPU 为例，[注意力实现](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/layers/attention/vision.py#L817-L826)直接取设备上的边界和最长序列长度。

Ascend 这条优化路径用的融合注意力算子接受 CPU 上的列表 `[1540]`。第一段从 0 开始，列出终点就够了。CPU 在切图时已经知道有 28 × 55 块，算一次乘法就能把列表准备好。后面每层都用它，省得让 CPU 等设备把一个早就知道的数传回来。

这里有个容易误读的地方。看到 NPU 代码里写着 `"cpu"`，留在 CPU 的是那张长度表。真正算图像块之间关系的张量还在 NPU 上。

<details>
<summary>对照源码里的 x.device、ends 和注意力算子</summary>

[deepseek_v41_vit.py · 通用 ViT 把边界送到 x 所在设备](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/models/deepseek_v41_vit.py#L123-L135)

![deepseek_v41_vit.py 红框标出通用 ViT 把边界送到 x 所在设备](plates/code-22-deepseek_v41_vit-123.png)

看红框末尾的 `max_seqlen`。通用路径也提前给了最大长度。[准备元数据的函数](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/layers/attention/vision.py#L225-L249)拿到这个值就能跳过 `max().item()`。所以不能从这两张截图推断 GPU 每层都在等同步。

[vision_tower.py · Ascend 为融合注意力保留 CPU 上的终点列表](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L106-L117)

![vision_tower.py 红框标出Ascend 为融合注意力保留 CPU 上的终点列表](plates/code-22-vision_tower-106.png)

这里也构造了 `[0, length]`，供通用接口使用。额外准备的 `ends` 会传给[直接调用算子的分支](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L117-L136)。在 [`_attend`](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L35-L48) 里，查询和键值两边都用这份终点表，因为它们来自同一张图。`TND` 表示张量的三个维度依次是图像块数量、注意力头数、每个头的宽度。

具体实现还受[后端选择](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/layers/attention/vision.py#L1546-L1569)影响。例如挂了需要执行的层钩子时，[检查逻辑](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L75-L86)会保留原来逐层调用的方式，这样观察层输出的代码仍能运行。

</details>

## 一句 contiguous() 带来的变化

再看刚才合并 3 × 3 小块的地方。这里有个细节，单看两边算出来的数很容易漏掉。

在这个版本的模型里，ViT 为每块输出 1,024 个数，九块拼起来是 9,216 个数。一共 190 组，交给下一层做矩阵乘法的输入就是一张 190 行、9,216 列的表。

通用实现用 PyTorch 的 `unfold` 把九块取出来，再把结果转置。Ascend 实现先把网格分成一个个窗口，调整维度顺序，末尾也保留了一次转置。乍看可以把结果整理成按行连续的矩阵，给下一层读起来更方便。但具体的矩阵乘法实现会考虑这块内存怎么排。

![左边的矩阵完全相同。右边按实际内存地址从左往右排列，按列存时 A 紧挨 D，按行存时 A 到 D 要走三格。](plates/gpu-stride.png)

看图里左边第一列的 A 和 D。它们是上下相邻的两个数。内存里的数只能一个接一个地排，从 A 走到 D 要跨几个元素，取决于当初是按行存还是按列存。这个间距在 PyTorch 里叫 `stride`，中文常叫步长。

我用从 0 开始、互不重复的数给每个元素编号，在 CPU 上跑了两种合并方法。这样，哪怕只把一个窗口里左右两个块排反，对比也会失败。横图和竖图都逐项相等。再调一次 `.contiguous()`，值仍然全部相等，步长变了。

```text
28x55 -> 10x19  shape=(190, 9216)  stride=(1, 190)  contiguous=(9216, 1)
55x28 -> 19x10  shape=(190, 9216)  stride=(1, 190)  contiguous=(9216, 1)
```

看第一行括号里的第一个数。原来从这一组的第一个元素走到下一组的第一个元素，只走 1 格。按行连续存放后要走 9,216 格。

这个差别一直传到了下一层。Ascend 910C 的[源码注释](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L143-L148)记录过，连续输入会让后面的 BF16 矩阵乘法选到另一个计算内核，图像向量随之出现数值差异。矩阵乘法要把很多乘积加起来，有限精度下加法顺序变了，舍入结果就可能变。这里的 CPU 实验只验证到矩阵乘法之前，足以说明为什么改完要再比一次投影输出。

<details>
<summary>两种合并实现和能在普通电脑上跑的实验</summary>

[deepseek_v41_vit.py · 通用实现用 unfold 取窗口后转置](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/models/deepseek_v41_vit.py#L146-L151)

![deepseek_v41_vit.py 红框标出通用实现用 unfold 取窗口后转置](plates/code-22-deepseek_v41_vit-146.png)

`stride=r` 让窗口每次向前走三格，彼此没有重叠。`unfold` 的每一列放一组，末尾转置后，每一行才对应一组。这里窗口移动的步幅和上文内存地址的步长是两件事。

[vision_tower.py · Ascend 按通道和窗口内坐标重排，最后转置](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_tower.py#L139-L148)

![vision_tower.py 红框标出Ascend 按通道和窗口内坐标重排，最后转置](plates/code-22-vision_tower-139.png)

`windows` 的五个维度按顺序是窗口行、窗内行、窗口列、窗内列、通道。`permute(4, 1, 3, 0, 2)` 把通道、窗内行、窗内列放到前面。这样拼出来的 9,216 个数，次序才和上面的 `unfold` 一样。最后的 `.T` 保留了相同的步长。

下载 [layout.py](backends/layout.py)，在装有 PyTorch 的环境运行 `python layout.py`。脚本保留两段合并运算，用 FP32 编号代替模型特征，检查数值和步长后打印上面的两行。无需权重。

</details>

## 一张图只剩 84 行要写

最后把红图放回整条请求。这里会遇到两个看起来很像的操作。一个负责把 190 组内容和换行等标记排成 202 行，另一个负责把这 202 行中本轮要用的那部分，写到文字中间。

第一个操作有两种很直观的写法。通用路径先列出 202 个位置的类型，再分别填入开头、内容、换行和结尾。Ascend 直接把内容摆成 10 行、19 列，在右边接上一列换行，按行展开，首尾再各接一个向量。两种写法得到的整张图都能交给同一套图像缓存。

第二个操作要考虑请求可能分几轮处理。举一个具体的分段例子，下面的起点是为了方便计算选的，和开头日志的缓存命中数没有绑定。

假设红图前面有 10 个文字位置，上一轮已经处理了前 128 个位置。扣掉开头的 10 个位置，红图已经用掉 118 行。这一轮如果能读完红图，就只要取后面 **202 − 118 = 84 行**。恰好排在它前面的另一条请求本轮还有 5 行文字，那么这 84 行就要从整批输入下标 5 开始写，最后写到下标 88。

通用实现能处理图片位置分散的情况。它用一列真假值标出哪些位置属于图片，再算出要写的行号。放到这个例子里，算出来的是 `5, 6, …, 88`。

Ascend 这条路径检查过每张图只占一个连续区间，各图按顺序排好、互不重叠。既然调度器已经提供了起点和长度，就可以直接说“从 5 开始写 84 行”。省掉的是生成整列目标行号的工作。至于该从红图的第几行取，两边仍然用[调度器的同一个切片函数](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/managers/mm_schedule.py#L1054-L1069)。

<details>
<summary>跟着红图看两次写入的源码</summary>

[deepseek_v4.py · 按类型填满一张图](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/models/deepseek_v4.py#L5450-L5460)

![deepseek_v4.py 红框标出按类型填满一张图](plates/code-22-deepseek_v4-5450.png)

这里的 `types == 1` 选出 190 个内容位置。`types == 2` 只选出 10 个换行位置。它们都还在红图内部。

[vision_inputs.py · 沿列追加换行，再补整张图的首尾](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L23-L31)

![vision_inputs.py 红框标出沿列追加换行，再补整张图的首尾](plates/code-22-vision_inputs-23.png)

注意两次 `cat` 的方向。第一次沿网格的列拼，所以每一行都有一个换行。第二次沿已经展开的序列拼，所以整张图只有一个开头、一个结尾。

[mm_utils.py · 通用实现按行号写入图像向量](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/managers/mm_utils.py#L353-L365)

![mm_utils.py 红框标出通用实现按行号写入图像向量](plates/code-22-mm_utils-353.png)

到了[写回整批输入](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/managers/mm_utils.py#L588-L601)这一步，`mask` 标记的是整张表里要被替换的行。`cumsum` 给选中的行依次编号，`scatter_` 把目标行号放到对应编号下，`index_copy_` 再按这些行号写入向量。这个通用实现已经按行做索引，不需要给每一个数都配一个布尔值。

[vision_inputs.py · Ascend 按起点和行数写入连续区间](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L163-L172)

![vision_inputs.py 红框标出Ascend 按起点和行数写入连续区间](plates/code-22-vision_inputs-163.png)

在 [`bases` 的计算](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L133-L146)里，前面请求的文字也占位置，漏掉它们就会从下标 0 开始覆盖别人的输入。这里 `narrow` 选中连续的 84 行，`copy_` 写进那段空间。

上方的 `spans is None` 意味着[连续区间的前提不成立或输入需要通用处理](https://github.com/sgl-project/sglang/blob/545ba0b4a8a6fd3fa2667e2ee11ec689ee159f1a/python/sglang/srt/hardware_backend/npu/dsv4/vision_inputs.py#L92-L106)，改走共享实现。`spans` 是空列表则表示本轮没有图像行要写，比如这一段还在处理图片前面的文字。

</details>

回到开头的红蓝图。如果把 Ascend 后端接进来以后，两个顺序都报 413，但只有蓝图在前时答错，我会先把两边**第一张图结束的位置**打印出来。蓝图应该到第 211 个图像位置才结束。假如它在第 202 个就结束了，先查行列和换行。假如两边都是 211，再把写回前的蓝图向量和写回后的对应区间逐行对一下。

这两次检查能把排查范围缩小很多。图像单独算得对，放进整批才出错，就去看那 5 行文字有没有算进去。要是投影前的数完全一样，投影后才出现差异，就回头看那句 `.contiguous()`。只比较最后输出的颜色，很难分清这两种情况。
