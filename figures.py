"""Draw the article figures from saved route probes."""

import base64
import html
import json
from pathlib import Path

data = json.loads(Path("evidence/routes.json").read_text())
ink = "#202c39"
muted = "#485c6b"
cool = "#20658a"
orange = "#ad4217"
rule = "#acbbc8"


def text(x, y, s, size=24, color=ink, anchor="middle", w=400):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{w}" fill="{color}">{html.escape(str(s))}</text>'


def path(d, c=rule, width=2):
    return f'<path d="{d}" stroke="{c}" stroke-width="{width}" fill="none"/>'


def rect(x, y, w, h, c):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>'


def frame(x, y, w, h, c=rule, width=2):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{c}" stroke-width="{width}"/>'


def store(n, h, s):
    Path("plates").mkdir(exist_ok=True)
    Path("plates/" + n + ".svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {h}" width="800" height="{h}" font-family="Microsoft YaHei, sans-serif">'
        + rect(0, 0, 800, h, "white")
        + s
        + "</svg>",
        encoding="utf8",
    )


def embed(n, x, y, w):
    b = base64.b64encode(Path("evidence/" + n + ".png").read_bytes()).decode()
    return f'<image x="{x}" y="{y}" width="{w}" height="{w}" href="data:image/png;base64,{b}"/>'


blue = "#196985"
pale = "#e1e9ee"


def arrow(x, y, u, v):
    d = path(f"M{x} {y}L{u} {v}", muted, 2.6)
    return d + path(
        f"M{u - 6} {v - 10}l6 10 6 -10" if x == u else f"M{u - 10} {v - 6}l10 6 -10 6",
        muted,
        2.6,
    )


def track(label, probe, x, y, length=460):
    n = probe["shape"][0]
    s = text(x - 16, y + 26, label, 22, ink, "end")
    for j in range(n):
        s += rect(
            x + j * length / n,
            y,
            length / n - (0.65 if n > 30 else 2),
            34,
            blue if j in probe["changed"] else pale,
        )
    return s + text(
        x + length + 14, y + 26, f"{len(probe['changed'])}/{n}", 22, ink, "start", 600
    )


sm = data["SmolVLM"]["blue_color"]["vs_red_color"]
mm = data["Mllama"]["open"]
s = embed("red", 45, 15, 88) + arrow(140, 60, 186, 60) + embed("blue", 190, 15, 88)
s += text(520, 69, "只换图片，蓝格表示数值有变化", 25, ink)
s += text(36, 154, "SmolVLM　训练权重", 27, ink, "start", 600)
s += track("语言模型入口", sm["input"], 216, 180) + track(
    "第一层后", sm["block0"], 216, 237
)
s += text(36, 344, "Mllama　教学小配置，已打开注意力门控", 26, ink, "start", 600)
for i, (k, l) in enumerate(
    [("input", "语言模型入口"), ("self0", "自注意力后"), ("cross1", "交叉注意力后")]
):
    s += track(l, mm[k], 216, 372 + 57 * i)
s += text(400, 578, "每格代表一个位置，两组各自铺满一行。", 22, muted)
store("first", 607, s)
s = text(400, 49, "同一个问题，图像信息进入文字的三条路径", 28, ink, w=600)
for i, (t, r1, r2) in enumerate(
    [
        ("图像行和问题排在一起", "图像行　｜　问题", "自注意力 → 预测下一个词"),
        ("图像特征另存，文字在指定层读取", "文字 → 自注意力", "交叉注意力 ← 图像特征"),
        (
            "图文先编码，答案单独生成",
            "图像行 ＋ 问题 → 编码器",
            "答案开头 → 解码器读编码结果",
        ),
    ]
):
    y = 109 + 154 * i
    s += text(38, y, t, 26, ink, "start", 600) + rect(35, y + 21, 730, 67, "#f1f5f7")
    s += (
        text(196, y + 63, r1, 22, blue)
        + arrow(343, y + 54, 385, y + 54)
        + text(576, y + 63, r2, 22, ink)
    )
store("routes", 534, s)
s = text(400, 47, "同样的 4 行视觉输入和 6 行文字", 28, ink, w=600)
s += (
    text(48, 119, "BLIP-2 ＋ OPT", 26, ink, "start", 600)
    + track("输入", data["OPT"]["input"], 200, 153)
    + track("第一层后", data["OPT"]["block0"], 200, 209)
)
s += (
    text(48, 315, "BLIP-2 ＋ T5", 26, ink, "start", 600)
    + track("编码器输入", data["T5"]["input"], 200, 348)
    + track("编码器输出", data["T5"]["source"], 200, 404)
)
s += (
    rect(200, 492, 45, 34, pale)
    + text(183, 518, "解码器起点", 22, ink, "end")
    + arrow(264, 509, 340, 509)
    + text(452, 516, "读取编码结果", 23, ink)
    + arrow(553, 509, 613, 509)
    + rect(617, 492, 45, 34, blue)
    + text(702, 518, "1/1", 23, ink, w=600)
)
s += text(400, 585, "蓝色表示换图后有变化。两种接法都使用教学小配置。", 22, muted)
store("decoder", 613, s)
s = text(400, 45, "只替换第二张图", 28, ink, w=600)
s += text(37, 112, "两组实验的视觉侧", 25, ink, "start", 600)
s += (
    track("视觉 K", data["Mllama"]["second_off"]["key"], 200, 142)
    + text(315, 217, "第一张的 17 行", 21, muted)
    + text(545, 217, "第二张的 17 行", 21, blue)
)
s += text(37, 294, "文字侧的交叉注意力输出", 25, ink, "start", 600)
s += track("只读第一张", data["Mllama"]["second_off"]["cross1"], 200, 328) + track(
    "两张都能读", data["Mllama"]["second_on"]["cross1"], 200, 390
)
s += text(400, 494, "蓝色表示换图后有变化。Mllama 教学小配置。", 22, muted)
store("pair", 522, s)
s = ""
for i, c in enumerate(["red", "blue"]):
    x = 54 + i * 395
    s += embed(c, x + 90, 0, 104) + text(
        x + 141, 126, "红圆" if not i else "蓝圆", 24, ink
    )
    for j, k in enumerate(data["Chameleon"]["ids"][c]):
        y = 155 + 63 * (j // 4)
        u = x + 72 * (j % 4)
        flag = j in data["Chameleon"]["changes"]["image_ids"]["changed"]
        s += rect(u, y, 69, 60, blue if flag else pale) + text(
            u + 35, y + 40, k, 28, "white" if flag else ink
        )
s += text(400, 464, "16 个词表编号中有 9 个不同，蓝格标出不同的位置。", 23, ink) + text(
    400, 504, "Chameleon 教学小配置，使用自建的小词表。", 22, muted
)
store("codes", 533, s)
