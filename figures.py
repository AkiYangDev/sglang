import base64
import html
import json
from pathlib import Path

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


data = json.loads(Path("evidence/results.json").read_text())
tr = data["traces"]


def left(x, y, string, size=24, c=ink, w=400):
    return text(x, y, string, size, c, "start", w)


def picture(name, x, y, width):
    encoded = base64.b64encode(Path("evidence/" + name + ".png").read_bytes()).decode()
    return f'<image x="{x}" y="{y}" width="{width}" height="{width}" href="data:image/png;base64,{encoded}"/>'


def arrow(x, y, x2, y2, c=muted):
    return path(f"M{x} {y} L{x2} {y2} m-9 -6 l9 6 -9 6", c, 2.5)


def down(x, y, y2, c=cool):
    return path(f"M{x} {y} V{y2} m-7 -9 l7 9 7 -9", c, 2.5)


s = rect(489, 18, 107, 330, "#e8f1f5")
for x, label in zip(
    [67, 173, 361, 542, 672], ["图片", "问什么", "前三个词元", "第四个", "接下来"]
):
    s += text(x, 56, label, 24, cool if x == 542 else muted, w=600)
for i, name in enumerate("ABC"):
    y = 76 + i * 90
    r = tr[name]
    s += path(f"M25 {y} H773") + picture(r["color"], 24, y + 3, 84)
    s += text(174, y + 55, ["颜色", "颜色", "形状"][i], 27)
    for j, x in enumerate([266, 358, 451, 542]):
        s += text(
            x,
            y + 55,
            r["steps"][j]["top"][0]["text"].strip(),
            29,
            cool if j == 3 else ink,
            w=600 if j == 3 else 400,
        )
    s += left(635, y + 55, [".", ".", "circle."][i], 29)
s += path("M25 347 H773") + text(
    400, 395, "三次都写到 is，下一步才出现不同的词。", 25, ink
)
store("fourth", 423, s)

s = left(32, 45, "计算第 4 个词元时，语言模型读到的内容", 29, ink, 600)
for x, w, label, c in [
    (29, 78, "前文", muted),
    (112, 209, "图像 64 个位置", cool),
    (326, 182, "问题与模板", muted),
    (514, 166, "The  object", muted),
    (686, 83, "is", orange),
]:
    s += rect(x, 84, w, 56, c) + text(x + w / 2, 121, label, 25, "white")
s += path("M30 156 v12 h650 v-12", muted) + text(
    355, 207, "已有 83 个位置的 K 和 V", 25, muted
)
s += down(728, 155, 250, orange) + text(728, 282, "查询 Q", 23, orange)
s += down(353, 221, 253) + text(353, 287, "取出 K，加上 is 自己的 K", 25)
s += path("M728 298 V320 H405 V349 m-7 -9 l7 9 7 -9", orange, 2.5) + down(353, 298, 349)
s += text(384, 388, "逐个匹配后，得到 84 个权重", 28, cool, w=600) + down(384, 404, 437)
s += text(384, 475, "用这 84 个权重，对相应的 V 做加权求和", 26, ink, w=600)
s += path("M28 503 H772") + left(
    30, 546, "图中只画一个注意力头。is 也提供了自己的 K 和 V。", 23, muted
)
store("read", 576, s)

s = left(32, 46, "在处理 is 的这一轮，改变它能读到的内容", 28, ink, 600)
for j, (label, c) in enumerate(
    [("图像位置", cool), ("后面的文字位置", ink), ("当前的 is", orange)]
):
    x = [128, 400, 680][j]
    s += text(x, 121, label, 25, c, w=600)
s += arrow(215, 111, 290, 111) + arrow(511, 111, 590, 111)
s += path("M126 145 V200 H677 V145 m-6 9 l6 -9 6 9", cool, 3)
s += text(403, 238, "直接读取图像位置的 K、V", 24, cool)
s += text(400, 81, "先前的文字已经读过图片", 21, muted)
s += path("M30 270 H770")
for x, s1 in [(165, "读图范围"), (453, "红圆"), (665, "蓝圆")]:
    s += text(x, 313, s1, 24, muted, w=600)
for i, k in enumerate(["steps", "direct_off", "blocked"]):
    y = 370 + i * 71
    s += left(28, y, ["正常读取", "只禁止 is 读图", "图后各位置都禁读"][i], 24, ink)
    for j, n in enumerate("AB"):
        res = tr[n][k]
        if k == "steps":
            res = res[3]
        delta = res["candidates"][0]["logit"] - res["candidates"][1]["logit"]
        s += text(
            [453, 665][j], y, f"{delta:+.3f}", 28, cool if delta < 0 else orange, w=600
        )
    s += path(f"M30 {y + 20} H770", "#d2dbe1", 1.5)
s += text(400, 584, "red 分数减去 blue 分数。正值偏红，负值偏蓝。", 23, ink)
store("paths", 617, s)

s = left(31, 47, "预测第四个词元前，两次缓存中有差异的位置", 28, ink, 600)
for i, (label, c) in enumerate(
    [("只换图片　红圆换蓝圆", "AB"), ("只换问题　颜色换形状", "AC")]
):
    y = 119 + i * 205
    s += left(35, y, label, 25, cool, 600)
    for j in range(2):
        yy = y + 35 + j * 62
        s += left(36, yy + 24, ["第 1 层", "第 2 层"][j], 23)
        ids = data["comparisons"][c]["kv"][j]["keys"]
        for k in range(83):
            s += rect(135 + k * 7.5, yy, 6.3, 31, orange if k in ids else "#d5dee2")
        for k in [5, 69, 81]:
            s += path(f"M{134 + k * 7.5} {yy - 4} v39", ink, 1)
s += (
    path("M27 483 H772")
    + rect(39, 517, 25, 26, orange)
    + left(80, 539, "K 有变化", 23)
    + rect(234, 517, 25, 26, "#d5dee2")
    + left(273, 539, "K 相同", 23)
)
s += text(578, 539, "每格是缓存里的一个位置", 23, muted)
s += text(400, 594, "从左到右依次为前文、图片、问题和模板、The 与 object。", 23)
store("cache", 630, s)
