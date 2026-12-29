"""Draw the article figures from saved connector activations."""

import base64
import html
import json
from pathlib import Path

data = json.loads(Path("evidence/connector.json").read_text())["trace"]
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


def grid(x, y, n, unit, wide=4):
    d = n * unit
    s = frame(x, y, d, d)
    for j in range(1, n):
        c = rule if j % wide else muted
        s += path(
            f"M{x + j * unit} {y}v{d} M{x} {y + j * unit}h{d}", c, 1 if j % wide else 2
        )
    return s


s = ""
for x, title in [(40, "视觉编码器输出"), (440, "语言模型收到的图像行")]:
    s += text(x + 160, 37, title, 27, ink, w=600) + embed("red", x, 69, 320)
    if x == 40:
        s += (
            grid(x, 69, 32, 10)
            + frame(x + 160, 229, 40, 40, "white", 4)
            + frame(x + 158, 227, 44, 44, ink, 3)
            + rect(x + 160, 229, 10, 10, "#f9df32")
        )
    else:
        s += rect(x, 69, 320, 320, "#fafcfe") + grid(x, 69, 8, 40, 9)
        for j in range(64):
            u = x + j % 8 * 40
            v = 69 + j // 8 * 40
            if j == 36:
                s += rect(u, v, 40, 40, ink)
            s += text(u + 20, v + 27, j, 20, "white" if j == 36 else muted)
s += text(200, 435, "32 × 32 个位置", 26, ink) + text(600, 435, "8 × 8 组", 26, ink)
s += text(400, 493, "黄色是第 528 块。黑框里的 16 块共同算出第 36 组。", 23, ink)
store("map", 522, s)
s = ""
for j, (title, desc) in enumerate(
    [("相邻的 4 × 4 块", "第 528 块起，跨四排"), ("连续的 16 块", "第 576 到 591 块")]
):
    x = 40 + 400 * j
    s += text(x + 160, 40, title, 27, ink, w=600)
    s += rect(x, 68, 320, 320, "#f6f8fa")
    for n in range(576, 592) if j else data["order"][36]:
        s += rect(x + n % 32 * 10, 68 + n // 32 * 10, 10, 10, orange if j else cool)
    s += grid(x, 68, 32, 10)
    s += text(x + 160, 432, desc, 25)
s += text(400, 488, "同样是第 36 组，取到的图块完全不同。", 25, ink)
store("strip", 514, s)
s = ""
for j, k in enumerate(data["order"][36]):
    x = 30 + (j % 4) * 185
    y = 68 + (j // 4) * 63
    s += rect(x, y, 182, 60, "#e0eff5" if j == 0 else "#f0f3f5")
    s += text(x + 91, y + 39, k, 27, cool if not j else ink, w=600 if not j else 400)
s += text(400, 38, "第 36 组的图块编号", 27, ink, w=600)
s += text(400, 383, "同样的顺序，每块占 768 个数", 25, muted)
for i in range(16):
    x = 30 + 46.25 * i
    s += rect(x, 409, 44, 47, "#c0e2ed" if not i else "#e6ebef") + text(
        x + 22, 440, data["order"][36][i], 20, ink
    )
s += text(400, 507, "拼成一行，共 16 × 768 = 12,288 个数", 26, ink)
store("group", 538, s)
s = text(400, 42, "第 36 组，第一个输出数的 16 项小计", 28, ink, w=600)
for j, k in enumerate(data["order"][36]):
    x = 30 + (j % 4) * 185
    y = 74 + (j // 4) * 98
    a = data["parts"][36][j]
    s += (
        rect(x, y, 181, 94, "#e4f1f7" if a > 0 else "#fceade")
        + text(x + 90, y + 31, "第 " + str(k) + " 块", 21, muted)
        + text(x + 90, y + 71, f"{a:+.4f}", 28, cool if a > 0 else orange, w=600)
    )
s += text(400, 516, "用未舍入的小计相加，得到 8.309261", 26, ink)
store("sum", 550, s)
s = ""
for j, (title, desc) in enumerate(
    [("只改编码器输出", "第 36 组发生变化"), ("改原图再编码", "64 组都发生变化")]
):
    x = 52 + j * 400
    s += text(x + 148, 43, title, 28, ink, w=600)
    for i, v in enumerate(data["pixel_delta_l2"]):
        z = 1 if j or i == 36 else 0
        s += rect(x + i % 8 * 37, 75 + i // 8 * 37, 35, 35, cool if z else "#e4eaef")
    s += text(x + 148, 413, desc, 25, ink)
s += text(400, 479, "蓝色只标出数值变化的行，不区分变化大小。", 23, muted)
store("change", 513, s)
