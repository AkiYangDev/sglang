"""Draw the article figures from saved patch measurements."""

import base64
import html
import json
from pathlib import Path

data = json.loads(Path("evidence/patch.json").read_text())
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


pair = data["pair"]


def tile(x, y, p, step):
    s = ""
    for t, px in enumerate(pair[str(p)]["rgb"]):
        s += rect(
            x + step * (t % 16),
            y + step * (t // 16),
            step,
            step,
            "#ff0000" if px[1] == 0 else "#fff",
        )
    for j in range(1, 16):
        s += path(
            f"M{x + step * j} {y}v{step * 16} M{x} {y + step * j}h{step * 16}",
            rule,
            0.65,
        )
    return s + frame(x, y, step * 16, step * 16)


s = text(400, 40, "同一张红圆图，取左右对称的两块", 28, ink, w=600)
s += embed("red", 280, 72, 240) + frame(280, 72, 240, 240, rule, 1)
for x, i in [(42, 202), (534, 213)]:
    xx = 280 + 7.5 * (i % 32)
    s += tile(x, 80, i, 14) + frame(xx - 2, 115, 11.5, 11.5, ink, 2.5)
    s += path("M266 172H303L350 121" if i == 202 else "M534 172H497L453 121", ink)
    s += text(x + 112, 350, "第 " + str(i) + " 块", 26, ink, w=600)
s += text(400, 410, "每块都是 16 × 16 个像素，红色 131 个，白色 125 个。", 23, muted)
store("twins", 439, s)
s = ""
for k, desc in enumerate(["红色通道 R", "绿色通道 G", "蓝色通道 B"]):
    x = 35 + 250 * k
    s += text(x + 112, 42, desc, 25, ink, w=600)
    for t, px in enumerate(pair["202"]["rgb"]):
        s += rect(
            x + t % 16 * 14,
            72 + t // 16 * 14,
            13.5,
            13.5,
            "#badde8" if px[k] == 255 else "#e9b28e",
        )
    s += frame(x + 8 * 14, 72 + 7 * 14, 14, 14, ink, 2.5)
    s += text(x + 112, 343, ["+1", "−1", "−1"][k], 29, ink, w=600)
s += text(400, 402, "第 202 块。黑框标出同一个像素，蓝色为 +1，橙色为 −1。", 22, muted)
store("planes", 435, s)
s = text(400, 42, "第一个输出分量用到的三张系数表", 27, ink, w=600)


def paint(v):
    c = [21, 98, 133] if v > 0 else [185, 67, 19]
    return "#" + "".join(f"{round(248 + (n - 248) * abs(v) / 0.056):02x}" for n in c)


for k, c in enumerate("RGB"):
    x = 32 + 250 * k
    for y, row in enumerate(data["weight"][0][k]):
        for u, v in enumerate(row):
            s += rect(x + u * 14, 80 + y * 14, 14, 14, paint(v))
    s += frame(x, 80, 224, 224) + frame(x + 112, 80 + 98, 14, 14, ink, 2.5)
    s += text(
        x + 112, 352, c + "   " + f"{data['weight'][0][k][7][8]:+.6f}", 23, ink, w=600
    )
for j in range(141):
    s += rect(260 + 2 * j, 402, 2, 16, paint((j - 70) * 0.056 / 70))
s += (
    text(244, 419, "−0.056", 21, muted, "end")
    + text(558, 419, "+0.056", 21, muted, "start")
    + text(400, 448, "0", 20, muted)
)
s += text(400, 499, "下方的三个数是黑框处的系数，颜色深浅表示绝对值大小。", 22, muted)
store("kernel", 532, s)
s = text(400, 45, "同样把一个红像素涂白，结果一增一减", 27, ink, w=600)
s += tile(48, 104, 202, 20)
for j, c in enumerate([8, 9]):
    u = 48 + c * 20
    s += frame(u + 1, 245, 18, 18, ink, 3)
    endx = [u + 8, u + 12][j]
    s += path(f"M{endx} 244V{206 - j * 38}H{endx - 60 + j * 120}", ink)
    s += text(
        endx - 69 + j * 138,
        212 - j * 38,
        "甲" if not j else "乙",
        25,
        ink,
        "end" if not j else "start",
        600,
    )
s += text(594, 121, "第一个分量的变化量", 25, ink, w=600)
s += path("M583 205v56 M583 338v56", muted)
for j, (coord, label) in enumerate([("7,8", "甲"), ("7,9", "乙")]):
    v = data["edits"][coord]["delta"][0]
    t = 161 + j * 133
    s += text(
        590, t + 34, f"只改{label}   {v:+.6f}", 24, cool if v > 0 else orange, w=600
    )
    s += rect(
        583 + min(v * 2700, 0), t + 55, abs(v) * 2700, 29, cool if v > 0 else orange
    )
s += text(583, 427, "0", 21, muted) + text(
    400, 490, "甲和乙左右相邻。每次都从原图重新开始。", 23, muted
)
store("edit", 521, s)
s = text(400, 43, "512 × 512 像素，每 16 像素走一步", 27, ink, w=600)
s += embed("red", 40, 84, 320)
for i in range(33):
    s += path(f"M{40 + i * 10} 84v320 M40 {84 + i * 10}h320", rule, 0.9)
s += (
    frame(139, 143, 12, 12, ink, 3)
    + path("M153 149H426", ink)
    + path("M414 142L426 149 414 156", ink)
)
s += text(585, 106, "每行有 768 个数", 23, ink)
for j in range(5):
    t = 128 + j * 54
    s += rect(439, t, 300, 43, cool if j == 0 else "#edf2f5")
    s += text(
        589,
        t + 30,
        ["第 202 行", "第 203 行", "⋮", "第 213 行", "⋮"][j],
        23,
        "white" if j == 0 else ink,
    )
s += text(400, 466, "网格的第 6 行、第 10 列，排到 6 × 32 + 10 = 202。", 23, ink)
store("sequence", 504, s)

