"""Draw the article figures from saved scores and leave-one-out distances."""

import base64
import html
import json
from pathlib import Path

data = json.loads(Path("evidence/attention.json").read_text())
r = data["0"][0]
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


def color(z):
    palette = [
        (12, 28, 60),
        (22, 86, 134),
        (18, 150, 155),
        (143, 203, 136),
        (255, 237, 105),
    ]
    i = min(3, int(z * 4))
    return "#" + "".join(
        f"{round(a + (b - a) * (4 * z - i)):02x}"
        for a, b in zip(palette[i], palette[i + 1])
    )


def heat(x, y, a, limit):
    return (
        '<g shape-rendering="crispEdges">'
        + "".join(
            rect(x + 10 * (i % 32), y + 10 * (i // 32), 10, 10, color(v / limit))
            for i, v in enumerate(a)
        )
        + "</g>"
    )


def legend(x, y, label):
    return (
        "".join(rect(x + i, y, 2, 16, color(i / 140)) for i in range(0, 141, 2))
        + text(x - 10, y + 16, "0", 22, ink, "end")
        + text(x + 155, y + 16, label, 22, ink, "start")
    )


def peaks(x, y, j, caption, side):
    u = x + 10 * j + 5
    return (
        path(f"M{u} {y - 2}v-18h{side * 14}", ink)
        + text(
            u + side * 19,
            y - 13,
            caption,
            22,
            ink,
            "start" if side == 1 else "end",
            600,
        )
        + frame(u - 6, y - 1, 12, 22, "white", 2)
        + frame(u - 8, y - 3, 16, 26, ink, 2)
    )


b64 = base64.b64encode(Path("evidence/red.png").read_bytes()).decode()
s = text(200, 35, "原图", 28, ink, w=600) + text(
    600, 35, "左上角读各块的权重", 27, ink, w=600
)
s += (
    f'<image x="40" y="95" width="320" height="320" href="data:image/png;base64,{b64}"/>'
    + frame(40, 95, 320, 320)
    + heat(440, 95, r["weight"], 0.006)
)
for x in [40, 440]:
    s += peaks(x, 95, 3, "3、35", 1) + peaks(x, 95, 26, "26、58", -1)
s += (
    rect(40, 95, 10, 10, orange)
    + text(200, 462, "橙色标记为第 0 块", 23, muted)
    + legend(497, 444, "0.60%")
)
store("corner", 490, s)
s = ""
for i, (k, label, lim, col) in enumerate(
    [
        ("weight", "参与加权平均的份额", 0.006, cool),
        ("effect", "屏蔽后输出的变化量", 0.003, orange),
    ]
):
    y = 44 + 200 * i
    s += text(45, y, label, 28, ink, "start", 600)
    for m, j in enumerate([3, 26]):
        t = y + 56 + 56 * m
        v = r[k][j]
        s += (
            text(148, t, f"第 {j} 块", 26, ink, "end")
            + rect(174, t - 23, 420 * v / lim, 26, col)
            + text(
                190 + 420 * v / lim,
                t,
                f"{v:.3%}" if i == 0 else f"{v:.6f}",
                26,
                col,
                "start",
                600,
            )
        )
    s += path(f"M174 {y + 20}v109", ink)
store("bars", 398, s)
s = ""
for x, j, label in [(40, "0", "从左上角读"), (440, "528", "从圆心读")]:
    s += text(x + 160, 39, label, 28, ink, w=600) + heat(
        x, 62, data[j][0]["weight"], 0.006
    )
    i = int(j)
    s += frame(
        x + 10 * (i % 32) - 1, 62 + 10 * (i // 32) - 1, 12, 12, "white", 3
    ) + frame(x + 10 * (i % 32) - 3, 62 + 10 * (i // 32) - 3, 16, 16, ink, 2)
s += text(210, 434, "白框标出发起读取的位置", 23, muted) + legend(494, 416, "0.60%")
store("two", 462, s)
s = text(400, 39, "同一个头的注意力矩阵", 28, ink, w=600) + text(
    400, 80, "每一列对应一个被读取的图块", 24, muted
)
for i, label in enumerate(["0", "3", "26", "…", "528", "…", "1023"]):
    s += text(236 + i * 80, 128, label, 24)
for j, label in enumerate(["0", "1", "…", "528", "…", "1023"]):
    y = 143 + j * 46
    s += text(
        174, y + 31, "第 " + label + " 行" if label != "…" else label, 24, ink, "end"
    )
    for i in range(7):
        x = 196 + i * 80
        c = "#dcecf4" if j == 0 else ("#fce5d2" if j == 3 else "#eff2f4")
        s += rect(x, y, 77, 43, c)
        if j in [0, 3] and i in [0, 1, 2, 4, 6]:
            v = data["0" if j == 0 else "528"][0]["weight"][
                [0, 3, 26, 0, 528, 0, 1023][i]
            ]
            s += text(
                x + 38, y + 29, f"{100 * v:.2f}" if v >= 0.0001 else "<.01", 21, ink
            )
s += text(400, 471, "表中数字为百分比。每一整行加起来都是 100%。", 23, muted)
store("matrix", 495, s)

s = ""
for x, t, span in [(40, "全图注意力", 320), (440, "窗口注意力", 80)]:
    s += (
        text(x + 160, 38, t, 28, ink, w=600)
        + rect(x, 103, 320, 320, "#f4f5f7")
        + rect(x, 103, span, span, "#badfe9")
    )
    for j in range(1, 32):
        c = rule if span < 320 and j % 8 == 0 else "white"
        s += path(
            f"M{x + j * 10} 103v320 M{x} {103 + j * 10}h320", c, 2 if c == rule else 1
        )
    s += frame(x, 103, 320, 320) + frame(x, 103, span, span, cool, 3)
    for j in [0, 3, 26]:
        u = x + j * 10
        s += (
            rect(u, 103, 10, 10, orange if j == 0 else ink)
            + path(f"M{u + 5} 99v-11", ink)
            + text(u + 5, 81, j, 23)
        )
    s += text(x + 160, 464, "可读 1,024 块" if span == 320 else "可读 64 块", 26, cool)
s += text(400, 517, "蓝色表示第 0 块能读取的范围，颜色与权重大小无关。", 23, muted)
store("scope", 546, s)
