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


rows = json.loads(Path("sizes.json").read_text())
timing = json.loads(Path("ttft.json").read_text())


def left(x, y, s, size=24, c=ink, w=400):
    return text(x, y, s, size, c, "start", w)


def chart(x, y, i, scale=1):
    s = ""
    heights = ([125, 185, 148, 233, 265, 325], [260, 140, 180, 235, 100, 167])[i]
    for k, h in enumerate(heights):
        s += rect(
            x + (65 + 111 * k) * scale,
            y + (370 - h) * scale,
            72 * scale,
            h * scale,
            [cool, orange][i],
        )
    return s + path(f"M{x + 36 * scale} {y + 372 * scale}h{684 * scale}", ink, 2)


s = ""
for j in range(2):
    y = 20 + 228 * j
    s += left(25, y + 33, ["分别输入两张图", "左右拼成一张图"][j], 27, ink, 600)
    s += text(
        745, y + 33, ["192 ＋ 192 ＝ 384 个位置", "372 个位置"][j], 27, cool, "end", 600
    )
    for i in range(2):
        x = 43 + i * 374 if not j else 56 + i * 344
        s += chart(x, y + 34, i, 0.451)
        if not j:
            s += frame(x, y + 49, 342, 166, rule)
    if j:
        s += frame(56, y + 49, 688, 166)
s += path("M30 483H770") + text(400, 530, "像素总数相同，图像位置少了 12 个。", 26, ink)
store("two", 560, s)

s = text(400, 44, "原图高度固定为 420 像素", 28, ink, w=600)
for idx, (k, col) in enumerate([("patches", cool), ("positions", orange)]):
    y = 95 + idx * 255
    s += left(
        25, y, "ViT 图块数" if idx == 0 else "语言模型中的图像位置数", 25, col, 600
    )
    points = (
        [(756, 1620), (757, 1650), (771, 1680), (785, 1710), (799, 1740)]
        if idx == 0
        else [(756, 192), (757, 202), (799, 212)]
    )
    X = lambda w: 80 + (w - 750) * 12.5
    Y = lambda count: (
        y + 183 - 130 * (count - points[0][1]) / (points[-1][1] - points[0][1])
    )
    for w in [757, 771, 785, 799]:
        s += path(f"M{X(w)} {y + 34} v162", "#ced8df", 1.5)
    d = f"M{X(750)} {Y(points[0][1])}"
    for i, (w, n) in enumerate(points):
        if i:
            d += f"H{X(w)} V{Y(n)}"
        stop = points[i + 1][0] if i + 1 < len(points) else 806
        cx = (X(w if i else 750) + X(stop)) / 2
        s += text(cx, Y(n) - 13, f"{n:,}", 23, col, w=600)
    s += path(d + f"H{X(806)}", col, 4)
    for w in [757, 771, 785, 799]:
        s += text(X(w), y + 227, w, 22, muted)
s += text(400, 636, "横轴为原图宽度，标出新增一列图块时的宽度。", 23, muted)
store("stairs", 662, s)

s = text(400, 44, "一个注意力头里的图块配对", 28, ink, w=600)
for t, label in enumerate(["两张图分别算", "一张拼图一起算"]):
    x = 61 + t * 390
    s += text(x + 145, 103, label, 26, ink, w=600)
    for i in range(2):
        s += text(x + i * 146 + 72, 148, "左图" if not i else "右图", 22, muted)
        for j in range(2):
            xx = x + i * 146
            yy = 165 + j * 146
            s += rect(
                xx, yy, 143, 143, cool if i == j else (orange if t else "#e9eef0")
            )
            name = (
                ("左读左" if i == 0 else "右读右")
                if i == j
                else (("左读右" if j == 0 else "右读左") if t else "不计算")
            )
            s += text(xx + 71, yy + 80, name, 24, "white" if t or i == j else muted)
    s += text(x + 145, 499, f"{(t + 1) * 2 * 1620**2:,} 对", 26, ink, w=600)
s += path("M26 533 H774") + text(
    400, 580, "每一块方格代表 1,620 × 1,620 对。橙色是新增的配对。", 23
)
store("pairs", 612, s)

s = text(400, 45, "两种输入的视觉矩阵运算量", 28, ink, w=600)
for i, name in enumerate(["分开", "横拼"]):
    r = rows[0 if i == 0 else 6]
    a = r["total"] * (2 - i) / 1e12
    b = r["flops"]["attention"] * (2 - i) / 1e12
    y = 91 + 100 * i
    s += left(21, y + 39, name, 24)
    s += rect(98, y, 132 * (a - b), 58, cool) + rect(
        98 + 132 * (a - b), y, 132 * b, 58, orange
    )
    s += text(98 + 66 * (a - b), y + 38, f"{a - b:.3f}", 23, "white", w=600)
    s += text(98 + 132 * a - 66 * b, y + 38, f"{b:.3f}", 23, "white", w=600)
    s += left(114 + 132 * a, y + 39, f"{a:.3f}", 25, ink, 600)
s += (
    rect(32, 299, 24, 24, cool)
    + left(70, 320, "线性层", 24)
    + rect(270, 299, 24, 24, orange)
    + left(307, 320, "注意力中的匹配和加权求和", 24)
)
s += text(400, 378, "单位为万亿次浮点运算，乘和加各计一次。", 23, muted)
store("work", 407, s)

s = left(29, 45, "首段正文到达时间", 27, ink, 600) + text(
    766, 45, "Ascend 950DT · 单并发", 22, muted, "end"
)
lo = 300
hi = 500
x = lambda ms: 105 + 635 * (ms - lo) / (hi - lo)
for t in range(lo, hi + 1, 40):
    s += path(f"M{x(t)} 80 V377", "#d9e1e6", 1.5) + text(x(t), 411, t, 22, muted)
for j, (kind, c) in enumerate([("single", cool), ("large", orange)]):
    y = 177 + 150 * j
    values = timing[kind]["ttft_ms"]
    med = timing[kind]["p50_ms"]
    assert min(values) >= lo and max(values) < hi
    s += left(22, y + 8, ["小图", "大图"][j], 25, ink)
    for i, v in enumerate(values):
        s += f'<circle cx="{x(v)}" cy="{y + (i % 5 - 2) * 13}" r="5.5" fill="{c}" opacity=".8"/>'
    s += path(f"M{x(med)} {y - 44} v88", ink, 2.5) + text(
        x(med), y - 57, f"{med:.2f} ms", 24, ink, w=600
    )
s += text(400, 472, "每个点是一条请求，黑线标中位数。横轴单位为毫秒。", 22, muted)
store("service", 501, s)


