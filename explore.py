"""Generate the offline row-by-row trace viewer."""

import json
from pathlib import Path

t = json.loads(Path("evidence/routes.json").read_text())
m = t["Mllama"]
views = []


def add(name, note, data, keys):
    views.append(
        [
            name,
            note,
            [
                [label, data[key]["shape"][0], data[key]["changed"]]
                for key, label in keys
            ],
        ]
    )


for case, title, note in [
    (
        "blue_color",
        "SmolVLM · 换图",
        "问题不动，红圆换蓝圆。入口只有图片所在的第 5 至 68 行变化，第一层后，图片后面的 19 行也变了。",
    ),
    (
        "red_shape",
        "SmolVLM · 换词",
        "图片不动，把问题里的 color 换成 shape。64 行图像特征保持相同，文字的差异从第 73 行开始。",
    ),
]:
    add(
        title,
        "训练权重。" + note,
        t["SmolVLM"][case]["vs_red_color"],
        [
            ("projected", "图像投影"),
            ("input", "语言模型入口"),
            ("block0", "第一层后"),
            ("block1", "第二层后"),
        ],
    )
for case, title, note in [
    (
        "open",
        "Mllama · 读图",
        "门控参数设为 1。换图后第一层自注意力输出没变，视觉 K、V 变了。交叉注意力把差别写回了 7 个位置。",
    ),
    (
        "initial",
        "Mllama · 关门",
        "初始化的门控参数为 0。即使 K、V 变化，这一路的结果也被乘以 0。",
    ),
    (
        "second_off",
        "双图 · 只读第一张",
        "第一张红圆固定，只替换第二张。只允许读取第一张，第二张图的 17 行虽有变化，文字侧仍然相同。",
    ),
    (
        "second_on",
        "双图 · 读两张",
        "第一张红圆固定，只替换第二张。两张图都能读取，交叉注意力层后 8 行有变化。",
    ),
]:
    add(
        title,
        "教学小配置。" + note,
        m[case],
        [
            ("input", "输入序列"),
            ("self0", "自注意力后"),
            ("query", "文字侧 Q"),
            ("key", "视觉 K"),
            ("value", "视觉 V"),
            ("cross1", "交叉注意力后"),
            ("self2", "下次自注意力后"),
        ],
    )
for case, labels in [
    ("OPT", [("block0", "第一层后")]),
    (
        "T5",
        [
            ("source", "编码器输出"),
            ("answer_in", "解码器输入"),
            ("answer_out", "解码器输出"),
        ],
    ),
]:
    add(
        "BLIP-2 ＋ " + case,
        "教学小配置。红圆换蓝圆。开始的四个查询没变，读图后有了差异。"
        + (
            "十个位置进入同一序列。"
            if case == "OPT"
            else "解码器起点固定，读取编码结果后才出现差异。"
        ),
        t[case],
        [
            ("vision", "图像特征"),
            ("query_in", "初始查询"),
            ("query_out", "读图后"),
            ("input", "图文序列"),
        ]
        + labels,
    )
add(
    "Chameleon",
    "教学小配置。红圆换蓝圆。16 个视觉编号中有 9 个变化。第一层后从第 1 行起都有差异，第 0 行保持原样。",
    t["Chameleon"]["changes"],
    [("image_ids", "视觉编号"), ("input", "图文序列"), ("block0", "第一层后")],
)
s = """<section id="reader">
<style>
#reader{max-width:800px;box-sizing:border-box;margin:1em auto;padding:16px;border:1px solid #abbccb;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#192f3e;background:white}
#reader h2{font-size:1.16em;margin:0;padding:0}#reader p{margin:.6em 0}
#reader .switch{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 16px}
#reader button{font:inherit;font-size:.92em;cursor:pointer;border:1px solid #b3c4d2;color:#194c68;padding:3px 9px;background:white;border-radius:3px}
#reader button[aria-pressed=true]{background:#145a77;border-color:#145a77;color:white}
#reader .row{display:grid;grid-template-columns:8.4em 1fr 4em;gap:10px;align-items:center;margin:10px 0;font-size:.95em;font-variant-numeric:tabular-nums}
#reader .bar{display:flex;height:26px;gap:1px}
#reader .bar i{flex:1;background:#dfe7ed}#reader .bar i.diff{background:#176888}
#reader .note{margin-top:18px;border-top:1px solid #c1cfd8;padding-top:10px}
#reader small{color:#425864;font-size:.88em}
@media(max-width:590px){#reader{padding:10px;font-size:14px}#reader .row{grid-template-columns:1fr auto;gap:3px}#reader .bar{grid-column:1/3;grid-row:2;height:19px}#reader button{padding:3px 6px}}
</style>
<h2>换图或换词后，哪些位置发生了变化</h2>
<p>每一横排是一处记录，每格是一个位置。蓝色表示两次结果不同。最右边是变化数和总数。</p>
<div class="switch"></div>
<div class="results" aria-live="polite"></div>
<small>按各行自己的长度画满。只比较同一组实验的两次输入，蓝格数量不能用来给模型排优劣。</small>
</section>
<script>
(()=>{
const views=PAYLOAD,root=document.getElementById('reader'),toggles=root.querySelector('.switch'),results=root.querySelector('.results')
function show(i){
let [title,note,lines]=views[i]
for(let [j,b] of Array.from(toggles.children).entries())b.setAttribute("aria-pressed",String(i===j))
results.innerHTML=lines.map(([name,n,changed])=>'<div class="row"><span>'+name+'</span><span class="bar">'+Array.from({length:n},(_,j)=>'<i title="位置 '+j+'" class="'+(changed.includes(j)?'diff':'')+'"></i>').join('')+'</span><b>'+changed.length+' / '+n+'</b></div>').join('')+'<p class="note">'+note+'</p>'
}
views.forEach(([name],i)=>{let b=document.createElement('button');b.textContent=name;b.onclick=()=>show(i);toggles.append(b)})
show(0)
})()
</script>""".replace(
    "PAYLOAD", json.dumps(views, ensure_ascii=False, separators=(",", ":"))
)
Path("interactive.html").write_text(
    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>多模态架构对照实验</title><body>'
    + s
    + "</body></html>",
    "utf8",
)
