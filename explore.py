"""Standalone pixel explorer. Uses the first four measured kernels."""

import json
from pathlib import Path

r = json.loads(Path("evidence/patch.json").read_text())
payload = {
    "rgb": {key: item["rgb"] for key, item in r["pair"].items()},
    "w": r["weight"],
    "b": r["bias"],
}
s = """<section id="lab">
<style>
#lab{max-width:790px;margin:1.4em auto;font:16px/1.6 system-ui,'Microsoft YaHei',sans-serif;background:white;color:#172f45;border:1px solid #b8c6d1;box-sizing:border-box;padding:16px;font-variant-numeric:tabular-nums}
#lab h2{font-size:1.22em;margin:0;padding:0}#lab p{margin:.5em 0}
#lab .controls{display:flex;gap:7px;flex-wrap:wrap;margin:.7em 0;align-items:center}
#lab button,#lab select{padding:5px 10px;font:inherit;color:#165478;background:#fff;border:1px solid #96b4c4;border-radius:4px;cursor:pointer}
#lab .panels{display:grid;grid-template-columns:minmax(260px,1fr) 1.05fr;gap:16px}
#lab canvas{width:100%;height:auto;display:block;cursor:crosshair;touch-action:manipulation}
#lab .row{display:grid;grid-template-columns:.8fr .85fr 1.2fr 1.25fr;border-bottom:1px solid #d7e2e9;align-items:center;padding:.38em .2em;gap:5px;text-align:right;font-size:.92em}
#lab .row span:first-child{text-align:left}
#lab .results{color:#124965;margin:.6em 0;font-size:1.05em}
#lab .change{margin-top:.8em;border-top:1px solid #c8d5df;padding-top:.5em}
#lab small{font-size:.9em;line-height:1.5;color:#415870;display:block}
@media(max-width:650px){#lab{font-size:14px;padding:10px}#lab .panels{display:block}#lab canvas{max-width:336px;margin:0 auto 12px}#lab .row{font-size:.91em}#lab button,#lab select{padding:4px 7px}}
</style>
<h2>改一个像素，复算投影结果</h2>
<p>点格子选中一个像素，再点“红白互换”。试试甲和乙，每次点甲或乙都会恢复第 202 块原图。</p>
<div class="controls"><label>图块 <select id="tile"><option>202</option><option>213</option></select></label><label>输出分量 <select id="component"><option>0</option><option>1</option><option>2</option><option>3</option></select></label><button id="reset">恢复本块</button></div>
<div class="panels">
<canvas width="640" height="640" aria-label="16 行 16 列，黄色框标注选中的像素"></canvas>
<div aria-live="polite">
<b class="location"></b>
<div class="numbers"></div>
<p class="sum"></p>
<div class="results"></div>
<div class="controls"><button id="a">甲</button><button id="b">乙</button><button id="flip">红白互换</button></div>
</div>
</div>
<p class="change"></p>
<small>蓝色通道用 B 表示。中间两列是选中像素的输入和系数，最后一列汇总整块 256 个像素。以原始权重在浏览器里复算，显示值四舍五入。这里还没加位置向量。</small>
</section>
<script>
(()=>{
const d=PAYLOAD,lab=document.querySelector('#lab'),el=x=>lab.querySelector(x),tile=el('#tile'),out=el('#component'),can=el('canvas'),ctx=can.getContext('2d')
let rgb,selected=120
const fmt=v=>v.toFixed(6),signed=v=>(v>0?'+':'')+fmt(v)
function totals(p,h){return [0,1,2].map(k=>p.reduce((s,col,i)=>s+(col[k]/127.5-1)*d.w[h][k][Math.floor(i/16)][i%16],0))}
function draw(){
let h=+out.value,r=Math.floor(selected/16),c=selected%16,t=totals(rgb,h),z=totals(d.rgb[tile.value],h),w=d.w[h].map(a=>a[r][c])
let y=t.reduce((a,b)=>a+b,d.b[h]),original=z.reduce((a,b)=>a+b,d.b[h])
rgb.forEach((v,j)=>{ctx.fillStyle='rgb('+v.join(',')+')';ctx.fillRect(j%16*40,Math.floor(j/16)*40,40,40)})
for(let i=0;i<=16;i++){ctx.lineWidth=1.5;ctx.strokeStyle='#9aa9b4';ctx.beginPath();ctx.moveTo(i*40,0);ctx.lineTo(i*40,640);ctx.moveTo(0,i*40);ctx.lineTo(640,i*40);ctx.stroke()}
for(let [color,width] of [['#112639',10],['#ffdc33',4]]){ctx.strokeStyle=color;ctx.lineWidth=width;ctx.strokeRect(40*c+5,40*r+5,30,30)}
el('.location').textContent='块内第 '+r+' 行、第 '+c+' 列 · '+(rgb[selected][1]?'白色':'红色')
let rows=[['通道','输入','系数','整块小计'],...[0,1,2].map(k=>['RGB'[k],rgb[selected][k]===255?'+1':'−1',fmt(w[k]),fmt(t[k])])]
el('.numbers').innerHTML=rows.map(a=>'<div class="row">'+a.map(e=>'<span>'+e+'</span>').join('')+'</div>').join('')
el('.sum').textContent='三个小计相加，再加偏置 '+fmt(d.b[h])
el('.results').innerHTML='<b>第 '+h+' 个分量　'+fmt(y)+'</b><br>比原图变化　'+signed(y-original)
let delta=(rgb[selected][1]?-2:2)*(w[1]+w[2])
el('.change').textContent='再把选中的像素改成'+(rgb[selected][1]?'红色':'白色')+'，这个分量将'+(delta>=0?'增加 ':'减少 ')+fmt(Math.abs(delta))+'，变为 '+fmt(y+delta)+'。'
}
function reset(){rgb=d.rgb[tile.value].map(c=>c.slice());draw()}
function jump(n){tile.value='202';selected=n;reset()}
el('#a').onclick=()=>jump(120);el('#b').onclick=()=>jump(121)
el('#flip').onclick=()=>{rgb[selected]=rgb[selected][1]?[255,0,0]:[255,255,255];draw()}
can.onclick=e=>{let rect=can.getBoundingClientRect(),xy=x=>Math.min(15,Math.max(0,Math.floor(x*16)));selected=16*xy((e.clientY-rect.top)/rect.height)+xy((e.clientX-rect.left)/rect.width);draw()}
tile.onchange=reset;out.onchange=draw;el('#reset').onclick=reset;reset()
})()
</script>""".replace("PAYLOAD", json.dumps(payload, separators=(",", ":")))
Path("interactive.html").write_text(
    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Patch Embedding · 像素实验</title><body>'
    + s
    + "</body></html>",
    "utf8",
)
